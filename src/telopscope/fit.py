# SPDX-License-Identifier: MIT
"""描き直しによる照合: 縁の太さ・色・影を、元画像との差が最小になるよう詰める。

塗り(文字本体)の形を元画像から取り出し、そこから距離 D_k 以内を k 番目の縁の形とする。
この描画モデルは Pillow の stroke とは独立に組んである(合成画像の作り方に寄りかからない)。
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

from . import fit_gpu
from .messages import text as msg
from .colorfit import deepest_core
from .effects import (BEYOND, CORE, MIN_GAIN, ONE_SIDED, SECTOR_MIN_PIXELS, SECTORS, choose_effect, common_shift, core_reach, ring_asymmetry,
                      sector_contrast, sector_index)
from .layers import LayerDecomposition, to_lab
from .miter import choose_joins
from .rim import FIT_TOL as EXCESS_TOL
from .rim import SPREAD_TAIL

SS = 4  # 距離計算の超解像倍率
GLOW_SPREAD_MIN = 15.0
GLOW_BLUR_MIN = 12.0
GLOW_LIMIT_RATIO = 0.15
MIN_LAYER_PX = 0.4
SUB_PIXEL_L_MARGIN = 3.0
_DEBUG = False
# 比較実験用の切り替え。chroma: 'auto'|'off'|'on'、tight: 層の当てはめを周辺だけの背景で行うか
OPTS = dict(chroma="auto", tight=True, subsample=True)
HARD_BLUR = 2.0
HARD_REACH = 12
HARD_STEP = 2
EFFECT_BG_MIN = 0.02
EFFECT_BG_PAD = 2


@dataclass
class FitResult:
    fill: list
    borders: list  # 外側→内側 [{width, color}]
    shadow: dict | None
    rmse: float  # 0..255。テロップ周辺での描き直し誤差
    rmse_no_shadow: float
    glow: dict | None = None
    glow_outer: dict | None = None
    extrude: dict | None = None
    bevel: dict | None = None
    inner_shadow: dict | None = None
    gloss: dict | None = None
    glow_spread_limit: float = 15.0
    glow_blur_limit: float = 12.0
    shadow_at_limit: dict | None = None
    glow_at_limit: dict | None = None
    words: list | None = None

    def to_dict(self):
        return asdict(self)


def hexcolor(rgb) -> str:
    r, g, b = (int(round(float(v))) for v in np.clip(rgb, 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


_RGB2YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], np.float32)
_YCC2RGB = np.linalg.inv(_RGB2YCC).astype(np.float32)


def chroma_blur(img: np.ndarray) -> np.ndarray:
    """JPEG の 4:2:0 色差間引き(2x2 平均→補間で戻す)を近似する線形変換。"""
    ycc = img @ _RGB2YCC.T
    for c in (1, 2):
        ch = np.ascontiguousarray(ycc[..., c])
        ycc[..., c] = cv2.GaussianBlur(cv2.blur(ch, (2, 2)), (0, 0), 0.6)
    return ycc @ _YCC2RGB.T


def _de(a, b) -> float:
    la = cv2.cvtColor(np.float32(a).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]
    lb = cv2.cvtColor(np.float32(b).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]
    return float(np.linalg.norm(la - lb))


def _lab_l(c) -> float:
    return float(cv2.cvtColor(np.float32(c).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0, 0])


def _between_in_lightness(c, a, b) -> bool:
    la, lb = _lab_l(a), _lab_l(b)
    return min(la, lb) - SUB_PIXEL_L_MARGIN <= _lab_l(c) <= max(la, lb) + SUB_PIXEL_L_MARGIN


def _mix_de(c, a, b) -> float:
    """色 c と、a と b を混ぜた色の最短の色差(0..1 の RGB)。"""
    a, b, c = (np.asarray(x, np.float32) for x in (a, b, c))
    v = b - a
    t = float(np.clip(np.dot(c - a, v) / max(float(np.dot(v, v)), 1e-9), 0, 1))
    return _de(c, a + t * v)


def _blurred_edge_de(c, a, b) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    img = np.empty((16, 16, 3), np.float32)
    img[:, :8], img[:, 9:] = a, b
    best = 1e9
    for t in (0.25, 0.5, 0.75):
        img[:, 8] = a * t + b * (1 - t)
        out = np.clip(chroma_blur(img), 0, 1)
        best = min(best, *(_de(out[8, x], c) for x in range(5, 12)))
    return best


def same_offset(a, b, tol=EXCESS_TOL) -> bool:
    if a is None and b is None:
        return True
    a, b = a or (0.0, 0.0), b or (0.0, 0.0)
    return abs(float(a[0]) - float(b[0])) <= tol and abs(float(a[1]) - float(b[1])) <= tol


def is_copy(width, offset) -> bool:
    return offset is not None and float(width) == 0.0


def _kept_apart(j, widths, offsets) -> bool:
    if is_copy(widths[j], offsets[j]):
        return True
    return any(not same_offset(offsets[j], offsets[i]) for i in (j - 1, j + 1) if 0 <= i < len(offsets))


def drop_thin_layers(widths, colors, offsets, fill, outside=None, max_w=2.0, max_de=15.0, floor=MIN_LAYER_PX,
                     sub_w=2.0, sub_de=20.0):
    widths, colors, offsets = list(widths), list(colors), list(offsets)
    j = 0
    while j < len(widths):
        inner = colors[j + 1] if j + 1 < len(colors) else fill
        outer = colors[j - 1] if j > 0 else outside
        sub_pixel = widths[j] < sub_w and j > 0 and _blurred_edge_de(colors[j], inner, outer) < sub_de
        if sub_pixel and widths[j] >= 1.0:
            sub_pixel = _between_in_lightness(colors[j], inner, outer)
        thin = widths[j] <= floor or sub_pixel or (widths[j] < max_w and outer is not None and _mix_de(colors[j], inner, outer) < max_de)
        if thin and not _kept_apart(j, widths, offsets):
            w = widths.pop(j)
            colors.pop(j)
            offsets.pop(j)
            takers = [i for i in (j - 1, j) if 0 <= i < len(widths) and not is_copy(widths[i], offsets[i])]
            for i in takers:
                widths[i] += w / len(takers)
            continue
        j += 1
    return widths, colors, offsets


def drop_thin_mixtures(widths, colors, fill, outside=None, max_w=2.0, max_de=15.0, floor=MIN_LAYER_PX,
                       sub_w=2.0, sub_de=20.0):
    """当てはめの下限(floor)以下の縁と、2px 未満で色が両隣(内側は塗り、外側は背景)の混色にあたる縁、
    内にも外にも層がある 2px 未満(sub_w)の縁で色が両隣の境目を色差間引きにかけた色に近い(sub_de)縁
    (1px 以上は明るさも両隣の明るさの間に入る物だけ)を除き、
    幅を両隣に半分ずつ配る。"""
    widths, colors, _ = drop_thin_layers(widths, colors, [None] * len(widths), fill, outside, max_w, max_de, floor, sub_w, sub_de)
    return widths, colors


def layer_visibility(m, widths, shadow):
    """各層(外側の縁→…→塗り)が見えている割合。上に重なる層で隠れる分を引く。"""
    _, covs = m.render(widths, shadow)
    layers = covs + [m.alpha_fill]
    vis = []
    for i, a in enumerate(layers):
        v = a.copy()
        for b in layers[i + 1:]:
            v = v * (1 - b)
        vis.append(v)
    return layers, vis


def outside_color(m) -> np.ndarray:
    """テロップのすぐ外側の観測色の中央値(一番外の縁が背景との混色かの判定に使う)。"""
    ring = ndi.binary_dilation(m.dec.labels >= 0, iterations=4) & ~ndi.binary_dilation(m.dec.labels >= 0, iterations=1)
    return np.median(m.img[ring], axis=0) if ring.any() else None


def merge_same_color(widths, colors, max_de=10.0, offsets=None):
    """当てはめ後に隣り合う縁の色がほぼ同じなら1つの縁にまとめる(幅は足し、色は幅の広い方)。

    層分解で同じ縁が2つに割れても、描き直しで色を解き直すと同じ色に揃うので、ここで見分けられる。
    """
    return [_border_record(float(w), c, o) for w, c, o in merged_layers(widths, colors, max_de, offsets)]


def merged_layers(widths, colors, max_de=10.0, offsets=None):
    offsets = list(offsets) if offsets is not None else [None] * len(widths)
    out = []
    for w, c, o in zip(widths, colors, offsets):
        if (out and _de(out[-1][1], c) < max_de and same_offset(out[-1][2], o)
                and not is_copy(out[-1][0], out[-1][2]) and not is_copy(w, o)):
            pw, pc, po = out[-1]
            out[-1] = (pw + w, pc if pw >= w else c, po if pw >= w else o)
        else:
            out.append((float(w), c, o))
    return out


def border_records(widths, colors, offsets, layer_colors, specs, joins=None):
    merged = merged_layers(widths, colors, offsets=offsets)
    borders = [_border_record(float(w), c, o) for w, c, o in merged]
    attach_border_specs(borders, [c for _, c, _ in merged], layer_colors, specs, joins)
    return borders


def attach_border_specs(borders, kept_colors, layer_colors, specs, joins=None):
    if len(borders) != len(kept_colors):
        return
    layer_of = {id(c): k for k, c in enumerate(layer_colors)}
    for b, c in zip(borders, kept_colors):
        k = layer_of[id(c)]
        b["color"] = specs[k]
        if joins and k < len(joins) and joins[k] == "miter":
            b["join"] = "miter"


def _border_record(width, color, offset):
    rec = dict(width=round(width, 2), color=hexcolor(color * 255))
    if offset is not None:
        rec["offset"] = [round(float(offset[0]), 2), round(float(offset[1]), 2)]
    return rec


def _shift_mask(mask, dy, dx):
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _effect_list(eff):
    """効果の指定を並びにする。None=無し、("multi", [..]) = 複数、それ以外は1つ。"""
    if eff is None:
        return []
    if isinstance(eff, tuple) and eff and eff[0] == "multi":
        return list(eff[1])
    return [eff]


def _make_op(chroma: bool, sigma: float):
    """予測にかける線形変換: 画像全体のぼけ(sigma)と JPEG の色差間引き(chroma)。"""
    def op(x):
        if sigma > 0:
            x = cv2.GaussianBlur(np.ascontiguousarray(x, np.float32), (0, 0), sigma)
        return chroma_blur(x) if chroma else x
    return op


def fill_parts(dec: LayerDecomposition) -> np.ndarray | None:
    if not dec.words:
        return None
    fill = dec.labels == len(dec.modes) - 1
    owner = np.zeros(fill.shape, np.int32)
    for p, (_, piece) in enumerate(dec.words, start=1):
        owner[piece & fill] = p
    _, (iy, ix) = ndi.distance_transform_edt(~fill, return_indices=True)
    return owner[iy, ix]


def fill_palette(dec: LayerDecomposition) -> list:
    return [dec.modes[-1].rgb / 255.0] + [mode.rgb / 255.0 for mode, _ in (dec.words or [])]


BLEND_INNER_MIN_WIDTH = 2.0
LOCAL_FILL_DEPTH = 2
LOCAL_FILL_MIN_DE = 15.0


def _local_fill_color(img, fill, ring, cf):
    core = ndi.binary_erosion(fill, iterations=LOCAL_FILL_DEPTH)
    if not core.any():
        return cf
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    near = img[iy[ring], ix[ring]]
    base = np.clip(np.round(np.asarray(cf) * 255), 0, 255).astype(np.uint8)
    far = np.linalg.norm(to_lab(near[None])[0] - to_lab(base[None, None])[0, 0], axis=1) >= LOCAL_FILL_MIN_DE
    return np.where(far[:, None], near.astype(np.float32) / 255.0, np.broadcast_to(cf, near.shape))


def fill_alpha(img: np.ndarray, dec: LayerDecomposition) -> np.ndarray:
    """塗りの柔らかいマスク。輪郭の中間色は塗り色と隣の色の混ざり具合から割合を出す。"""
    n = len(dec.modes)
    fill_i = n - 1
    a = (dec.labels == fill_i).astype(np.float32)
    ring = ndi.binary_dilation(a > 0, iterations=2) & (a == 0)
    if n >= 2 and (dec.labels == n - 2).sum() >= BLEND_INNER_MIN_WIDTH * (ndi.binary_dilation(a > 0) & (a == 0)).sum():
        ring |= (a > 0) & ~ndi.binary_erosion(a > 0, iterations=1)
    parts = fill_parts(dec)
    cf = dec.modes[fill_i].rgb / 255.0 if parts is None else np.stack(fill_palette(dec))[parts[ring]]
    if parts is None:
        cf = _local_fill_color(img, a > 0, ring, cf)
    px = img[ring].astype(np.float32) / 255.0
    if n >= 2:
        cb = np.broadcast_to(dec.modes[n - 2].rgb / 255.0, px.shape)
    else:  # 縁なし: 周辺の外の色を相手にする
        cb = cv2.inpaint(img, (ndi.binary_dilation(a > 0, iterations=4)).astype(np.uint8), 5, cv2.INPAINT_TELEA)[ring] / 255.0
    v = cf - cb
    t = ((px - cb) * v).sum(axis=1) / np.maximum((v * v).sum(axis=1), 1e-6)
    a[ring] = np.clip(t, 0, 1)
    return a


BG_MARGIN = 22
NEIGHBOR_DE = 20.0
NEIGHBOR_GAP = 3
NEIGHBOR_MIN_PX = 30
NEIGHBOR_PAD = 3
NEIGHBOR_RIM = 3
NEIGHBOR_RIM_SHARE = 0.7
NEIGHBOR_THICK = 1.5
NEIGHBOR_THIN = 0.35
NEIGHBOR_NEST_SHARE = 0.15
RIM_MARGIN_PAD = 4
ANCHOR_TOL = 0.5
ANCHOR_BLUR = 2.5


def neighbor_telop(img, dec) -> np.ndarray:
    telop = dec.labels >= 0
    far = ndi.distance_transform_edt(~telop) > NEIGHBOR_GAP
    lab = to_lab(img)
    edge = np.zeros(telop.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    keep = np.zeros(telop.shape, bool)
    kinds = np.full(telop.shape, -1, np.int32)
    for k, mode in enumerate(dec.modes[:-1]):
        own = float(ndi.distance_transform_edt(dec.labels == k).max())
        ring = np.linalg.norm(lab - np.asarray(mode.lab, np.float32), axis=2) < NEIGHBOR_DE
        cc, n = ndi.label(ring & far)
        if not n:
            continue
        sizes = np.bincount(cc.ravel())
        depth = ndi.maximum(ndi.distance_transform_edt(cc > 0), cc, np.arange(n + 1))
        ids = np.unique(cc[edge])
        ids = ids[(ids > 0) & (sizes[ids] >= NEIGHBOR_MIN_PX) & (depth[ids] >= NEIGHBOR_THIN * own) & (depth[ids] <= NEIGHBOR_THICK * own + 1)]
        piece = np.isin(cc, ids)
        keep |= piece
        kinds[piece] = k
    if not keep.any():
        return keep
    group, g = ndi.label(ndi.binary_dilation(keep, iterations=NEIGHBOR_PAD))
    for c in range(1, g + 1):
        here = (group == c) & keep
        if len(np.unique(kinds[here])) < 2 or not _nested_band(here & (kinds == 1), kinds == 0, far):
            keep &= ~here
    if not keep.any():
        return keep
    inner, n = ndi.label(far & ~keep)
    for c in range(1, n + 1):
        piece = inner == c
        rim = ndi.binary_dilation(piece, iterations=NEIGHBOR_RIM) & ~piece
        if rim.any() and (rim & keep).sum() >= NEIGHBOR_RIM_SHARE * rim.sum():
            keep |= piece
    return ndi.binary_dilation(keep, iterations=NEIGHBOR_PAD) & far


def _nested_band(inner, outer, far) -> bool:
    cc, n = ndi.label(inner)
    for c in range(1, n + 1):
        piece = cc == c
        if piece.sum() < NEIGHBOR_MIN_PX:
            continue
        rim = ndi.binary_dilation(piece, iterations=2) & ~piece & far
        if rim.any() and (rim & outer).sum() >= NEIGHBOR_NEST_SHARE * rim.sum():
            return True
    return False


def bg_margin(rim_excess, base=BG_MARGIN) -> int:
    if rim_excess is None:
        return base
    return max(base, int(np.ceil(float(np.hypot(*rim_excess)))) + RIM_MARGIN_PAD)


def shadow_seeds(scores, rim_excess, limit, count=3) -> list:
    if rim_excess is not None:
        return [tuple(float(np.clip(v, -limit, limit)) for v in rim_excess)]
    return [(dx, dy) for _, dx, dy in scores[:count]]


def extrude_anchor(rim_excess):
    reach = float(np.hypot(*rim_excess))
    ang = float(np.degrees(np.arctan2(rim_excess[1], rim_excess[0])))
    half = float(np.degrees(np.arctan2(EXCESS_TOL, max(reach, EXCESS_TOL))))
    return (ang, reach), [(ang - half, ang + half), (max(1.0, reach - EXCESS_TOL), min(45.0, reach + EXCESS_TOL))]


def shadow_window(dx0, dy0, anchored) -> list:
    if anchored:
        return [(dx0 - ANCHOR_TOL, dx0 + ANCHOR_TOL), (dy0 - ANCHOR_TOL, dy0 + ANCHOR_TOL), (0, ANCHOR_BLUR), (0, 1)]
    return [(dx0 - 4, dx0 + 4), (dy0 - 4, dy0 + 4), (0, 8), (0, 1)]


class Model:
    def __init__(self, img, dec: LayerDecomposition, margin=BG_MARGIN, pad=48, region=None):
        # テロップの外接矩形+余白だけを扱う。region があれば候補間で共通の評価領域としてそれを使う
        margin = self.margin = bg_margin(dec.rim_excess, margin)
        ys, xs = np.nonzero((dec.labels >= 0) if region is None else region)
        y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad + 1)
        self.box = (y0, y1, x0, x1)
        self.full = img.astype(np.float32) / 255.0  # 劣化(縮小・JPEG)を元画像と同じ区切りで再現するため
        img = img[y0:y1, x0:x1]
        self.rim_excess = dec.rim_excess
        dec = LayerDecomposition(modes=dec.modes, labels=dec.labels[y0:y1, x0:x1],
                                 outside=dec.outside[y0:y1, x0:x1], rejected=dec.rejected, rim_excess=dec.rim_excess, rim_total=dec.rim_total,
                                 offsets=dec.offsets, radii=dec.radii, soft_reach=dec.soft_reach,
                                 words=[(mode, piece[y0:y1, x0:x1]) for mode, piece in dec.words] if dec.words else None)
        self.img = img.astype(np.float32) / 255.0
        self.dec = dec
        self.alpha_fill = fill_alpha(img, dec)
        self.fill_parts = fill_parts(dec)
        self.fill_palette = fill_palette(dec)
        ink_rows = np.nonzero((self.alpha_fill >= 0.5).any(axis=1))[0]
        ink_height = float(ink_rows.max() - ink_rows.min() + 1) if len(ink_rows) else 0.0
        self.glow_spread_limit = max(GLOW_SPREAD_MIN, GLOW_LIMIT_RATIO * ink_height)
        self.glow_blur_limit = max(GLOW_BLUR_MIN, GLOW_LIMIT_RATIO * ink_height)
        hi = cv2.resize(self.alpha_fill, None, fx=SS, fy=SS, interpolation=cv2.INTER_LINEAR) >= 0.5
        self.dist_hi = ndi.distance_transform_edt(~hi).astype(np.float32) / SS
        self.n_borders = len(dec.modes) - 1
        self._place_layers(hi)
        telop = dec.labels >= 0
        hole = ~dec.outside & ~telop
        mask = ndi.binary_dilation(telop | hole, iterations=margin)
        if dec.soft_reach is not None and dec.soft_reach <= self.glow_spread_limit:
            mask |= ndi.distance_transform_edt(~(telop | hole)) <= dec.soft_reach + SPREAD_TAIL
        self.region = None
        if region is not None:
            self.region = region[y0:y1, x0:x1]
            mask |= self.region  # 共通領域はすべて背景を推定し直す(説明できなかったテロップは誤差になる)
        # 背景は2通り持つ。tight: テロップに隠れた所だけ推定し、外は観測そのまま(層の当てはめ用)
        # wide: 影が落ちうる範囲まで推定し直す(影の当てはめ用)
        self.img8 = img
        self.neighbor = neighbor_telop(img, dec)
        self.wide_mask = mask
        self.bg_wide = cv2.inpaint(img, (mask | self.neighbor).astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        tight = ndi.binary_dilation(telop | hole, iterations=3)
        if self.region is not None:
            tight |= self.region
        self.bg_tight = cv2.inpaint(img, tight.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        self.roi_tight = ndi.binary_dilation(telop, iterations=4) | (self.region if self.region is not None else False)
        self.bg = self.bg_tight
        self.colors = [m.rgb / 255.0 for m in dec.modes]
        self.paint_fill()
        self.roi = self.roi_tight
        self.chroma = False

    def effect_alpha(self, widths, eff):
        a = np.zeros(self.alpha_fill.shape, np.float32)
        for e in _effect_list(eff):
            a = np.maximum(a, np.asarray(self.effect(widths, e)[0], np.float32))
        return a

    def shrink_wide_background(self, widths, eff):
        telop = self.dec.labels >= 0
        covs = self.covs_for(widths)
        drawn = telop | (~self.dec.outside & ~telop) | ((covs[0] if covs else self.alpha_fill) > 0)
        keep = ndi.binary_dilation(drawn, iterations=3) | ndi.binary_dilation(self.effect_alpha(widths, eff) > EFFECT_BG_MIN, iterations=EFFECT_BG_PAD)
        if self.region is not None:
            keep |= self.region
        mask = (self.wide_mask & keep) | self.neighbor
        self.bg_wide = cv2.inpaint(self.img8, mask.astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0

    def paint_fill(self):
        if self.fill_parts is not None:
            self.colors[-1] = np.stack(self.fill_palette).astype(np.float32)[self.fill_parts]

    def fill_part_masks(self):
        if self.fill_parts is None:
            return None
        return [self.fill_parts == p for p in range(len(self.fill_palette))]

    def _place_layers(self, hi):
        n, dec = self.n_borders, self.dec
        offsets = list(dec.offsets) if dec.offsets is not None else [None] * n
        self.copies = [False] * n
        self.layer_dist = None
        if not any(o is not None for o in offsets):
            return
        radii = dec.radii
        self.copies = [offsets[k] is not None and radii is not None and k + 1 < n and radii[k] == radii[k + 1] for k in range(n)]
        steps = [(0, 0) if o is None else (int(round(float(o[1]) * SS)), int(round(float(o[0]) * SS))) for o in offsets]
        maps = {(0, 0): self.dist_hi}
        for step in sorted(set(steps) - {(0, 0)}):
            maps[step] = ndi.distance_transform_edt(~_shift_mask(hi, *step)).astype(np.float32) / SS
        self.layer_dist = [maps[step] for step in steps]

    @property
    def free_layers(self):
        return [k for k, c in enumerate(self.copies) if not c]

    def full_widths(self, x):
        if not any(self.copies):
            return np.abs(x)
        out = np.zeros(self.n_borders)
        out[self.free_layers] = np.abs(x)
        return out

    def solid(self, widths):
        w = np.asarray(widths, np.float32)
        return np.where(self.copies, np.float32(0), w) if any(self.copies) else w

    def use(self, wide: bool, roi_wide=None):
        if not OPTS["tight"] and not wide:
            wide, roi_wide = True, getattr(self, "_roi_wide", None)
            if roi_wide is None:
                roi_wide = ndi.binary_dilation(self.dec.labels >= 0, iterations=30)
                if self.region is not None:
                    roi_wide |= self.region
                self._roi_wide = roi_wide
        self.bg = self.bg_wide if wide else self.bg_tight
        self.roi = roi_wide & ~self.neighbor if wide else self.roi_tight

    _gpu = None
    _gpu_decided = False

    def _core(self):
        if not self._gpu_decided:
            self._gpu_decided = True
            self._gpu = fit_gpu.make_core(self, SS)
        return self._gpu

    def coverage(self, D: float, dist=None) -> np.ndarray:
        core = self._core()
        if core is not None:
            return core.coverage(D, dist)
        hi = np.clip(D - (self.dist_hi if dist is None else dist) + 0.5 / SS, 0, 1 / SS) * SS  # 超解像での柔らかい境界
        h, w = self.alpha_fill.shape
        return cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)

    _cache = None
    glow_at_limit = None
    tick = None  # 当てはめの 1 回ごとに呼ぶ物(進み具合の知らせ)。fit が progress を受けた時だけ置く

    def covs_for(self, widths):
        key = tuple(np.round(np.asarray(widths, np.float64), 6))
        if self._cache is None or self._cache[0] != key:
            cum = np.cumsum(self.solid(widths)[::-1])[::-1]  # 外側→内側の累積幅
            if self.layer_dist is None:
                own = covs = [self.coverage(D) for D in cum]
            else:
                own = [self.coverage(D, dist) for D, dist in zip(cum, self.layer_dist)]
                covs = list(own)
                for k in range(len(covs) - 2, -1, -1):
                    covs[k] = np.maximum(own[k], covs[k + 1])
            self._cache = (key, covs, own)
        return self._cache[1]

    def outer_shape(self, widths):
        covs = self.covs_for(widths)
        return self._cache[2][0] if covs else self.alpha_fill

    def render(self, widths, shadow=None, colors=None):
        colors = colors if colors is not None else self.colors
        out = self.bg.copy()
        covs = self.covs_for(widths)
        outer = covs[0] if covs else self.alpha_fill
        for e in _effect_list(shadow):
            a, col = self.effect(widths, e)
            a = a[..., None]
            out = out * (1 - a) + col * a
        for cov, c in zip(covs, colors[:-1]):
            out = out * (1 - cov[..., None]) + c * cov[..., None]
        af = self.alpha_fill[..., None]
        return out * (1 - af) + colors[-1] * af, covs

    def _roi_cache(self):
        """注目範囲の画素だけを1列に並べた計算用の配列(範囲や背景が変わったら作り直す)。"""
        key = (id(self.roi), id(self.bg))
        if getattr(self, "_rc_key", None) != key:
            h, w = self.alpha_fill.shape
            ys, xs = np.nonzero(self.roi)
            core = self._core()
            if core is not None:
                core.bind(ys, xs, self.bg)
                self._rc = None
            else:
                if not hasattr(self, "_sub"):
                    # 超解像の距離を (h, w, SS*SS) に並べ替える。1画素の被覆率 = その中の小画素の平均
                    self._sub = self.dist_hi.reshape(h, SS, w, SS).transpose(0, 2, 1, 3).reshape(h, w, SS * SS)
                sub = self._sub[ys, xs]
                self._rc = (ys, xs, sub, self.bg[ys, xs], self.img[ys, xs], self.alpha_fill[ys, xs][:, None],
                            sub.min(axis=1), sub.max(axis=1))
                self._rc_layers = None if self.layer_dist is None else self._layer_subs(ys, xs, h, w)
            self._rc_key = key
        return self._rc

    def _layer_subs(self, ys, xs, h, w):
        done = {}
        out = []
        for dist in self.layer_dist:
            if id(dist) not in done:
                sub = dist.reshape(h, SS, w, SS)[ys, :, xs, :].reshape(len(ys), SS * SS)
                done[id(dist)] = (sub, sub.min(axis=1), sub.max(axis=1))
            out.append(done[id(dist)])
        return out

    def loss(self, widths, shadow=None):
        """描き直しの二乗誤差(注目範囲の画素だけで計算する高速版。render と同じ合成)。"""
        if self.tick is not None:  # 進み具合の知らせと、止める合図の確かめ(当てはめの 1 回ごと)
            self.tick()
        cached = self._roi_cache()
        if cached is None:
            return self._gpu.loss(widths, _effect_list(shadow))
        ys, xs, sub, bg, img, af, smin, smax = cached
        if self.layer_dist is None:
            cum = np.cumsum(np.asarray(widths, np.float32)[::-1])[::-1]
            covs = []
            for D in cum:
                # 小画素がすべて内側/外側の画素は 1/0 で決まる。境目の画素だけ小画素の平均を取る
                cov = (smax <= D - 0.5 / SS).astype(np.float32)
                edge = (smin < D + 0.5 / SS) & (smax > D - 0.5 / SS)
                if edge.any():
                    cov[edge] = np.clip((D - sub[edge] + 0.5 / SS) * SS, 0, 1).mean(axis=1)
                covs.append(cov[:, None])
        else:
            covs = self._layer_covs(widths)
        out = bg
        for e in _effect_list(shadow):
            sa, col = self.effect(widths, e)
            a = sa[ys, xs][:, None]
            col = col[ys, xs] if col.ndim == 3 else col
            out = out * (1 - a) + col * a
        for cov, c in zip(covs, self.colors[:-1]):
            c = c[ys, xs] if np.ndim(c) == 3 else c
            out = out * (1 - cov) + c * cov
        cf = self.colors[-1][ys, xs] if np.ndim(self.colors[-1]) == 3 else self.colors[-1]
        out = out * (1 - af) + cf * af
        r = out - img
        return float((r * r).mean())

    def _layer_covs(self, widths):
        cum = np.cumsum(self.solid(widths)[::-1])[::-1]
        covs = []
        for D, (sub, smin, smax) in zip(cum, self._rc_layers):
            cov = (smax <= D - 0.5 / SS).astype(np.float32)
            edge = (smin < D + 0.5 / SS) & (smax > D - 0.5 / SS)
            if edge.any():
                cov[edge] = np.clip((D - sub[edge] + 0.5 / SS) * SS, 0, 1).mean(axis=1)
            covs.append(cov)
        for k in range(len(covs) - 2, -1, -1):
            covs[k] = np.maximum(covs[k], covs[k + 1])
        return [cov[:, None] for cov in covs]

    def loss_on(self, mask, widths, shadow=None):
        pred, _ = self.render(widths, shadow)
        r = (pred - self.img)[mask & ~self.neighbor]
        return float((r * r).mean()) if r.size else 0.0

    def effect(self, widths, eff):
        """文字の後ろの効果の (不透明度 HxW, 色 (3,) か HxWx3)。
        eff はリスト(落ち影 [dx,dy,blur,op,r,g,b])か {"kind": "glow"|"extrude", "p": [...]}。
        glow: [spread, blur, op, r,g,b] … 外形を spread 広げてぼかした光
        extrude: [angle, length, r0,g0,b0, r1,g1,b1] … 外形を angle 方向に 1..length px ずらして重ねた立体の影(色は奥へ r1 に変わる)
        """
        core = self._core()
        if core is not None:
            return core.effect(widths, eff)
        if not isinstance(eff, dict):
            a, _ = self.shadow_alpha(widths, eff)
            return a, np.clip(np.asarray(eff[4:7], np.float32), 0, 1)
        p = eff["p"]
        outer = self.outer_shape(widths)
        if eff["kind"] == "glow":
            spread, blur, op = abs(p[0]), abs(p[1]), float(np.clip(p[2], 0, 1))
            if self.layer_dist is None:
                D = (float(np.sum(widths)) if len(widths) else 0.0) + spread
                base = self.coverage(D) if D > 0 else self.alpha_fill
            else:
                base = self.coverage(float(np.sum(self.solid(widths))) + spread, self.layer_dist[0])
            if blur > 0.05:
                base = cv2.GaussianBlur(base, (0, 0), blur)
            return op * base, np.clip(np.asarray(p[3:6], np.float32), 0, 1)
        if eff["kind"] == "extrude":
            th, L = np.deg2rad(p[0]), max(float(p[1]), 0.0)
            h, w = outer.shape
            acc = np.zeros_like(outer)
            depth = np.zeros_like(outer)
            n = int(np.ceil(L))
            for k in range(n, 0, -1):
                d = min(float(k), L)
                M = np.float32([[1, 0, d * np.cos(th)], [0, 1, d * np.sin(th)]])
                sh = cv2.warpAffine(outer, M, (w, h))
                depth = np.where(sh >= 0.5, d / max(L, 1e-6), depth)  # 手前のコピーが上
                acc = np.maximum(acc, sh)
            c0 = np.clip(np.asarray(p[2:5], np.float32), 0, 1)
            c1 = np.clip(np.asarray(p[5:8], np.float32), 0, 1)
            col = c0[None, None] * (1 - depth[..., None]) + c1[None, None] * depth[..., None]
            return acc, col
        raise ValueError(eff["kind"])

    def shadow_alpha(self, widths, shadow):
        covs = self.covs_for(widths)
        outer = covs[0] if covs else self.alpha_fill
        core = self._core()
        if core is not None:
            return core.shadow_alpha(widths, shadow), outer
        shape = self.outer_shape(widths)
        dx, dy, blur, op, *_ = shadow
        s = cv2.warpAffine(shape, np.float32([[1, 0, dx], [0, 1, dy]]), (outer.shape[1], outer.shape[0]))
        if blur > 0.05:
            s = cv2.GaussianBlur(s, (0, 0), blur)
        return np.clip(op, 0, 1) * s, outer

    def max_total_width(self):
        """縁全体の幅の上限: 縁とした画素の塗りからの距離(99%点)+2px。"""
        if self.layer_dist is not None and self.dec.radii is not None:
            cap = float(max(self.dec.radii)) + 2.0
            return cap if self.dec.rim_total is None else min(cap, self.dec.rim_total + ANCHOR_TOL)
        d = cv2.resize(self.dist_hi, self.alpha_fill.shape[::-1], interpolation=cv2.INTER_AREA)
        v = d[(self.dec.labels >= 0) & (self.dec.labels < self.n_borders)]
        cap = float(np.percentile(v, 99)) + 2.0 if len(v) else 1e9
        return cap if self.dec.rim_total is None else min(cap, self.dec.rim_total + ANCHOR_TOL)

    def init_widths(self):
        """各層の画素での塗りからの距離から、累積幅の初期値を出す。"""
        if self.layer_dist is not None and self.dec.radii is not None:
            r = [float(v) for v in self.dec.radii]
            steps = [r[k] - (r[k + 1] if k + 1 < len(r) else 0.0) for k in range(len(r))]
            return [0.0 if c else max(0.5, x) for x, c in zip(steps, self.copies)]
        d = cv2.resize(self.dist_hi, self.alpha_fill.shape[::-1], interpolation=cv2.INTER_AREA)
        cum = []
        for k in range(self.n_borders):
            v = d[self.dec.labels == k]
            cum.append(float(np.percentile(v, 75)) + 0.5 if len(v) else 1.0)
        cum = np.maximum.accumulate(np.asarray(cum)[::-1])[::-1]  # 外側ほど大きい
        widths = [cum[k] - (cum[k + 1] if k + 1 < len(cum) else 0) for k in range(len(cum))]
        return [max(0.5, x) for x in widths]

    def refit_colors(self, widths, shadow):
        """幾何を固定すると予測は各色について線形なので、最小二乗で色を解き直す。

        JPEG 等で色差が間引かれている画像では、予測にも同じ間引き(chroma_blur)をかけてから解く。
        間引きの有無は両方解いて誤差の小さい方を採る。
        """
        _, covs = self.render(widths, shadow)
        layers = covs + [self.alpha_fill]
        vis = []  # 各層の「見えている割合」(上に重なる層で隠れる分を引く)
        for i, a in enumerate(layers):
            v = a.copy()
            for b in layers[i + 1:]:
                v = v * (1 - b)
            vis.append(v)
        parts = self.fill_part_masks()
        if parts is not None:
            vis = vis[:-1] + [vis[-1] * part for part in parts]
        base, _ = self.render(widths, shadow, colors=[np.zeros(3)] * len(layers))
        # 色の解は画素を間引いても変わらないので、メモリを抑えるため最大 6 万点に減らす
        ys, xs = np.nonzero(self.roi)
        if OPTS["subsample"] and len(ys) > 60000:
            pick = np.random.default_rng(0).choice(len(ys), 60000, replace=False)
            ys, xs = ys[pick], xs[pick]
        roi = (ys, xs)
        best = None
        # 画像全体のぼけ(動画の拡大・圧縮由来)も線形なので、予測側に同じぼけを掛けて解けば、
        # 細い層の色をぼけによる混ざりからほどける。ぼけ量は数段階を試して誤差最小を採る
        combos = [(c, sg) for c in {"auto": (False, True), "off": (False,), "on": (True,)}[OPTS["chroma"]]
                  for sg in (0.0, 0.75, 1.25, 1.75)]
        for blur, sigma in combos:
            op = _make_op(blur, sigma)
            cols = []  # 層 i の色チャンネル ch を 1 にした像を変換したもの
            for v in vis:
                for ch in range(3):
                    e = np.zeros(3, np.float32)
                    e[ch] = 1
                    cols.append(op(v[..., None] * e)[roi].reshape(-1))
            X = np.stack(cols, axis=1)
            y = (self.img - op(base))[roi].reshape(-1)
            sol, *_ = np.linalg.lstsq(X, y, rcond=None)
            err = float(((X @ sol - y) ** 2).mean())
            if best is None or err < best[0]:
                best = (err, (blur, sigma), sol)
        _, (self.chroma, self.capture_sigma), sol = best
        self.colors = [np.clip(sol[3 * i:3 * i + 3], 0, 1) for i in range(len(vis))]
        # その層だけが見えている内側の画素が十分あれば、その中央値を採る。最小二乗は境目のにじみ
        # (JPEG で鮮やかな色ほどくすむ)に引っ張られるので、内側が取れる層では内側の方が正確
        # 内側の中央値で上書きするのは、ぼけ・圧縮の影響が届かない内側が十分にある層だけ。
        # 細い層では内側にもぼけが届くので、ぼけ込みの最小二乗の解をそのまま使う
        # 各層の「線の中心」(層の中で輪郭から最も遠い画素)の色を使う。ぼけ・圧縮は輪郭から混ざるので、
        # 中心が輪郭から 1.5px 以上離れていれば本来の色が残る。それより細い層はぼけ込みの最小二乗の解を使う
        for i, v in enumerate(vis):
            region = (v >= 0.5) & self.roi
            if region.sum() < 20:
                continue
            core = deepest_core(region)
            if core.sum() >= 10:
                self.colors[i] = np.median(self.img[core], axis=0)
        if parts is not None:
            self.fill_palette = self.colors[len(layers) - 1:]
            self.colors = self.colors[:len(layers) - 1] + [self.fill_palette[0]]
            self.paint_fill()


PIN_TOL = 0.05
SHADOW_WIDEN = 8.0
SHADOW_BLUR_MIN_CAP = 8.0


def _pinned(x, bounds, tol=PIN_TOL):
    return [i for i, (v, (lo, hi)) in enumerate(zip(x, bounds))
            if (lo is not None and v <= lo + tol) or (hi is not None and v >= hi - tol)]


def _shadow_geometry_bounds(bounds4, anchored=False):
    if anchored:
        return [(None, None)] * 3
    return [bounds4[0], bounds4[1], (None, bounds4[2][1])]


def _widened_shadow_bounds(x, blur_cap, max_shadow):
    clip = lambda v: float(np.clip(v, -max_shadow, max_shadow))  # noqa: E731
    return [(clip(x[0] - SHADOW_WIDEN), clip(x[0] + SHADOW_WIDEN)), (clip(x[1] - SHADOW_WIDEN), clip(x[1] + SHADOW_WIDEN)),
            (0, max(SHADOW_BLUR_MIN_CAP, blur_cap)), (0, 1)]


def _shadow_record(shadow):
    dx, dy, blur, op, *col = shadow
    return dict(dx=round(float(dx), 2), dy=round(float(dy), 2), blur=round(abs(float(blur)), 2),
                opacity=round(float(np.clip(op, 0, 1)), 3), color=hexcolor(np.clip(col, 0, 1) * 255))


def _glow_record(p):
    return dict(color=hexcolor(np.clip(p[3:6], 0, 1) * 255), spread=round(abs(float(p[0])), 2),
                blur=round(abs(float(p[1])), 2), opacity=round(float(np.clip(p[2], 0, 1)), 3))


def _effect_region(m, widths, eff):
    a, _ = m.effect(widths, eff)
    covs = m.covs_for(widths)
    outer = covs[0] if covs else m.alpha_fill
    return (a > 0.08) & (outer < 0.3)


def _local_gain(m, widths, eff, region):
    if region.sum() < 30:
        return 0.0
    base = m.loss_on(region, widths)
    return 1 - m.loss_on(region, widths, eff) / max(base, 1e-9)


def effect_evidence(m, widths, eff, residual, exclude=None):
    a, _ = m.effect(widths, eff)
    covs = m.covs_for(widths)
    outer = covs[0] if covs else m.alpha_fill
    region = (a > 0.08) & (outer < 0.3)
    if exclude is not None:
        region &= ~exclude
    core = region & (a >= CORE * float(a.max()))
    near, far = BEYOND
    beyond = ndi.binary_dilation(region, iterations=far) & ~ndi.binary_dilation(region, iterations=near) & (outer < 0.3)
    shift = common_shift(residual[core]) if core.sum() >= 30 else 0.0
    contrast = sector_contrast(cv2.cvtColor(m.img, cv2.COLOR_RGB2Lab), core, beyond, sector_index(outer >= 0.5))
    return shift, contrast, core_reach(ndi.distance_transform_edt(outer < 0.5), core)


def ring_profile(m, widths, reach=14.0, n=SECTORS):
    covs = m.covs_for(widths)
    outer = covs[0] if covs else m.alpha_fill
    ring = (outer < 0.3) & (ndi.distance_transform_edt(outer < 0.5) <= reach)
    sectors = sector_index(outer >= 0.5, n)
    base = ((m.render(widths)[0] - m.img) ** 2).mean(axis=2)
    return [None if (ring & (sectors == k)).sum() < SECTOR_MIN_PIXELS else float(base[ring & (sectors == k)].mean()) for k in range(n)]


def try_extrude_glow(m, widths, shadow, roi_wide, shadow_cand=None, hard=None):
    """立体の影(片側に連続して伸びる)・光彩(全方向にぼけて広がる)・落ち影の候補(shadow_cand)を、どれも
    効果なしから当てた誤差で比べ、採る効果を返す(無ければ None)。shadow は立体の影の初期値の手掛かりに使う落ち影。
    色を問わないよう、残差の大きさ(明暗どちらでも)で向きを測る。
    効果の濃い所で、効果なしの描き直しと元の画の差が 1 つの色の向きにそろっていない候補(字の外の背景の模様や隣の行を、
    平らな色でかぶせて誤差を減らしただけの物)と、効果の濃い所の色がそのすぐ外の色と見分けられない候補(背景の色そのもの)は
    採らない(effects.common_shift・MIN_SHIFT、effects.sector_contrast・MIN_CONTRAST)。"""
    m.glow_at_limit = None
    m.use(True, roi_wide)
    covs = m.covs_for(widths)
    outer = covs[0] if covs else m.alpha_fill
    pred, _ = m.render(widths)
    resid = np.abs(pred - m.img).sum(axis=2) * (outer < 0.5)
    ring = (outer < 0.3) & (cv2.GaussianBlur(outer, (0, 0), 3) > 0.05)
    out_col = np.median(m.img[ring], axis=0) if ring.any() else np.array([0.0, 0.0, 0.0])

    def mean_resid(dx, dy):
        sh = np.roll(np.roll(outer, int(round(dy)), 0), int(round(dx)), 1) * (outer < 0.5)
        a = sh.sum()
        return float((sh * resid).sum() / a) if a >= 30 else 0.0

    cands = []
    cur = shadow
    # 立体の影: 残差が最も片寄る向きに伸ばす
    dirs = sorted(((mean_resid(dx, dy) - mean_resid(-dx, -dy), dx, dy) for dx in range(-6, 7) for dy in range(-6, 7)
                   if (dx or dy) and abs(np.hypot(dx, dy) - 4) < 1.5), reverse=True)
    anchor = None if m.rim_excess is None else extrude_anchor(m.rim_excess)
    if dirs and (anchor is not None or dirs[0][0] > 0.05):
        ang = float(np.degrees(np.arctan2(dirs[0][2], dirs[0][1])))
        inits = [(ang, L) for L in (3, 6, 10, 15, 22, 30)] if anchor is None else [anchor[0]]
        # ぼかしの小さい濃い落ち影が当たっていれば、その向き・長さは立体の影の先端を指している
        if anchor is None and cur is not None and not isinstance(cur, dict) and abs(cur[2]) < 2 and cur[3] > 0.7:
            L0 = float(np.hypot(cur[0], cur[1]))
            a0 = float(np.degrees(np.arctan2(cur[1], cur[0])))
            inits += [(a0, L0 * k) for k in (0.8, 1.0, 1.2, 1.45)]
        best = None
        for ang, L in inits:
            e = {"kind": "extrude", "p": [ang, L, *out_col, *out_col]}
            reg = _effect_region(m, widths, e)
            if reg.sum() < 30:
                continue
            col = np.median(m.img[reg], axis=0)
            e = {"kind": "extrude", "p": [ang, L, *col, *col]}
            l = m.loss(widths, e)
            if best is None or l < best[0]:
                best = (l, e)
        if best:
            x0 = best[1]["p"]
            window = anchor[1] if anchor is not None else [(x0[0] - 25, x0[0] + 25), (1, 45)]
            r = minimize(lambda x: m.loss(widths, {"kind": "extrude", "p": list(x)}), x0, method="Powell",
                         bounds=window + [(0, 1)] * 6,
                         options=dict(xtol=0.02, ftol=1e-8, maxfev=900))
            e = {"kind": "extrude", "p": list(r.x)}
            if _pinned(r.x[:2], [(None, None), (None, 45)] if anchor is not None else [(x0[0] - 25, x0[0] + 25), (None, 45)]):
                if _DEBUG:
                    print("extrude pinned", np.round(r.x[:2], 2).tolist())
            else:
                reg = _effect_region(m, widths, e)
                cands.append((m.loss(widths, e), e, _local_gain(m, widths, e, reg), dirs[0][0]))
    # 光彩: ずれの無い、ぼけた広がり
    if m.rim_excess is None:
        g0 = {"kind": "glow", "p": [2.0, 4.0, 0.8, *out_col]}
        r = minimize(lambda x: m.loss(widths, {"kind": "glow", "p": list(x)}), g0["p"], method="Powell",
                     bounds=[(0, m.glow_spread_limit), (0, m.glow_blur_limit), (0, 1), (0, 1), (0, 1), (0, 1)], options=dict(xtol=0.05, ftol=1e-7, maxfev=500))
        g = {"kind": "glow", "p": list(r.x)}
        sym = abs(dirs[0][0]) if dirs else 0.0
        if _pinned(r.x[:2], [(None, m.glow_spread_limit), (None, m.glow_blur_limit)]):
            m.glow_at_limit = _glow_record(g["p"])
        else:
            cands.append((m.loss(widths, g), g, _local_gain(m, widths, g, _effect_region(m, widths, g)), sym))

    pool = ([] if shadow_cand is None else [shadow_cand]) + ([] if hard is None else [hard])
    for l, e, gain, _ in cands:
        if e["kind"] == "extrude" and e["p"][1] < 2.5:
            continue
        if e["kind"] == "glow" and e["p"][2] < 0.15:
            continue
        pool.append(dict(kind=e["kind"], e=e, loss=l, gain=gain, params=len(e["p"]), pinned=False))
    profile = ring_profile(m, widths)
    one_sided = ring_asymmetry(profile) >= ONE_SIDED
    unexplained = m.img - pred
    for c in pool:
        c["directional"] = (not one_sided) if c["kind"] == "glow" else one_sided
        c["shift"], c["contrast"], c["reach"] = effect_evidence(m, widths, c["e"], unexplained)
    if hard is not None:
        hard_reach = ndi.binary_dilation(m.effect_alpha(widths, hard["e"]) > EFFECT_BG_MIN, iterations=EFFECT_BG_PAD)
        for c in pool:
            if c is not hard and c["kind"] in ("glow", "extrude"):
                c["shift"], c["contrast"], c["reach"] = effect_evidence(m, widths, c["e"], unexplained, hard_reach)
    chosen = choose_effect(pool)
    if _DEBUG:
        print("effect pool", [(c["kind"], round(c["loss"], 5), round(c["gain"], 2), c["params"], c["directional"], round(c["shift"], 3),
                               round(c["contrast"], 1), round(c["reach"], 1)) for c in pool],
              "none", round(m.loss(widths, None), 5), "chosen", chosen["kind"] if chosen else None)
        print("ring profile", [None if v is None else round(v * 1000, 2) for v in profile], "asymmetry", round(ring_asymmetry(profile), 2))
    return chosen["e"] if chosen else None


def try_outer_glow(m, widths, glow):
    """採った光彩の外に、色の違うもう 1 段の光彩が重なっているかを当てはめる。2 段の合成の誤差が 1 段より
    外側の範囲で MIN_GAIN 以上減り、色が内側の光彩と見分けられ、探す範囲の端に張り付かない時だけ採る。"""
    s1, b1 = abs(float(glow["p"][0])), abs(float(glow["p"][1]))
    if s1 >= m.glow_spread_limit - 1:
        return None
    covs = m.covs_for(widths)
    outer = covs[0] if covs else m.alpha_fill
    dist = ndi.distance_transform_edt(outer < 0.5)
    band = (outer < 0.3) & (dist > s1 + b1) & (dist <= m.glow_spread_limit + 2 * m.glow_blur_limit)
    if band.sum() < 30:
        return None
    col = np.median(m.img[band], axis=0)
    bounds = [(s1, m.glow_spread_limit), (0, m.glow_blur_limit), (0, 1), (0, 1), (0, 1), (0, 1)]
    x0 = [min(s1 + 4, m.glow_spread_limit), max(b1 * 2, 3.0), 0.6, *col]
    r = minimize(lambda x: m.loss(widths, ("multi", [{"kind": "glow", "p": list(x)}, glow])), x0, method="Powell",
                 bounds=bounds, options=dict(xtol=0.05, ftol=1e-7, maxfev=500))
    g2 = {"kind": "glow", "p": list(r.x)}
    if r.x[2] < 0.15 or _pinned(r.x[:2], [(None, m.glow_spread_limit), (None, m.glow_blur_limit)]):
        return None
    if _de(np.clip(r.x[3:6], 0, 1), np.clip(glow["p"][3:6], 0, 1)) < 10:
        return None
    region = band & (m.effect(widths, g2)[0] > 0.08)
    if region.sum() < 30:
        return None
    gain = 1 - m.loss_on(region, widths, ("multi", [g2, glow])) / max(m.loss_on(region, widths, glow), 1e-9)
    if _DEBUG:
        print("outer glow", np.round(r.x, 3).tolist(), "gain", round(gain, 3))
    return g2 if gain >= MIN_GAIN else None


# 段ごとの進み具合の範囲(0..1)・その段の当てはめの回数の目安・今していること。回数は 1 行のテロップでの実測(合わせて
# 約 1,500 回、そのうち光彩の当てはめが約 500 回)から。目安を超えても範囲の上端に近づくだけで超えない
_STAGES = {
    "widths": (0.0, 0.2, 300, "stage_widths"),
    "shadow": (0.2, 0.45, 500, "stage_shadow"),
    "effects": (0.45, 0.85, 900, "stage_effects"),
    "finish": (0.85, 1.0, 300, "stage_finish"),
}


class _Progress:
    """当てはめの回数から、段の中の進み具合を 0..1 で知らせる(10 回ごと)。"""

    def __init__(self, report):
        self.report = report
        self.phase = _STAGES["widths"]
        self.count = 0

    def enter(self, name):
        self.phase, self.count = _STAGES[name], 0
        self.report(self.phase[0], msg(self.phase[3]))

    def tick(self):
        self.count += 1
        if self.count % 10 == 0:
            low, high, expected, detail = self.phase
            self.report(low + (high - low) * (1 - float(np.exp(-self.count / expected))), msg(detail))


def _hard_shadow_cand(m, widths, black):
    best = None
    for dy in range(-HARD_REACH, HARD_REACH + 1, HARD_STEP):
        for dx in range(-HARD_REACH, HARD_REACH + 1, HARD_STEP):
            if dx or dy:
                l = m.loss(widths, black([dx, dy, 0.5, 0.8]))
                if best is None or l < best[0]:
                    best = (l, dx, dy)
    if best is None:
        return None
    _, dx0, dy0 = best
    b4 = [(dx0 - HARD_STEP, dx0 + HARD_STEP), (dy0 - HARD_STEP, dy0 + HARD_STEP), (0, HARD_BLUR), (0, 1)]
    r = minimize(lambda x: m.loss(widths, black(x)), [dx0, dy0, 0.5, 0.8], method="Powell",
                 bounds=b4, options=dict(xtol=0.05, ftol=1e-7, maxfev=300))
    x = black(r.x)
    sa, outer = m.shadow_alpha(widths, x)
    where = (sa > 0.08) & (outer < 0.3)
    gain = 1 - m.loss_on(where, widths, x) / max(m.loss_on(where, widths), 1e-9) if where.sum() >= 30 else 0.0
    if _DEBUG:
        print("hard shadow", np.round(r.x, 2).tolist(), "loss", round(float(r.fun), 6), "gain", round(gain, 3))
    if np.hypot(x[0], x[1]) < 1.0 or _pinned(r.x[:2], b4[:2]):
        return None
    return dict(kind="shadow", e=x, loss=float(r.fun), gain=gain, params=4, pinned=False, bounds=b4)


def _shadow_reach(widths, max_shadow: float, spread_limit: float, blur_limit: float) -> int:
    wider = max(0.0, spread_limit - GLOW_SPREAD_MIN) + 3 * max(0.0, blur_limit - GLOW_BLUR_MIN)
    return int(min(sum(widths) + max_shadow, 30) + np.ceil(wider))


def fit(img: np.ndarray, dec: LayerDecomposition, max_shadow=30, region=None, progress=None, tint=None) -> FitResult:
    """progress を渡すと (0..1, 今していること) で段ごと・当てはめ 10 回ごとに知らせる。progress が例外を投げると止まる。"""
    m = Model(img, dec, region=region)
    stages = _Progress(progress) if progress is not None else None
    if stages is not None:
        m.tick = stages.tick
        stages.enter("widths")
    nb = m.n_borders
    widths = m.init_widths()

    max_total = m.max_total_width()

    def fit_widths(shadow=None, xtol=0.02):
        if not nb:
            return []
        # 縁全体の幅は、層分解で縁とした画素の塗りからの距離を上限にする。太い縁では、注目範囲の外まで広げても
        # 誤差が増えない平らな所があり、そこへ飛び出して止まることがある
        x0 = np.clip(np.abs(np.asarray(widths)[m.free_layers]), 0.3, max_total)
        r = minimize(lambda x: m.loss(m.full_widths(x), shadow) + 10.0 * max(0.0, float(np.abs(x).sum()) - max_total),
                     x0, method="Powell", options=dict(xtol=xtol, ftol=1e-8, maxfev=1500))
        return list(m.full_widths(r.x))

    # 1) 層の幅と色: テロップの周りだけで当てる(外の背景は観測そのものなので推定誤差が入らない)
    m.use(False)
    widths = fit_widths()
    m.refit_colors(widths, None)
    widths = fit_widths()

    # 2) 影: 影が落ちうる範囲の背景を推定し直して当てる。オフセットは残差との相関で初期値を出す
    if stages is not None:
        stages.enter("shadow")
    reach = _shadow_reach(widths, max_shadow, m.glow_spread_limit, m.glow_blur_limit)
    roi_wide = ndi.binary_dilation(m.dec.labels >= 0, iterations=reach)
    if m.region is not None:
        roi_wide |= m.region
    m.use(True, roi_wide)
    loss_ns = m.loss(widths)
    pred, covs = m.render(widths)
    outer = covs[0] if covs else m.alpha_fill
    # 影は背景を暗くする。ずらした外形が「テロップの外にはみ出す所」の平均の暗くなり方が最大のずれを初期値にする
    # (合計でなく平均なので、はみ出しが広いだけのずれを選ばない)
    dark = np.clip((pred - m.img).sum(axis=2), 0, None) * (outer < 0.5)
    scores = []
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            if dx == 0 and dy == 0:
                continue
            sh = np.roll(np.roll(outer, dy, 0), dx, 1) * (outer < 0.5)
            area = sh.sum()
            if area >= 30:
                scores.append((float((sh * dark).sum() / area), dx, dy))
    scores.sort(reverse=True)
    # 影の色と濃さは取り替えがきく(黒で薄い≒灰色で濃い)ので、まず黒に固定して形(ずれ・ぼかし・濃さ)を当て、
    # 色を自由にして誤差が 5% 以上下がるときだけ色付きの影とする
    bounds4 = [(-15, 15), (-15, 15), (0, 8), (0, 1)]
    bounds = bounds4 + [(0, 1)] * 3
    black = lambda x: list(x) + [0.0, 0.0, 0.0]  # noqa: E731
    best, best_shift = None, (3, 3)
    anchored = m.rim_excess is not None
    for dx0, dy0 in shadow_seeds(scores, m.rim_excess, max_shadow):  # 暗くなり方の上位3つを粗く当て、最良の1つだけ細かく詰める
        # ずれは初期値の ±4px に限る(背景推定の誤差が遠くに偽の谷を作るため)
        b4 = shadow_window(dx0, dy0, anchored)
        r = minimize(lambda x: m.loss(widths, black(x)), [dx0, dy0, 1.5, 0.6], method="Powell",
                     bounds=b4, options=dict(xtol=0.3, ftol=1e-5, maxfev=120))
        if _DEBUG:
            print("shadow seed", (dx0, dy0), "x", np.round(r.x, 2).tolist(), "loss", round(float(r.fun), 6))
        if best is None or r.fun < best.fun:
            best, best_shift, bounds4 = r, (dx0, dy0), b4
    bounds = bounds4 + [(0, 1)] * 3
    free_color = False
    if best is not None:
        best = minimize(lambda x: m.loss(widths, black(x)), best.x, method="Powell", bounds=bounds4,
                        options=dict(xtol=0.05, ftol=1e-7, maxfev=300))
        if _pinned(best.x[:3], _shadow_geometry_bounds(bounds4, anchored)):
            bounds4 = _widened_shadow_bounds(best.x, m.glow_blur_limit, max_shadow)
            bounds = bounds4 + [(0, 1)] * 3
            best = minimize(lambda x: m.loss(widths, black(x)), best.x, method="Powell", bounds=bounds4,
                            options=dict(xtol=0.05, ftol=1e-7, maxfev=300))
        best.x = np.array(black(best.x))
        col = minimize(lambda x: m.loss(widths, x), best.x, method="Powell", bounds=bounds,
                       options=dict(xtol=0.05, ftol=1e-7, maxfev=300))
        if col.fun < best.fun * 0.95:
            best, free_color = col, True
    shadow = None
    # 影の採否は「影が落ちる所」だけで判定する。実写背景では背景推定の誤差が全体の誤差を支配し、
    # 全体で比べると影の効果が埋もれる。ずれがほぼ無い影(=縁のにじみの吸収)はより強い改善を求める
    sa, outer = m.shadow_alpha(widths, best.x)
    where = (sa > 0.08) & (outer < 0.3)
    gain = 0.0
    if where.sum() >= 30:
        base_l = m.loss_on(where, widths)
        gain = 1 - m.loss_on(where, widths, best.x) / max(base_l, 1e-9)
    offset = float(np.hypot(best.x[0], best.x[1]))
    if _DEBUG:
        print("shadow init", best_shift, "x", np.round(best.x, 2), "gain", round(gain, 3), "n", int(where.sum()))
    geometry_bounds = _shadow_geometry_bounds(bounds4, anchored)
    shadow_at_limit = None
    shadow_cand = None
    if gain >= MIN_GAIN and offset >= 1.0:
        if _pinned(best.x[:3], geometry_bounds):
            shadow_at_limit = _shadow_record(best.x)
        else:
            shadow_cand = dict(kind="shadow", e=list(best.x), loss=m.loss(widths, best.x), gain=gain,
                               params=7 if free_color else 4, pinned=False)

    # 2b) 落ち影・立体の影・光彩を、どれも効果なしから当てた誤差で比べて 1 つ採る
    hard = _hard_shadow_cand(m, widths, black)
    if stages is not None:
        stages.enter("effects")
    shadow = try_extrude_glow(m, widths, shadow_cand["e"] if shadow_cand else None, roi_wide, shadow_cand, hard)
    if hard is not None and shadow is hard["e"]:
        bounds4 = hard["bounds"]
        bounds = bounds4 + [(0, 1)] * 3
        free_color = False
        geometry_bounds = bounds4[:2] + [(None, None)]
    if isinstance(shadow, dict) and shadow["kind"] == "glow":
        outer_glow = try_outer_glow(m, widths, shadow)
        if outer_glow is not None:
            shadow = ("multi", [outer_glow, shadow])
    if isinstance(shadow, list):
        widths_before = list(widths)
        if nb:
            if free_color:
                r = minimize(lambda x: m.loss(np.abs(x[:nb]), x[nb:]), list(widths) + shadow, method="Powell",
                             bounds=[(0, 60)] * nb + bounds, options=dict(xtol=0.03, ftol=1e-8, maxfev=700))
                widths, shadow = list(np.abs(r.x[:nb])), list(r.x[nb:])
            else:
                r = minimize(lambda x: m.loss(np.abs(x[:nb]), black(x[nb:])), list(widths) + shadow[:4],
                             method="Powell", bounds=[(0, 60)] * nb + bounds4,
                             options=dict(xtol=0.03, ftol=1e-8, maxfev=600))
                widths, shadow = list(np.abs(r.x[:nb])), black(r.x[nb:])
            if _pinned(shadow[:3], geometry_bounds):
                shadow_at_limit = _shadow_record(shadow)
                shadow, widths = None, widths_before
    if shadow is not None:
        m.shrink_wide_background(widths, shadow)
        m.use(True, roi_wide)
    else:
        m.use(False)  # 効果が無ければ層の仕上げは周りだけで行う

    # 3) 仕上げ
    if stages is not None:
        stages.enter("finish")
    m.refit_colors(widths, shadow)
    widths = fit_widths(shadow, xtol=0.01)
    sh = glow = extrude = glow_outer = None
    if isinstance(shadow, tuple):
        glow_outer, glow = (_glow_record(e["p"]) for e in shadow[1])
    elif isinstance(shadow, dict) and shadow["kind"] == "glow":
        glow = _glow_record(shadow["p"])
    elif isinstance(shadow, dict) and shadow["kind"] == "extrude":
        p = shadow["p"]
        extrude = dict(angle=round(float(p[0]) % 360, 1), length=round(float(p[1]), 1),
                       color=hexcolor(np.clip(p[2:5], 0, 1) * 255), color_end=hexcolor(np.clip(p[5:8], 0, 1) * 255))
    elif shadow is not None:
        sh = _shadow_record(shadow)
    # 色: 線の中心でグラデか単色かを決め、描き直し→劣化の再現(ぼけ・JPEG)→元画像と比べて詰める
    from .colorfit import refine_layer_colors
    layers, vis = layer_visibility(m, widths, shadow)
    if tint is not None:
        y0, y1, x0, x1 = m.box
        tint = tint[y0:y1, x0:x1]
    specs = refine_layer_colors(m, widths, shadow, layers, vis, tint=tint)
    joins = choose_joins(m, widths, shadow, SS)
    flat = [np.asarray(c).reshape(-1, 3).mean(axis=0) if np.ndim(c) == 3 else c for c in m.colors]
    if m.fill_parts is not None:
        flat[-1] = m.fill_palette[0]
    gloss, glossed_fill = fit_gloss(m)
    bevel, inner_shadow, relief_fill = fit_relief(m)
    final = m.loss(widths, shadow)
    offsets = list(m.dec.offsets) if m.dec.offsets is not None else [None] * nb
    kept_w, kept_c, kept_o = drop_thin_layers(widths, flat[:-1], offsets, flat[-1], outside_color(m))
    borders = border_records(kept_w, kept_c, kept_o, flat[:-1], specs[:-1], joins)
    fill = glossed_fill or relief_fill or specs[-1]
    return FitResult(
        fill=fill,
        borders=borders,
        shadow=sh,
        glow=glow,
        glow_outer=glow_outer,
        extrude=extrude,
        bevel=bevel,
        inner_shadow=inner_shadow,
        gloss=gloss,
        rmse=round(float(np.sqrt(final)) * 255, 2),
        rmse_no_shadow=round(float(np.sqrt(loss_ns)) * 255, 2),
        glow_spread_limit=round(m.glow_spread_limit, 2),
        glow_blur_limit=round(m.glow_blur_limit, 2),
        shadow_at_limit=shadow_at_limit,
        glow_at_limit=m.glow_at_limit if glow is None else None,
        words=_word_records(m),
    )


def fit_gloss(m) -> tuple[dict | None, dict | None]:
    from . import gloss as G
    from .colorfit import grad_map
    current = m.colors[-1] if np.ndim(m.colors[-1]) == 3 else np.broadcast_to(np.asarray(m.colors[-1], np.float32), m.img.shape)
    found = G.fit(m.img, current, m.alpha_fill, m.alpha_fill > 0.95)
    if found is None:
        return None, None
    p, ends = found
    m.colors[-1] = G.shade(grad_map(m.alpha_fill, ends, [0.0, 1.0], 90.0), m.alpha_fill, p)
    return p, {"gradient": {"colors": [hexcolor(c * 255) for c in ends], "angle": 90.0}}


RELIEF_LIT = 90


def fit_relief(m) -> tuple[dict | None, dict | None, str | None]:
    from . import bevel as B
    from . import inset as I
    inside = m.alpha_fill > 0.95
    bases = [(m.colors[-1] if np.ndim(m.colors[-1]) == 3 else np.broadcast_to(np.asarray(m.colors[-1], np.float32), m.img.shape), None)]
    if np.ndim(m.colors[-1]) != 3 and inside.any():
        lit = np.percentile(m.img[inside], RELIEF_LIT, axis=0).astype(np.float32)
        bases.append((np.broadcast_to(lit, m.img.shape), hexcolor(np.clip(lit, 0, 1) * 255)))
    tried = []
    for k, mod in enumerate((B, I)):
        for base, fill in bases:
            p = mod.fit(m.img, base, m.alpha_fill, inside)
            if p is not None:
                shaded = mod.shade(base, m.alpha_fill, p)
                tried.append((float(((shaded - m.img)[inside] ** 2).mean()), k, p, shaded, fill))
    plain = float(((bases[0][0] - m.img)[inside] ** 2).mean()) if inside.any() else 0.0
    tried = [t for t in tried if t[4] is None or t[0] <= (1 - I.MIN_GAIN) * plain]
    if not tried:
        return None, None, None
    _, k, p, shaded, fill = min(tried, key=lambda t: t[0])
    m.colors[-1] = shaded
    return (p, None, fill) if k == 0 else (None, p, fill)


def _word_records(m) -> list | None:
    parts = m.fill_part_masks()
    if parts is None:
        return None
    ink = m.alpha_fill >= 0.5
    total = max(int(ink.sum()), 1)
    return [dict(color=hexcolor(np.clip(c, 0, 1) * 255), share=round(float((ink & part).sum()) / total, 3))
            for c, part in zip(m.fill_palette[1:], parts[1:])]
