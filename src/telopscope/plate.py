# SPDX-License-Identifier: MIT
"""背景プレート（字の下に敷いた一色の角丸の板）を切り抜きの中から見つけ、形と色を測る。

字の形を知る前に使えるよう、層分解の前に探す（板があると、層分解は板そのものを塗りと取る。白い板・黒い板など）。

見つけ方: 一様な色の山ごとに、その色の画素の穴（板の上の字）を埋めた所の中の一番大きい矩形を、辺が埋まる所まで広げた物が、
- 切り抜きの端に触れず、切り抜きの中で十分大きい（PLATE_MIN_AREA 以上）
- 中に別の色の物（字）が PLATE_MIN_CONTENT 以上ある
- 板の色が矩形の中の地で（PLATE_MIN_SHARE 以上）、4 辺の内側が板の色で埋まる
- すぐ外の色が板の色と違い（PLATE_OUT_DE より離れる）、2 辺以上がくっきりしている（辺の内と外の色差が PLATE_EDGE_DE 以上）
ならその矩形を板とする。背景一面の色（端に触れる）・縁の太い字（字の形は矩形を大きく埋めない）は板にしない。
板の色が背景の似た色の所（黒い板の下の暗い物など）とつながっても、矩形で取るので板の形だけが残る。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .layers import find_flat_modes, to_lab

PLATE_TOL = 14.0          # 板の色からの色差（Lab）がこれ未満の画素を板の色とみなす
PLATE_MODES = 6           # 板の色の候補として見る、画素の多い一様な色の数
PLATE_SIDE_COVER = 0.55   # 板の芯の矩形を外へ広げる時、外の 1 列が埋まっている割合の下限（角丸の半径が短い辺の 1/4 でも外の端の列は 0.5 を超える）
PLATE_EDGE_COVER = 0.9    # 4 辺の内側（3px 内・角丸を除いた真ん中の半分）が板の色で埋まる割合の下限
PLATE_MIN_AREA = 0.12     # 外接矩形が切り抜きの面積に占める割合の下限
PLATE_MIN_CONTENT = 0.03  # 板の中の、板の色でない画素（字）の割合の下限
PLATE_OUT_DE = 15.0       # 板のすぐ外の色（中央値）と板の色の色差の下限
PLATE_EDGE_DE = 12.0      # 辺の 3px 内と 3px 外の色差（辺ごとの中央値）の下限。2 辺以上で満たす
PLATE_MIN_SHARE = 0.5     # 板の矩形の中で、板の色の画素が占める割合の下限（字は板の上に乗る物）
SEE_TEXT_DE = 30.0        # 板の中で、板の色からこれ以上離れた画素を字とみなし、透けの測りから外す
SEE_TEXT_PAD = 4          # 字とみなした画素から外す幅（px。縁とにじみ）
SEE_RING = 3              # 板の外の背景として見る所を、板の矩形から離す幅（px）
SEE_MIN_SPREAD = 6.0      # 板の外の背景の明るさのばらつき（L の四分位範囲）の下限。これ未満の一色の背景では透けを測れず不透明として返す
SEE_OPAQUE = 0.12         # 板の中のばらつき ÷ 板の外のばらつき がこれ未満なら不透明（圧縮のにじみの分）
SEE_MIN_OPACITY = 0.3     # 推し量った濃さの下限
SEE_MIN_PIXELS = 200      # 板の中・外の、測りに使う画素の数の下限
FRAME_SCAN = 24
FRAME_START = 5
FRAME_TOL = 14.0
FRAME_SHARE = 0.8
FRAME_MIN_WIDTH = 2
FRAME_MIN_SIDES = 2
FRAME_SIDE_DE = 15.0


def _hex(c) -> str:
    r, g, b = (int(round(float(v))) for v in np.clip(c, 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


def _rr_mask(shape, x0, y0, x1, y1, r) -> np.ndarray:
    m = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(m).rounded_rectangle((x0, y0, x1 - 1, y1 - 1), radius=int(round(r)), fill=255)
    return np.asarray(m, np.float32) / 255


def fit_rounded_rect(mask: np.ndarray) -> tuple[int, int, int, int, float]:
    """角丸矩形 (x0, y0, x1, y1, 半径) を当てはめる。辺は角を除いた直線部分の輪郭の位置の中央値、半径は描いた角丸矩形が
    マスクと一番重なる値。"""
    ys, xs = np.nonzero(mask)
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    hh, ww = by1 - by0, bx1 - bx0

    def first(a):
        idx = np.nonzero(a)[0]
        return (idx.min(), idx.max() + 1) if len(idx) else (None, None)

    rows = np.arange(by0 + hh // 4, by1 - hh // 4)
    cols = np.arange(bx0 + ww // 4, bx1 - ww // 4)
    lefts, rights = zip(*[first(mask[y, :]) for y in rows]) if len(rows) else ((bx0,), (bx1,))
    tops, bots = zip(*[first(mask[:, x]) for x in cols]) if len(cols) else ((by0,), (by1,))

    def med(v, d):
        got = [u for u in v if u is not None]
        return int(np.median(got)) if got else d

    x0, x1, y0, y1 = med(lefts, bx0), med(rights, bx1), med(tops, by0), med(bots, by1)
    region = np.zeros(mask.shape, bool)
    region[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = True
    p = mask.astype(np.float32)
    best = (-1.0, 0.0)
    for r in range(0, max(1, min(x1 - x0, y1 - y0) // 2 + 1)):
        m = _rr_mask(mask.shape, x0, y0, x1, y1, r)
        score = float(np.minimum(m, p)[region].sum() / max(np.maximum(m, p)[region].sum(), 1e-6))
        if score > best[0]:
            best = (score, float(r))
    return x0, y0, x1, y1, best[1]


def _edges(lab: np.ndarray, near: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> list[tuple[float, float]]:
    """上・下・左・右の辺ごとの (辺の 3px 内と 3px 外の色差の中央値, 辺の 3px 内が板の色の割合)。角丸の所は除く
    （色差は板の色の画素の所だけで測る）。"""
    h, w = near.shape
    cy, cx = max(1, (y1 - y0) // 4), max(1, (x1 - x0) // 4)  # 角丸を避け、辺の真ん中の半分だけ見る
    out = []
    for inner, outer in (((y0 + 3, slice(x0 + cx, x1 - cx)), (y0 - 3, slice(x0 + cx, x1 - cx))),
                         ((y1 - 4, slice(x0 + cx, x1 - cx)), (y1 + 2, slice(x0 + cx, x1 - cx))),
                         ((slice(y0 + cy, y1 - cy), x0 + 3), (slice(y0 + cy, y1 - cy), x0 - 3)),
                         ((slice(y0 + cy, y1 - cy), x1 - 4), (slice(y0 + cy, y1 - cy), x1 + 2))):
        yo, xo = outer
        if isinstance(yo, int) and not 0 <= yo < h or isinstance(xo, int) and not 0 <= xo < w:
            out.append((0.0, 0.0))
            continue
        ok = near[inner]
        de = float(np.median(np.linalg.norm(lab[inner][ok] - lab[outer][ok], axis=-1))) if ok.sum() >= 5 else 0.0
        out.append((de, float(ok.mean()) if ok.size else 0.0))
    return out


def largest_rect(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """mask の中の、全部が True の一番大きい軸に沿った矩形 (x0, y0, x1, y1)。無ければ None（行ごとの柱の高さで探す）。"""
    h, w = mask.shape
    heights = np.zeros(w + 1, np.int64)
    best: tuple[int, tuple[int, int, int, int] | None] = (0, None)
    for y in range(h):
        heights[:w] = np.where(mask[y], heights[:w] + 1, 0)
        hs = heights.tolist()
        stack: list[int] = []
        for x in range(w + 1):
            while stack and hs[stack[-1]] >= hs[x]:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = hs[top] * (x - left)
                if area > best[0]:
                    best = (area, (left, y - hs[top] + 1, x, y + 1))
            stack.append(x)
    return best[1]


def _grow(filled: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """矩形の各辺を、外の 1 列（1 行）が今の辺の長さの PLATE_SIDE_COVER 以上埋まっている間、外へ広げる。"""
    h, w = filled.shape
    x0, y0, x1, y1 = rect
    moved = True
    while moved:
        moved = False
        if y0 > 0 and filled[y0 - 1, x0:x1].mean() >= PLATE_SIDE_COVER:
            y0, moved = y0 - 1, True
        if y1 < h and filled[y1, x0:x1].mean() >= PLATE_SIDE_COVER:
            y1, moved = y1 + 1, True
        if x0 > 0 and filled[y0:y1, x0 - 1].mean() >= PLATE_SIDE_COVER:
            x0, moved = x0 - 1, True
        if x1 < w and filled[y0:y1, x1].mean() >= PLATE_SIDE_COVER:
            x1, moved = x1 + 1, True
    return x0, y0, x1, y1


def _spread(values: np.ndarray) -> float:
    return float(np.percentile(values, 75) - np.percentile(values, 25))


def see_through(img: np.ndarray, lab: np.ndarray, rect: np.ndarray, inner: tuple[int, int, int, int],
                seen) -> tuple[float, np.ndarray]:
    """半透明の板の (濃さ, 板そのものの RGB)。板の中の背景の模様は (1 - 濃さ) に薄まって見えるので、板の中と外の明るさの
    ばらつきの比を 1 - 濃さ とし、板の中の平均 = 濃さ × 板の色 + (1 - 濃さ) × 外の平均 から板の色を戻す（板の下の背景は
    外と同じ様子とみなす）。外が一色で模様が無い・測れる画素が少ない・比が小さい時は (1.0, 見えた色)。"""
    h, w = rect.shape
    x0, y0, x1, y1 = inner
    box = np.zeros((h, w), bool)
    box[y0:y1, x0:x1] = True
    text = box & (np.linalg.norm(lab - np.median(lab[box], axis=0), axis=2) >= SEE_TEXT_DE)
    inside = box & ~ndi.binary_dilation(text, iterations=SEE_TEXT_PAD)
    outside = ~ndi.binary_dilation(rect, iterations=SEE_RING)
    opaque = (1.0, np.asarray(seen, float))
    if inside.sum() < SEE_MIN_PIXELS or outside.sum() < SEE_MIN_PIXELS:
        return opaque
    spread_out = _spread(lab[..., 0][outside])
    if spread_out < SEE_MIN_SPREAD:
        return opaque
    ratio = _spread(lab[..., 0][inside]) / spread_out
    if ratio < SEE_OPAQUE:
        return opaque
    alpha = float(np.clip(1.0 - ratio, SEE_MIN_OPACITY, 1.0))
    mean_in = img[inside].astype(float).mean(axis=0)
    mean_out = img[outside].astype(float).mean(axis=0)
    return round(alpha, 2), np.clip((mean_in - (1.0 - alpha) * mean_out) / alpha, 0, 255)


def _side_frame(lines: list[np.ndarray], plate_lab: np.ndarray, room: int) -> tuple[int, np.ndarray, bool] | None:
    meds = [np.median(line, axis=0) for line in lines]
    for start in range(min(FRAME_START, len(meds) - 2)):
        color = np.median(meds[start:start + 3], axis=0)
        if np.linalg.norm(color - plate_lab) >= PLATE_OUT_DE and max(np.linalg.norm(m - color) for m in meds[start:start + 3]) < FRAME_TOL:
            break
    else:
        return None
    end = start + 1
    while end < len(lines) and float((np.linalg.norm(lines[end] - color, axis=-1) < FRAME_TOL).mean()) >= FRAME_SHARE:
        end += 1
    if end - start < FRAME_MIN_WIDTH:
        return None
    if end < len(lines):
        return end, color, True
    return (end, color, False) if room < FRAME_SCAN else None


def _frame(img: np.ndarray, lab: np.ndarray, x0: int, y0: int, x1: int, y1: int,
           plate_lab: np.ndarray) -> tuple[int, str] | None:
    h, w = lab.shape[:2]
    cy, cx = max(1, (y1 - y0) // 4), max(1, (x1 - x0) // 4)
    sides = ((lambda d: (y0 - 1 - d, slice(x0 + cx, x1 - cx)), y0),
             (lambda d: (y1 + d, slice(x0 + cx, x1 - cx)), h - y1),
             (lambda d: (slice(y0 + cy, y1 - cy), x0 - 1 - d), x0),
             (lambda d: (slice(y0 + cy, y1 - cy), x1 + d), w - x1))
    found = []
    for at, room in sides:
        lines = [lab[at(d)] for d in range(min(FRAME_SCAN, room))]
        got = _side_frame(lines, plate_lab, room) if len(lines) >= 3 else None
        if got is not None:
            found.append((*got, [img[at(d)] for d in range(got[0])]))
    groups = [[f for f in found if np.linalg.norm(f[1] - ref[1]) <= FRAME_SIDE_DE] for ref in found]
    found = max(groups, key=len, default=[])
    closed = [width for width, _, seen, _ in found if seen]
    if not closed or len(found) < FRAME_MIN_SIDES:
        return None
    pixels = np.concatenate([np.concatenate([p.reshape(-1, 3) for p in band]) for _, _, _, band in found])
    return int(np.median(closed)), _hex(np.median(pixels, axis=0))


def find_plate(img: np.ndarray) -> dict | None:
    """RGB の切り抜きから背景プレートを探す。見つかれば {x, y, w, h, radius, color, opacity, border_width, border_color,
    inner: (x0, y0, x1, y1)}（inner は板の中で角丸を外した、字を測るための範囲）。無ければ None。"""
    lab = to_lab(img)
    h, w = lab.shape[:2]
    modes = sorted(find_flat_modes(lab), key=lambda m: -m.count)[:PLATE_MODES]
    for mode in modes:
        near = np.linalg.norm(lab - mode.lab, axis=2) < PLATE_TOL
        filled = ndi.binary_fill_holes(near)
        core = largest_rect(filled)
        if core is None or (core[2] - core[0]) * (core[3] - core[1]) < PLATE_MIN_AREA * h * w:
            continue
        x0, y0, x1, y1 = _grow(filled, core)
        if y0 <= 1 or x0 <= 1 or y1 >= h - 1 or x1 >= w - 1:
            continue
        rect = np.zeros((h, w), bool)
        rect[y0:y1, x0:x1] = True
        comp = filled & ndi.binary_dilation(rect, iterations=2)
        content = comp & ~near
        if content.sum() < PLATE_MIN_CONTENT * comp.sum():
            continue
        ring = ndi.binary_dilation(rect, iterations=6) & ~ndi.binary_dilation(rect, iterations=2)
        if not ring.any() or float(np.linalg.norm(np.median(lab[ring], axis=0) - mode.lab)) <= PLATE_OUT_DE:
            continue
        if (near & rect).sum() < PLATE_MIN_SHARE * rect.sum():
            continue  # 板の中は板の色が地。太い縁の字の塊（縁の中に塗りの色が広く入る）を板にしない
        edges = _edges(lab, near, x0, y0, x1, y1)
        if min(cover for _, cover in edges) < PLATE_EDGE_COVER or sum(de >= PLATE_EDGE_DE for de, _ in edges) < 2:
            continue  # 4 辺とも内側が板の色で埋まり、2 辺以上で外との境がくっきりしている（残りの辺は外の暗い物と接してよい）
        rx0, ry0, rx1, ry1, radius = fit_rounded_rect(comp)
        color = np.median(img[comp & near & ~ndi.binary_dilation(content, iterations=3)], axis=0)
        inset = int(np.ceil(0.3 * radius)) + 3  # 角丸の欠けが入らない（半径の 0.293 倍より内）
        inner = (rx0 + inset, ry0 + inset, rx1 - inset, ry1 - inset)
        if inner[2] - inner[0] < 8 or inner[3] - inner[1] < 8:
            continue
        opacity, color = see_through(img, lab, rect, inner, color)
        bw, bc = _frame(img, lab, rx0, ry0, rx1, ry1, mode.lab) or (0, "#000000")
        return {"x": int(rx0 - bw), "y": int(ry0 - bw), "w": int(rx1 - rx0 + 2 * bw), "h": int(ry1 - ry0 + 2 * bw),
                "radius": round(radius + bw if radius >= FRAME_MIN_WIDTH else radius, 1), "color": _hex(color), "opacity": opacity,
                "border_width": bw, "border_color": bc, "inner": tuple(int(v) for v in inner)}
    return None
