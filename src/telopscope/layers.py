# SPDX-License-Identifier: MIT
"""色の層分解: 塗り(文字本体)を見つけ、そこからの距離ごとに色をたどって縁の層を並べる。

考え方
- テロップの塗りや縁は単色なので、局所的に平坦な画素の色分布に鋭い山ができる(=色の候補)。
- 塗りは「画像の端から最も深い所にある単色」。端に接する連結成分は背景として扱う。
- 塗りからの距離が同じ画素を集めると、縁の範囲ではほぼ全部が同じ色になる(純度が高い)。
  背景は場所ごとに色が違うので純度が下がる。純度が高い区間の並びがそのまま縁の層になる。
  同じ色が別の層で再登場しても(白文字・黒縁・白縁など)距離の区間が違うので区別できる。
"""
import threading
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import rim, strata
from .messages import text as msg


@dataclass
class Mode:
    lab: np.ndarray
    rgb: np.ndarray  # 0..255 float
    count: int


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    px = cv2.cvtColor(lab.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(px.reshape(3) * 255.0, 0, 255)


def flat_mask(lab: np.ndarray, flat_std=3.0, win=3) -> np.ndarray:
    """局所的に平坦な画素。平坦さは明度だけで見る(JPEG は色差成分を間引くので、細い線では色が隣ににじむ)。"""
    L = lab[..., 0]
    mean = cv2.blur(L, (win, win))
    sq = cv2.blur(L * L, (win, win))
    std = np.sqrt(np.clip(sq - mean * mean, 0, None))
    # 細い線の中心は窓の中に輪郭が入るが、左右対称なので中心差分の勾配は小さい
    gy, gx = np.gradient(L)
    return (std < flat_std) | (np.hypot(gx, gy) < flat_std * 0.7)


def find_flat_modes(lab: np.ndarray, flat_std=3.0, merge_de=12.0, min_count=None, win=3, region=None) -> list[Mode]:
    flat = flat_mask(lab, flat_std, win)
    if region is not None:
        flat &= region
    pts = lab[flat]
    if min_count is None:
        min_count = max(20, int(0.0001 * lab.shape[0] * lab.shape[1]))
    if len(pts) == 0:
        return []
    keys, inv, counts = np.unique(np.floor(pts / 4).astype(np.int32), axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    centers = []
    for i in np.argsort(-counts):
        if counts[i] < min_count:
            break
        c = pts[inv == i].mean(axis=0)
        if all(np.linalg.norm(c - o) > merge_de for o in centers):
            centers.append(c)
    modes = []
    for c in centers:
        near = pts[np.linalg.norm(pts - c, axis=1) < 6]
        if len(near):
            c = near.mean(axis=0)
        modes.append(Mode(lab=c, rgb=lab_to_rgb(c), count=int(len(near))))
    return modes


@dataclass
class LayerDecomposition:
    modes: list  # 外側→内側。最後が塗り
    labels: np.ndarray  # 画素ごとの層の添字(modes と同じ並び)。-1 はどの層でもない
    outside: np.ndarray  # bool。テロップ外
    rejected: list
    profile: list | None = None  # 診断用: 距離ごとの (最多の色, 純度, 画素数)
    rim_excess: tuple | None = None
    rim_total: float | None = None
    offsets: list | None = None
    radii: list | None = None
    words: list | None = None
    soft_reach: float | None = None


def _label_modes(lab, modes, assign_de):
    centers = np.stack([m.lab for m in modes])
    best = np.full(lab.shape[:2], np.inf, np.float32)
    lbl = np.full(lab.shape[:2], -1, np.int32)
    for i, c in enumerate(centers):  # 色ごとに回してメモリを抑える
        d = np.linalg.norm(lab - c, axis=2)
        upd = d < best
        best[upd] = d[upd]
        lbl[upd] = i
    lbl[best >= assign_de] = -1
    return lbl


def _edge_components(mask, edge):
    cc, n = ndi.label(mask)
    ids = np.unique(cc[edge & mask])
    return np.isin(cc, ids[ids > 0])


AREA_VOTE_PURITY = 0.6
AREA_VOTE_SHARE = 0.5
AREA_VOTE_REPAIR = 0.25
_DEBUG = False


class _State(threading.local):
    similar = None  # decompose 中だけ設定する。色候補どうしの「同じ色」判定


_STATE = _State()


def _clean(mask, min_size=15):
    cc, n = ndi.label(mask)
    if not n:
        return mask
    sizes = np.bincount(cc.ravel())
    return mask & (sizes[cc] >= min_size)


def _profile(dist, lbl, n_modes, max_dist, region=None):
    """距離 1px ごとに、最多の色・純度・画素数。色の付かない中間画素は数えない。"""
    profile = []
    for b in range(1, max_dist + 1):
        band = (dist > b - 1) & (dist <= b)
        if region is not None:
            band &= region
        ring = band & (lbl >= 0)
        n = int(ring.sum())
        if n == 0:
            profile.append((-1, 0.0, 0, 0.0))
            continue
        cnt = np.bincount(lbl[ring], minlength=n_modes)
        k = int(cnt.argmax())
        same = cnt[_STATE.similar[k]].sum() if _STATE.similar is not None else cnt[k]
        # cover: 色の付かない画素も含めた帯全体のうちその色の割合。縁は一周するが、影は片側だけ
        profile.append((k, float(same / n), n, float(same / max(int(band.sum()), 1))))
    return profile


def _runs(profile, fill_i, min_purity):
    """純度の高い区間を連ねる。最初の数px は輪郭の中間色で純度が落ちるので飛ばしてよい。"""
    runs = []  # [mode, start, end]
    for b, (k, pur, n, cover) in enumerate(profile):
        if pur >= min_purity:
            if runs and runs[-1][0] == k and runs[-1][2] >= b - 4:
                runs[-1][2] = b + 1
            else:
                runs.append([k, b, b + 1])
        elif b > 3 and not (runs and runs[-1][2] >= b - 4):
            break  # 層の境目の中間色は細いフォントで数px に広がるので 4px までは待つ
    if runs and runs[0][0] == fill_i and runs[0][1] <= 2:
        runs = runs[1:]  # 塗りの輪郭の名残
    # 1px の区間は、純度が高く外側に別の区間が続くときだけ細い縁として残す
    keep = []
    for j, r in enumerate(runs):
        if r[2] - r[1] >= 2:
            keep.append(r)
        elif j + 1 < len(runs) and profile[r[1]][1] >= 0.8:
            keep.append(r)
    return keep


SAME_LAYER_TOUCH = 0.5  # 平らな画素どうしが接する数 ÷ 小さい方の色の平らな画素の数の平方根(広がりの長さ)
SAME_LAYER_SIDE_BY_SIDE = 0.15  # 片方の区間の帯に、もう片方の色が混ざる割合の上限(これ以上なら横並び)


def _band_share(dist, lbl, s, e, k):
    band = (dist > s) & (dist <= e) & (lbl >= 0)
    return float((band & (lbl == k)).sum() / max(int(band.sum()), 1))


def _same_layer(a, ra, b, rb, dist, lbl, flat):
    """色の近い 2 つの区間(a が内、b が外)を 1 つの層とみなしてよいか。

    1 つの層とみなせるのは次のどちらか:
    - 平らな所どうしが画の中で直に接している(同じ層の圧縮の揺れ・グラデで、色の山が 2 つに割れた物)
    - 内と外に順に並び、同じ距離の帯に横並びでは出ない(縁とその外の光彩など)
    どちらでもない、つまり接しないのに同じ距離の帯に横並びで出る 2 色は、塗りの候補を挟んだ両側にある別の物。
    例えば、細い縁や影のかけらを塗りと取ると、その片側に白い字、反対側に字と似た明るい背景が同じ距離で並ぶ
    (白と背景が色差 約 20 で「似た色」の内に入る時)。
    """
    fa, fb = flat & (lbl == a), flat & (lbl == b)
    near = int((ndi.binary_dilation(fa) & fb).sum())
    if near >= SAME_LAYER_TOUCH * np.sqrt(max(min(int(fa.sum()), int(fb.sum())), 1)):
        return True
    # 1px の区間は層と層の境目の中間色の帯で、両隣の色が混ざるのが当たり前なので、横並びは幅のある区間の帯でだけ見る
    side = max([_band_share(dist, lbl, r[1], r[2], other) for r, other in ((ra, b), (rb, a)) if r[2] - r[1] >= 2],
               default=0.0)
    return side < SAME_LAYER_SIDE_BY_SIDE


STACK_MIN_PX = 3  # 色の近い 2 区間を別の縁とみなす、どちらの区間にも要る幅(px)
STACK_GRAD = 6.0  # その境目の色の移りの鋭さ(色差の勾配の中央値)の下限


def _stacked(a, b, dist, grad):
    if a[0] == b[0] or a[2] - a[1] < STACK_MIN_PX or b[2] - b[1] < STACK_MIN_PX:
        return False
    best = 0.0
    for d in range(a[2] - 1, max(b[1] + 1, a[2] + 1)):
        band = (dist > d) & (dist <= d + 1)
        if band.any():
            best = max(best, float(np.median(grad[band])))
    return best >= STACK_GRAD


def _edge_mixture(merged, r, modes, fill_i, later):
    short = merged[-1]
    if len(short) != 3 or short[2] - short[1] >= STACK_MIN_PX or r[2] - r[1] < STACK_MIN_PX:
        return False
    if len(merged) < 2 and short[0] not in {x[0] for x in later}:
        return False
    inside = modes[merged[-2][0]] if len(merged) > 1 else modes[fill_i]
    return _mix_distance(modes[short[0]].rgb, inside.rgb, modes[r[0]].rgb) < RING_MIX_DE


def _merge_runs(runs, modes, fill_i, min_de=25.0, dist=None, lbl=None, flat=None, grad=None, wide=None, beyond=()):
    """隣り合う区間の色が近ければ(輪郭の中間色など)1つにまとめる。塗りに近い色は塗りの一部とみなす。

    dist・lbl・flat を渡すと、色が近くても 1 つの層とみなせない 2 区間(_same_layer)はまとめない。
    wide(dict)を渡すと、STACK_MIN_PX 未満の短い区間に幅のある区間をまとめた時、(色, 始まり)→幅のある区間の色を入れる。
    """
    merged = []
    for k, r in enumerate(runs):
        prev = modes[merged[-1][0]].lab if merged else modes[fill_i].lab
        if np.linalg.norm(modes[r[0]].lab - prev) < min_de:
            if merged and grad is not None and _stacked(merged[-1], r, dist, grad):
                merged.append(list(r))
                continue
            if merged and flat is not None and not _same_layer(merged[-1][0], merged[-1], r[0], r, dist, lbl, flat):
                merged.append(list(r))
                continue
            if merged:
                if grad is not None and _edge_mixture(merged, r, modes, fill_i, list(runs[k + 1:]) + list(beyond)):
                    merged[-1][0] = r[0]
                elif wide is not None and len(merged[-1]) == 3 and merged[-1][2] - merged[-1][1] < STACK_MIN_PX <= r[2] - r[1]:
                    wide[merged[-1][0], merged[-1][1]] = r[0]
                merged[-1].append(merged[-1][2])  # まとめる前の境目(外周の候補として残す)
                merged[-1][2] = r[2]
            continue
        merged.append(list(r))
    return merged


RING_MIX_DE = 12.0
RING_MIX_FROM = AREA_VOTE_PURITY
RING_SHADE_SHARE = 0.5
VOTE_MIN_PX = 30  # 多数決の数に入れる成分の最小面積(背景の小さな粒は周りの色がまちまちで投票せず、数だけ増やして字の多数決を崩す)


def _edge_mixture_modes(own, dom, modes, cache):
    if (own, dom) not in cache:
        cache[own, dom] = np.array([not _STATE.similar[dom][j] and not _STATE.similar[own][j]
                                    and _mix_distance(m.rgb, modes[own].rgb, modes[dom].rgb) < RING_MIX_DE
                                    for j, m in enumerate(modes)])
    return cache[own, dom]


def _consistent_components(fill, lbl, grad, ring=3, modes=None):
    """塗りの連結成分のうち、文字らしいものだけ残す。

    縁のある文字なら、どの成分も周りを同じ色の縁で囲まれている。その色で囲まれた成分が過半なら、それだけ残す。
    縁が無い文字なら周りの色はまちまちなので、輪郭が鋭い成分だけ残す(ぼけた背景の塊を除く)。
    周りの色を数える時、塗りの色と周りの色の中間色(輪郭のにじみ)は数えない。縦横にまっすぐな細い線は、輪郭の
    にじみが同じ値でそろい、色の候補になって周りの 3 割を占めるので、数えると純度が条件に届かず塗りから外れる。
    2 つ以上の成分から ring 以内にある画素(細い線の間のすき間)も数えない。すき間は白と字の色の中間色になり、
    「言」の横線のように線が詰まった字が塗りから外れる。
    """
    cc, n = ndi.label(fill)
    if n == 0:
        return fill
    sizes = np.bincount(cc.ravel())
    grown = ndi.grey_dilation(cc, size=(2 * ring + 1, 2 * ring + 1))
    low = ndi.grey_erosion(np.where(cc > 0, cc, n + 1), size=(2 * ring + 1, 2 * ring + 1))
    around = (grown > 0) & (cc == 0) & (lbl >= 0)
    between = around & (low <= n) & (low != grown)
    rim = (grown > 0) & (cc == 0)
    info = []
    mixtures = {}
    painted = lbl[fill & (lbl >= 0)] if modes is not None else []
    main = int(np.bincount(painted).argmax()) if len(painted) else -1
    for c in range(1, n + 1):
        a = around & (grown == c)
        if (a & ~between).any():
            a &= ~between
        dom, pur = -1, 0.0
        if a.any():
            cnt = np.bincount(lbl[a], minlength=_STATE.similar.shape[0])
            k = int(cnt.argmax())
            dom, pur = k, float(cnt[_STATE.similar[k]].sum() / a.sum())
            inside = lbl[(cc == c) & (lbl >= 0)] if main >= 0 and pur >= RING_MIX_FROM else []
            if len(inside) and int(np.bincount(inside).argmax()) == main:
                cnt = np.where(_edge_mixture_modes(main, k, modes, mixtures), 0, cnt)
                pur = float(cnt[_STATE.similar[k]].sum() / max(int(cnt.sum()), 1))
        r = rim & (grown == c)
        sharp = float(np.median(grad[r])) if r.any() else 0.0
        info.append((c, dom, pur, sharp))
    # 文字は成分の数が多い(字や画ごとに分かれる)ので、面積でなく成分の数で多数決する
    area_keep = None
    by_area = {}
    for c, dom, pur, sharp in info:
        if pur >= AREA_VOTE_PURITY and dom >= 0:
            key = int(np.nonzero(_STATE.similar[dom])[0][0])
            by_area[key] = by_area.get(key, 0) + int(sizes[c])
    if by_area:
        key, area = max(by_area.items(), key=lambda kv: kv[1])
        if area >= AREA_VOTE_SHARE * int(sizes[1:].sum()):
            keep = [c for c, dom, pur, sharp in info if pur >= AREA_VOTE_PURITY and dom >= 0 and _STATE.similar[key][dom]]
            area_keep = np.isin(cc, keep)

    def settle(kept):
        return area_keep if area_keep is not None and kept.sum() < AREA_VOTE_REPAIR * fill.sum() else kept

    by_mode = {}
    for c, dom, pur, sharp in info:
        if pur >= 0.7 and dom >= 0:
            key = int(np.nonzero(_STATE.similar[dom])[0][0])  # 同じ色のまとまりを代表する添字
            by_mode[key] = by_mode.get(key, 0) + 1
    if by_mode:
        key, count = max(by_mode.items(), key=lambda kv: kv[1])
        if count >= max(2, 0.4 * int((sizes[1:] >= VOTE_MIN_PX).sum())):
            won = [dom for c, dom, pur, sharp in info if pur >= 0.7 and dom >= 0 and _STATE.similar[key][dom]]
            shade = _STATE.similar[won].mean(axis=0)
            keep = [c for c, dom, pur, sharp in info
                    if pur >= 0.7 and dom >= 0 and (_STATE.similar[key][dom] or shade[dom] >= RING_SHADE_SHARE)]
            return settle(np.isin(cc, keep))
    keep = [c for c, dom, pur, sharp in info if sharp >= 6]  # ぼけた背景の塊は 1〜3、淡い背景に重なる文字でも 6 以上
    return settle(np.isin(cc, keep) if keep else fill)


def _explained(run, dist, lbl, cand, enclosed=None):
    """その色の連結成分のうち、帯の中に収まっている割合。

    本物の縁は塗りから一定距離の帯にすべて収まる。図と地の取り違え(文字の穴を塗りと誤る等)では、
    縁に見える色が帯の外まで広がるので割合が下がる。
    enclosed(塗りに囲まれた穴)を渡すと、帯のその色の画素の HOLE_BORDER_SHARE 以上が穴の中にある時は 0 を返す。
    縁取りの輪を塗りとした時、輪の中の字が縁の帯に収まって見えるため。
    """
    k, s, e = run[:3]
    if not (lbl == k).any():
        return 1.0  # 帯から足した層(色の候補の画素を持たない)は帯そのものが層なので常に収まっている
    band = (dist > s) & (dist <= e + 1) & (lbl == k)
    if enclosed is not None and band.any() and (band & enclosed).sum() >= HOLE_BORDER_SHARE * band.sum():
        return 0.0
    comp = cand & (lbl == k)
    cc, _ = ndi.label(comp)
    ids = np.unique(cc[band & comp])
    ids = ids[ids > 0]
    if len(ids) == 0:
        return 0.0
    total = np.isin(cc, ids).sum()
    inside = (np.isin(cc, ids) & (dist <= e + 2)).sum()
    return float(inside / max(total, 1))


def _explained_merged(run, wide, dist, lbl, cand, enclosed=None):
    """_explained と同じ。_merge_runs が wide に入れた幅のある区間の色でも収まるかを見て、小さい方を返す。

    短い区間の色だけで見ると、字の穴を塗りとした候補で穴の縁の 2px の暗い赤が帯に収まって見え、帯の外まで続く
    赤い字の線を見ない。代表の色は変えない(背景の区間の色を縁の色にしない。縁の無い字で背景を縁にしないため)。
    """
    share = _explained(run, dist, lbl, cand, enclosed)
    k = wide.get((run[0], run[1]))
    if k is not None:
        share = min(share, _explained([k, run[1], run[2]], dist, lbl, cand, enclosed))
    return share


def _mix_share(c, a, b):
    """色 c を a と b の混ざりとみた時の b の割合(sRGB 上の線分への射影。a より外側なら負)。"""
    ca, cb, cc = (np.asarray(x, np.float32) for x in (a, b, c))
    v = cb - ca
    return float(np.dot(cc - ca, v) / max(float(np.dot(v, v)), 1e-6))


def _mix_distance(c, a, b):
    """色 c と、a と b を混ぜた色(sRGB 上の線分)の最短の色差。"""
    ca, cb, cc = (np.asarray(x, np.float32) for x in (a, b, c))
    v = cb - ca
    t = float(np.clip(_mix_share(c, a, b), 0, 1))
    mix = ca + t * v
    la = to_lab(np.clip(mix, 0, 255).reshape(1, 1, 3).astype(np.uint8))[0, 0]
    lc = to_lab(np.clip(cc, 0, 255).reshape(1, 1, 3).astype(np.uint8))[0, 0]
    return float(np.linalg.norm(la - lc))


def _drop_mixtures(runs, modes, fill_i, max_len=3, max_de=12.0, outside_rgb=None):
    """隣り合う2層の境目にできる中間色の帯を取り除く(細い字形や縮小で境目が数 px に広がるとできる)。

    一番外の層は、外側の背景の色(outside_rgb)が分かっていればそれとの中間色かを見る。
    """
    changed = True
    while changed:
        changed = False
        for j in range(len(runs)):
            if runs[j][2] - runs[j][1] > max_len:
                continue
            if j + 1 < len(runs):
                outer = modes[runs[j + 1][0]].rgb
            elif outside_rgb is not None:
                outer = outside_rgb
            else:
                continue
            inner = modes[runs[j - 1][0]].rgb if j > 0 else modes[fill_i].rgb
            if _mix_distance(modes[runs[j][0]].rgb, inner, outer) < max_de:
                runs = runs[:j] + runs[j + 1:]
                changed = True
                break
    return runs


PURE_FILL_MIN_SHARE = 0.05  # 1位の色を「候補の色と縁の色の混ざり」とみなす、縁の色の割合の下限(これ未満は同じ色の揺れ)
PURE_FILL_COVER = 0.93


PIECE_RING_OWN = 0.3
PIECE_RING_WIDTH = 3


def _bordered_pieces(cc, fill, own):
    out = np.zeros(fill.shape, bool)
    pad = PIECE_RING_WIDTH
    for c, sl in enumerate(ndi.find_objects(cc), start=1):
        win = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in sl)
        piece = cc[win] == c
        ring = ndi.binary_dilation(piece, iterations=pad) & ~fill[win]
        if ring.any() and own[win][ring].mean() >= PIECE_RING_OWN:
            out[win] |= piece
    return out


def _piece_cover(fill, fill_k, own=None):
    cc, _ = ndi.label(fill)
    ids = np.unique(cc[fill & fill_k])
    covered = np.isin(cc, ids[ids > 0])
    if own is not None:
        bordered = _bordered_pieces(cc, fill, own)
        if bordered.any():
            fill, covered = bordered, covered & bordered
    return float(covered.sum()) / max(int(fill.sum()), 1)


def _prefer_pure_fill(scored, modes, max_de=12.0, lbl=None):
    """1位の塗りの色が「内側にある別の候補の色」と「1番内側の縁の色」の混色なら、内側の候補を1位にする。
    1位の色が候補の色より縁から遠い側か、ほぼ同じ所にある(混ぜても作れない)時は入れ替えない。

    細い字形では塗りの画素の多くが縁との混ざりになり、混ざった色の方が面積で勝って塗りに選ばれることがある。
    """
    if len(scored) < 2:
        return scored
    key, i, fill, dist, profile, runs, group = scored[0][:7]
    rings = runs or (scored[0][10] if len(scored[0]) > 10 else [])
    if not rings:
        return scored
    ring_rgb = modes[rings[0][0]].rgb
    own = np.isin(lbl, np.nonzero(_STATE.similar[rings[0][0]])[0]) if lbl is not None and _STATE.similar is not None else None
    for j, cand in enumerate(scored[1:], start=1):
        k, fill_k = cand[1], cand[2]
        if k == i or (group and k in group) or fill_k.sum() < 20 or len(cand[5]) < len(runs):  # 同じ種の別の形・グラデの塗りの中の色の山は比べない
            continue
        inside = float((dist[fill_k] <= 2).mean())  # 候補の画素が1位の塗りの範囲に収まっているか
        if (inside > 0.8 and _piece_cover(fill, fill_k, own) >= PURE_FILL_COVER and _mix_share(modes[i].rgb, modes[k].rgb, ring_rgb) >= PURE_FILL_MIN_SHARE
                and _mix_distance(modes[i].rgb, modes[k].rgb, ring_rgb) < max_de):
            return [cand] + scored[:j] + scored[j + 1:]
    return scored


SPLIT_FILL_COVER = 0.8
SPLIT_FILL_INSIDE = 0.9
SPLIT_FILL_SHARE = (0.2, 0.8)


def _prefer_unsplit_fill(scored, modes, max_de=12.0):
    if len(scored) < 2 or not scored[0][5]:
        return scored
    i, fill, dist, runs = scored[0][1], scored[0][2], scored[0][3], scored[0][5]
    if fill.sum() < 30:
        return scored
    ring_rgb = modes[runs[0][0]].rgb
    for j, cand in enumerate(scored[1:], start=1):
        k, fill_k = cand[1], cand[2]
        if k == i or cand[6] is not None or len(cand[5]) >= len(runs) or fill_k.sum() < 30:
            continue
        share = _mix_share(modes[k].rgb, modes[i].rgb, ring_rgb)
        if not (SPLIT_FILL_SHARE[0] <= share <= SPLIT_FILL_SHARE[1]
                and _mix_distance(modes[k].rgb, modes[i].rgb, ring_rgb) < max_de):
            continue
        if ((fill_k & fill).sum() >= SPLIT_FILL_COVER * fill.sum()
                and (dist[fill_k] <= runs[0][2]).mean() >= SPLIT_FILL_INSIDE):
            return [cand] + scored[:j] + scored[j + 1:]
    return scored


ENCLOSED_HOLE_SHARE = 0.6
HOLE_BORDER_SHARE = 0.8
ENCLOSED_HOLE_AREA = 0.5
ENCLOSED_RING_AREA = 0.7
ENCLOSED_THICKNESS = 0.6


def _thickness(mask):
    return float(np.percentile(ndi.distance_transform_edt(mask)[mask], 90)) if mask.any() else 0.0


def _far_ground(fill, lbl):
    far = ~ndi.binary_dilation(ndi.binary_fill_holes(fill), iterations=RIM_SCAN_DIST) & (lbl >= 0)
    return int(np.bincount(lbl[far]).argmax()) if far.any() else None


def _prefer_enclosed_fill(scored, lbl):
    if len(scored) < 2:
        return scored
    fill = scored[0][2]
    if fill.sum() < 30:
        return scored
    ground = _far_ground(fill, lbl)
    cc, n = ndi.label(fill)
    holes = [(ndi.binary_fill_holes(cc == c) & (cc != c)) for c in range(1, n + 1)]
    thin = _thickness(fill)
    for j, cand in enumerate(scored[1:], start=1):
        inner = cand[2]
        if inner.sum() < 30 or thin > ENCLOSED_THICKNESS * _thickness(inner):
            continue
        if ground is not None and _STATE.similar[cand[1], ground]:
            continue
        ringed, hole_area = 0, 0
        for c, hole in enumerate(holes, start=1):
            area = int(hole.sum())
            if area and (hole & inner).sum() >= ENCLOSED_HOLE_SHARE * area:
                ringed += int((cc == c).sum())
                hole_area += area
        if ringed >= ENCLOSED_RING_AREA * fill.sum() and hole_area >= ENCLOSED_HOLE_AREA * fill.sum():
            return [cand] + scored[:j] + scored[j + 1:]
    return scored


GRADIENT_TIE = 0.98
GRADIENT_TIE_GAIN = 0.02


def _prefer_gradient_of_seed(scored):
    if len(scored) < 2 or scored[0][6] is not None or not scored[0][5]:
        return scored
    top = scored[0]
    for j, cand in enumerate(scored[1:], start=1):
        if (cand[1] == top[1] and cand[6] is not None and cand[5] and cand[0][0] >= GRADIENT_TIE * top[0][0]
                and not (top[2] & ~cand[2]).any() and (cand[2] & ~top[2]).sum() >= GRADIENT_TIE_GAIN * top[2].sum()):
            return [cand] + scored[:j] + scored[j + 1:]
    return scored


def _prefer_holed_fill(scored):
    if len(scored) < 2 or not scored[0][5]:
        return scored
    fill, dist, runs = scored[0][2], scored[0][3], scored[0][5]
    if fill.sum() < 30:
        return scored
    ring = (dist > runs[0][1]) & (dist <= runs[0][2])
    for j, cand in enumerate(scored[1:], start=1):
        outer = cand[2]
        holes = ndi.binary_fill_holes(outer) & ~outer
        if ((holes & fill).sum() < ENCLOSED_HOLE_SHARE * fill.sum()
                or (ring & outer).sum() < ENCLOSED_HOLE_SHARE * ring.sum()):
            continue
        cc, n = ndi.label(outer)
        ringed = sum(int((cc == c).sum()) for c in range(1, n + 1)
                     if (ndi.binary_fill_holes(cc == c) & (cc != c) & fill).any()
                     or (ring & (cc == c)).sum() >= ENCLOSED_RING_AREA * (cc == c).sum())
        if ringed < ENCLOSED_RING_AREA * outer.sum():
            return [cand] + scored[:j] + scored[j + 1:]
    return scored


def _add_mode(modes, rgb):
    """平坦な画素から拾えなかった色(両側を挟まれた細い縁など)を候補に足す。"""
    lab = to_lab(np.clip(np.asarray(rgb), 0, 255).reshape(1, 1, 3).astype(np.uint8))[0, 0]
    modes.append(Mode(lab=lab, rgb=np.asarray(rgb, np.float32), count=0))
    n = len(modes)
    sim = np.zeros((n, n), bool)
    sim[:n - 1, :n - 1] = _STATE.similar
    sim[n - 1, n - 1] = True
    _STATE.similar = sim
    return n - 1


def _fill_gaps(runs, rgb, lab, dist, modes, fill_i, bg_start, bg_rgb, min_gap=1, mix_de=12.0, uniform_de=15.0,
               region=None):
    """層と層のあいだ(または一番外の層と背景のあいだ)の「どの候補の色でもない」帯を調べ、
    前後の色の混ざりでない一様な色なら細い層として足す。両側を別の色に挟まれた 2px 前後の縁は
    平坦な画素を持たないので色の候補に出てこない。
    """
    bounds = [(runs[j][2], runs[j + 1][1], j + 1) for j in range(len(runs) - 1)]
    last_end = runs[-1][2] if runs else 0
    if bg_start is not None:
        bounds.append((last_end, bg_start, len(runs)))
    added = []
    for s, e, pos in bounds:
        if e - s < min_gap:
            continue
        band = (dist > s) & (dist <= e)
        if region is not None:
            band &= region
        if band.sum() < 30:
            continue
        med_lab = np.median(lab[band], axis=0)
        same = np.linalg.norm(lab[band] - med_lab, axis=1) < uniform_de
        if same.mean() < 0.5:
            continue
        med = np.median(rgb[band][same], axis=0).astype(np.float32)
        inner = modes[runs[pos - 1][0]].rgb if pos > 0 else modes[fill_i].rgb
        outer = modes[runs[pos][0]].rgb if pos < len(runs) else bg_rgb
        if outer is None or _mix_distance(med, inner, outer) < mix_de:
            continue
        if pos == len(runs):  # 一番外の帯は、すぐ外側の実際の色(背景)と同じなら背景の一部
            just_out = (dist > e) & (dist <= e + 4)
            if just_out.sum() >= 30 and np.linalg.norm(np.median(lab[just_out], axis=0) - to_lab(
                    med.reshape(1, 1, 3).astype(np.uint8))[0, 0]) < 15:
                continue
        added.append((pos, [_add_mode(modes, med), s, e]))
    for pos, run in sorted(added, key=lambda t: -t[0]):
        runs = runs[:pos] + [run] + runs[pos:]
    return runs


SHARP_STEP_SHARE = 0.35
SHARP_STEP_FLOOR = 3.0


SHARP_BEYOND = 6
SHARP_FLAT_EDGE = 1.4


def _band_grads(dist, grad, bins):
    out = []
    for b in bins:
        band = (dist > b) & (dist <= b + 1)
        if band.any():
            out.append(float(np.median(grad[band])))
    return out


def _with_plain_sharp(sharp, runs, plain_sharp):
    while len(sharp) < len(runs) and runs[len(sharp)][0] in plain_sharp:
        sharp = sharp + [runs[len(sharp)]]
    return sharp


def _sharp_runs(runs, dist, grad, min_grad=6.0, modes=None, outside=None):
    """縁の外周は色が急に変わる。外周がぼけている区間(背景の陰影)とそれより外を捨てる。

    外周の位置は次の区間の始まりまでの移行帯のどこかにあるので、帯を 1px ごとに見て最も鋭い所で判定する。
    """
    out = []
    for j, r in enumerate(runs):
        lo = r[2] - 1
        hi = max(runs[j + 1][1] + 1 if j + 1 < len(runs) else r[2] + 3, lo + 2)
        best = max(_band_grads(dist, grad, range(lo, hi)), default=0.0)
        beyond = _band_grads(dist, grad, range(hi, hi + SHARP_BEYOND))
        flat = j > 0 and beyond and best <= SHARP_FLAT_EDGE * float(np.median(beyond))
        bins = [b for n, e in enumerate(r[3:]) if not (flat and e == r[1] + n + 1) for b in (e - 1, e, e + 1)]
        best = max([best] + _band_grads(dist, grad, bins))
        need = min_grad
        if modes is not None and outside is not None and j + 1 == len(runs):
            need = min(min_grad, max(SHARP_STEP_FLOOR, SHARP_STEP_SHARE * float(np.linalg.norm(modes[r[0]].lab - modes[outside].lab))))
        if best >= need:
            out.append(r)
        else:
            break
    return out


EDGE_BORDER_MAX_BEYOND = 0.1  # 端に触れた区間を縁とみなす時の、その色の画素が帯より外にある割合の上限
EDGE_BORDER_MIN_TAIL = 0.5  # 帯のすぐ外(4px)の画素の数が、帯の外寄り 4px の画素の数のこれ以上(色が変わって区間が終わった)
EDGE_BORDER_BAND_SHARE = 0.8  # 端に触れた区間でも、帯の中のこの割合以上がその色で、
EDGE_BORDER_TAIL_SHARE = 0.5  # 帯のすぐ外(4px)ではこの割合以下なら縁(帯で色が終わる)


def _cut_neighbor_fills(dist, lbl, edge, fill_i, inner_k):
    """画像の端で切れた隣の行の字(塗りの色の塊で端に触れ、周り 1〜3px が一番内の縁の色で囲まれた物)。

    端に触れる塊は塗りの候補から外れるので、隣の行の縁は塗りから遠い所にあるように見える。
    その縁を「帯の外に続く色」と数えないよう、距離をこの塊からも測るのに使う。
    """
    fill = dist == 0
    fill_like = np.isin(lbl, np.nonzero(_STATE.similar[fill_i])[0])
    cc, _ = ndi.label(fill_like & ~fill)
    ids = np.unique(cc[edge & (cc > 0)])
    inner = np.isin(lbl, np.nonzero(_STATE.similar[inner_k])[0])
    out = np.zeros_like(fill)
    for c in ids[ids > 0]:
        comp = cc == c
        rim = ndi.binary_dilation(comp, iterations=3) & ~comp & ~fill_like
        if rim.any() and (rim & inner).sum() >= 0.7 * rim.sum():
            out |= comp
    return out


CUT_OWN_ROWS = 0.5  # 端で切れた塊の高さのこの割合以上が、塗りの行の範囲に重なれば同じ行の字(隣の行の字ではない)
CUT_OWN_WIDTH = 1.5  # 端で切れた塊の幅の上限(塗りの行の高さに対して。字 1 つ分)
CUT_OWN_STROKE = 1.5


def _row_bands(mask):
    """行ごとの量が最大の 5% 以上の行の連続（始まり, 終わり）の並び。"""
    count = mask.sum(axis=1)
    if not count.any():
        return []
    on = np.concatenate([[False], count >= max(1, 0.05 * count.max()), [False]])
    starts, ends = np.nonzero(on[1:] & ~on[:-1])[0], np.nonzero(~on[1:] & on[:-1])[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


RESCUE_EDGE = 10.0
RESCUE_STROKE_LOW = 0.5
RESCUE_TALL = 0.4


def _rescue_dropped(pre, fill, grad):
    dropped = pre & ~fill
    cc, n = ndi.label(dropped)
    out = np.zeros_like(fill)
    if not n or not fill.any():
        return out
    bands = _row_bands(fill)
    line_h = max(b - a for a, b in bands) if bands else fill.shape[0]
    stroke = _thickness(fill)
    depth = ndi.distance_transform_edt(cc > 0)
    touch = ndi.grey_dilation(cc, size=(3, 3))
    ring = (touch > 0) & (cc == 0) & ~fill
    for c in range(1, n + 1):
        comp = cc == c
        r = ring & (touch == c)
        edge = float(np.median(grad[r])) if r.any() else 0.0
        thick = float(np.percentile(depth[comp], 90))
        ys = np.nonzero(comp.any(axis=1))[0]
        xs = np.nonzero(comp.any(axis=0))[0]
        wide = len(xs) > CUT_OWN_WIDTH * max(line_h, len(ys))
        in_row = max((min(b, int(ys.max()) + 1) - max(a, int(ys.min())) for a, b in bands), default=0) >= CUT_OWN_ROWS * len(ys)
        tall = len(ys) >= RESCUE_TALL * line_h
        if edge >= RESCUE_EDGE and RESCUE_STROKE_LOW * stroke <= thick <= CUT_OWN_STROKE * stroke and not wide and in_row and tall:
            out |= comp
    return out


CUT_PIECE_STROKE_LOW = 0.3
CUT_PIECE_NEAR = 0.25
CUT_PIECE_MIN_PX = 15


def _rescue_cut_pieces(fill, lbl, members, edge, grad):
    out = np.zeros_like(fill)
    if not fill.any():
        return out
    cc, _ = ndi.label(np.isin(lbl, members) & ~fill)
    ids = np.unique(cc[edge & (cc > 0)])
    ids = ids[ids > 0]
    if not len(ids):
        return out
    bands = _row_bands(fill)
    line_h = max(b - a for a, b in bands) if bands else fill.shape[0]
    stroke = _thickness(fill)
    depth = ndi.distance_transform_edt(cc > 0)
    gap = ndi.distance_transform_edt(~fill)
    for c in ids:
        comp = cc == c
        if comp.sum() < CUT_PIECE_MIN_PX:
            continue
        ring = ndi.binary_dilation(comp) & ~comp & ~edge & ~fill
        sharp = float(np.median(grad[ring])) if ring.any() else 0.0
        thick = float(np.percentile(depth[comp], 90))
        ys = np.nonzero(comp.any(axis=1))[0]
        xs = np.nonzero(comp.any(axis=0))[0]
        wide = len(xs) > CUT_OWN_WIDTH * max(line_h, len(ys))
        near = float(gap[comp].min()) <= CUT_PIECE_NEAR * line_h
        strips = edge_strips(int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1, fill.shape, 1)
        if strips and all(strips.values()):
            continue
        if sharp >= RESCUE_EDGE and CUT_PIECE_STROKE_LOW * stroke <= thick <= CUT_OWN_STROKE * stroke and not wide and near:
            out |= comp
    return out


EDGE_STRIP_DEPTH = 0.1
EDGE_STRIP_RATIO = 5.0


def edge_strips(y0: int, y1: int, x0: int, x1: int, shape: tuple[int, ...], band: int) -> dict[str, bool]:
    h, w = shape[:2]
    sides = {"top": (y0 < band, y1, x1 - x0), "bottom": (y1 > h - band, h - y0, x1 - x0),
             "left": (x0 < band, x1, y1 - y0), "right": (x1 > w - band, w - x0, y1 - y0)}
    return {name: depth < EDGE_STRIP_DEPTH * h and along >= EDGE_STRIP_RATIO * depth
            for name, (touch, depth, along) in sides.items() if touch}


def _cut_own_fills(fill, dist, lbl, edge, members, inner_k):
    """切り抜きの端で切れた、同じ行の字の塗り(塗りの色の塊で端に触れ、端以外の周りが一番内の縁の色で囲まれ、
    字 1 つより広くなく、縦の範囲が今の塗りの行に重なる物)。端に触れる塊は背景の候補として塗りから外れ、字の下が切れた
    切り抜きでは塗りの形が字の上だけになって、字の大きさを小さく測る。
    行の範囲は、塗りと候補の塊を合わせた行の連続のうち、今の塗りを一番多く含む物(2 行の切り抜きで隣の行の字の切れ端を入れない)。"""
    if not fill.any():
        return np.zeros_like(fill)
    fill_like = np.isin(lbl, members)
    cc, _ = ndi.label(fill_like & ~fill)
    ids = np.unique(cc[edge & (cc > 0)])
    inner = np.isin(lbl, np.nonzero(_STATE.similar[inner_k])[0])
    near_edge = np.zeros_like(fill)
    near_edge[:3, :] = near_edge[-3:, :] = near_edge[:, :3] = near_edge[:, -3:] = True
    # 周りは、塗りとの境(塗りにつながる所。中間色が多い)と色の付かない画素を除いて見る
    skip = fill_like | near_edge | ndi.binary_dilation(fill, iterations=3) | (lbl < 0)
    bands = _row_bands(fill)
    line_h = max(b - a for a, b in bands) if bands else fill.shape[0]
    stroke = _thickness(fill)
    depth = ndi.distance_transform_edt(cc > 0) if (ids > 0).any() else None
    picked = []
    for c in ids[ids > 0]:
        comp = cc == c
        if np.ptp(np.nonzero(comp.any(axis=0))[0]) + 1 > CUT_OWN_WIDTH * max(line_h, np.ptp(np.nonzero(comp.any(axis=1))[0]) + 1):
            continue  # 字 1 つより広い塊は、背景の同じ色の板など(白い表など)
        if float(np.percentile(depth[comp], 90)) > CUT_OWN_STROKE * stroke:
            continue
        rim = ndi.binary_dilation(comp, iterations=3) & ~comp & ~skip
        if rim.sum() >= 10 and (rim & inner).sum() >= 0.7 * rim.sum():
            picked.append(comp)
    if not picked:
        return np.zeros_like(fill)
    union = fill | np.logical_or.reduce(picked)
    r0, r1 = max(_row_bands(union), key=lambda b: int(fill[b[0]:b[1]].sum()))
    out = np.zeros_like(fill)
    for comp in picked:
        ys = np.nonzero(comp.any(axis=1))[0]
        if min(r1, int(ys.max()) + 1) - max(r0, int(ys.min())) >= CUT_OWN_ROWS * len(ys):
            out |= comp
    return out


def _stops_at_band(runs, dist, lbl, edge, max_dist, fill_i):
    """画像の端に触れた最後の区間が、帯の外側で色が切り替わる縁か(背景なら帯の外まで同じ色が続く)。

    字幕を余白なしで切ると、縁が画像の端に少し触れる。2 行の字幕では隣の行の縁とつながって、
    下の行の縁まで画像の端に届く。端に触れたかだけで背景とすると、こうした本物の縁を捨てる
    (橙の外の縁を捨てて影と測る、白い縁を捨てて光彩と測る、など)。
    端に触れた画素の割合は背景でも数 % と小さく(実際の画像で 0.01〜3%)、見分けに使えない。
    見分けは帯より外に同じ色が残るかで行う(実際の画像で、縁は 3〜5%、背景は 13% 以上):
    - 帯のすぐ外に画素がある(画像が尽きて区間が終わったのでない)
    - その色の画素のうち帯の始まりより外にある物の 9 割以上が、帯の中(外へ 2px まで)に収まる。
      距離は塗りと、端で切れた隣の行の字(_cut_neighbor_fills)から測る
    - 測る範囲の半分より外まで続かない(背景プレートのような広い面は縁にしない)
    """
    k, s, e = runs[-1][:3]
    if e >= max_dist // 2:
        return False
    tail = (dist > e) & (dist <= e + 4)
    outer4 = (dist > e - 4) & (dist <= e)
    if tail.sum() < EDGE_BORDER_MIN_TAIL * max(int(outer4.sum()), 1):
        return False
    same = np.isin(lbl, np.nonzero(_STATE.similar[k])[0])
    band = (dist > max(s, 1)) & (dist <= e) & (lbl >= 0)
    out4 = tail & (lbl >= 0)
    if (float((band & same).sum()) >= EDGE_BORDER_BAND_SHARE * max(int(band.sum()), 1)
            and float((out4 & same).sum()) <= EDGE_BORDER_TAIL_SHARE * max(int(out4.sum()), 1)):
        # 帯の中はほぼその色、帯のすぐ外では半分未満: 字の周りを一回りして帯で終わる縁。背景の同じ色の所に一部で
        # 接していても縁(例: ピンクの字の白い縁が、上の白い背景に接する。帯の中 0.9、すぐ外 0.42)
        return "band"
    if fill_i is not None:
        cut = _cut_neighbor_fills(dist, lbl, edge, fill_i, runs[0][0])
        if cut.any():
            dist = ndi.distance_transform_edt(~((dist == 0) | cut))
    same = np.isin(lbl, np.nonzero(_STATE.similar[k])[0])
    total = int((same & (dist > s)).sum())
    beyond = int((same & (dist > e + 2)).sum())
    return total > 0 and beyond <= EDGE_BORDER_MAX_BEYOND * total


def _drop_background_run(runs, dist, lbl, edge, max_dist, fill_i=None):
    """最後の区間が測定範囲の端まで続く/画像端に接するなら背景。

    ただし画像端に接しても、帯の外側で色が切り替わる区間(_stops_at_band)は縁として残す。
    戻り値は (残した区間, 端に接したのに縁として残した区間 か None)。
    """
    if runs:
        k, s, e = runs[-1][:3]
        last = (dist > s) & (dist <= e) & (lbl == k)
        if e >= max_dist - 1:
            kept = _drop_wide_background(runs, max_dist)
            if len(kept) < len(runs) - 1 and _ends_at_band(kept[-1], dist, lbl):
                return kept, list(kept[-1][:3]) + ["band"]
            return kept, None
        if (last & edge).any():
            kept = _stops_at_band(runs, dist, lbl, edge, max_dist, fill_i)
            if kept:  # 帯の中と外の割合で残した区間は、印("band")を付けて返す
                return runs, list(runs[-1][:3]) + (["band"] if kept == "band" else [])
            return runs[:-1], None
    return runs, None


WIDE_BAND_SHARE = 0.6
WIDE_TAIL_SHARE = 0.2


def _ends_at_band(run, dist, lbl):
    k, s, e = run[:3]
    band = (dist > max(s, 1)) & (dist <= e) & (lbl >= 0)
    tail = (dist > e) & (dist <= e + 4) & (lbl >= 0)
    return (float((band & (lbl == k)).sum()) >= WIDE_BAND_SHARE * max(int(band.sum()), 1)
            and float((tail & (lbl == k)).sum()) <= WIDE_TAIL_SHARE * max(int(tail.sum()), 1))


def _dropped_wide_end(before, kept):
    return float(before[-2][2]) if len(before) > len(kept) + 1 else None


def _drop_wide_background(runs, max_dist):
    whole = runs[:-1]
    kept = _drop_similar_wide(runs, max_dist)
    if not any(r[2] - r[1] >= 2 for r in kept):
        return whole
    return _drop_thin_outer_ring(kept, runs[len(kept):]) if len(kept) < len(whole) else kept


def _drop_thin_outer_ring(kept, dropped):
    last = kept[-1]
    if len(kept) < 2 or last[2] - last[1] > THIN_OUTER_RING or _STATE.similar is None:
        return kept
    return kept[:-1] if any(_STATE.similar[last[0]][d[0]] for d in dropped) else kept


def _drop_similar_wide(runs, max_dist):
    dropped = {runs[-1][0]}
    runs = runs[:-1]
    while len(runs) > 1 and _STATE.similar is not None:
        k = runs[-1][0]
        if not (runs[-1][2] >= max_dist // 2 and any(_STATE.similar[k][d] for d in dropped)) and k not in dropped:
            break
        dropped.add(k)
        runs = runs[:-1]
    return runs


THIN_OUTER_RING = 2
RIM_SCAN_DIST = 30
RIM_MIN_PERSIST = 0.3
RIM_GAP = 4
RIM_MIN_SHARP = 4.5
RIM_MIN_SHARE = 0.6
RIM_MIN_WIDTH = 0.5
EDGE_MAX_SPREAD = 3.0


def _fades_out(lab, inside, color_lab, end, max_dist, ends=None):
    bare = ends if ends is not None else [(s, float(end)) for s in range(rim.SECTORS)]
    spread = rim.end_spread(lab, inside, color_lab, bare, max_dist)
    return spread is not None and spread > EDGE_MAX_SPREAD


SOFT_BAND_MAX_L = 30.0


def _soft_reach(runs, cut, modes):
    if len(cut) >= len(runs) or modes[runs[len(cut)][0]].lab[0] >= SOFT_BAND_MAX_L:
        return None
    return float(runs[-1][2])


def _cut_faded_runs(runs, lab, fill, modes, max_dist, wide=None):
    for j, r in enumerate(runs):
        k = (wide or {}).get((r[0], r[1]), r[0])
        if _fades_out(lab, fill, modes[k].lab, r[2], max_dist):
            return runs[:j]
    return runs


def _rim_run(run, lab, fill, modes, grad, max_dist, outer=False):
    k, s, e = run[:3]
    got = rim.ring_split(rim.sector_ends(lab, fill, modes[k].lab, s, min(max_dist, RIM_SCAN_DIST)), s)
    if got is None or got["share"] < RIM_MIN_SHARE or got["persist"] < RIM_MIN_PERSIST or (outer and got["width"] < RIM_MIN_WIDTH):
        return None, None
    sharp = rim.end_sharpness(grad, fill, got["bare"])
    if _DEBUG:
        print("  rim test", run[:3], {key: (round(v, 2) if isinstance(v, float) else v) for key, v in got.items() if key != "bare"}, "sharp", round(sharp, 2))
    if sharp < RIM_MIN_SHARP:
        return None, None
    if _fades_out(lab, fill, modes[k].lab, None, max_dist, ends=got["bare"]):
        return None, None
    return [k, s, min(s + max(1, int(round(got["width"]))), e)], got["excess"]


def _lost_rim(before, runs, lab, fill, modes, grad, max_dist):
    if len(runs) >= len(before) or any(r[:2] != b[:2] for r, b in zip(runs, before)):
        return None, None
    reach = (runs[-1][2] if runs else 0) + RIM_GAP
    for lost in before[len(runs):]:
        if lost[1] > reach:
            break
        rim_run, excess = _rim_run(lost, lab, fill, modes, grad, max_dist, outer=bool(runs))
        if rim_run is not None and (not runs or rim_run[2] > runs[-1][2]):
            return rim_run, excess
        if lost[2] - lost[1] >= 2:
            break
    return None, None


def _one_sided_tail(before, runs, lab, fill, modes, max_dist):
    if not runs:
        return runs, None
    k, start, end = runs[-1][:3]
    pieces = [b for b in before if b[1] >= start and b[2] <= end]
    if len(pieces) < 2:
        return runs, None
    tail = pieces[-1]
    got = rim.ring_split(rim.sector_ends(lab, fill, modes[tail[0]].lab, tail[1], min(max_dist, RIM_SCAN_DIST)), tail[1])
    if got is None or got["excess"] is None or got["width"] >= RIM_MIN_WIDTH:
        return runs, None
    return runs[:-1] + [[k, start, tail[1], *runs[-1][3:]]], got["excess"]


def _near_mode(modes, lab, assign_de):
    de = np.linalg.norm(np.stack([m.lab for m in modes]) - np.asarray(lab, np.float32), axis=1)
    k = int(de.argmin())
    return k if de[k] < assign_de else _add_mode(modes, lab_to_rgb(lab))


def _copy_mode(layer, outer, k, modes, assign_de):
    between = layer["between"]
    if between is None or np.linalg.norm(between["lab"] - layer["lab"]) < rim.STEP_DE:
        return k
    if _mix_distance(lab_to_rgb(between["lab"]), lab_to_rgb(layer["lab"]), lab_to_rgb(outer["lab"])) < RING_MIX_DE:
        return k
    return _near_mode(modes, between["lab"], assign_de)


def _shifted_entries(found, modes, assign_de):
    entries, excess = [], None
    for j, layer in enumerate(found):
        k = _near_mode(modes, layer["lab"], assign_de)
        entries.append((k, float(layer["radius"]), layer["offset"] if layer["kind"] == "moved" else None))
        if layer["kind"] != "copy":
            continue
        if j + 1 == len(found):
            excess = layer["offset"]
        else:
            entries.append((_copy_mode(layer, found[j + 1], k, modes, assign_de), float(layer["radius"]), layer["offset"]))
    return entries, excess


def _moved_dist(fill, offset):
    if offset is None:
        return ndi.distance_transform_edt(~fill)
    moved = cv2.warpAffine(fill.astype(np.float32), np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]), fill.shape[::-1]) >= 0.5
    return ndi.distance_transform_edt(~moved) if moved.any() else np.full(fill.shape, np.inf)


def _sharp_layers(found, fill, grad, dists, lab, max_dist):
    kept, start = [], 0
    for layer in found:
        if layer["offset"] not in dists:
            dists[layer["offset"]] = _moved_dist(fill, layer["offset"])
        own = np.minimum(dists[None], dists[layer["offset"]]) if layer["kind"] == "copy" else dists[layer["offset"]]
        end = int(round(layer["radius"]))
        if not _sharp_runs([[0, start, end]], own, grad) or _fades_out(lab, own <= 0, layer["lab"], layer["radius"], max_dist):
            break
        kept.append(layer)
        start = end
    return kept


def _shifted_labels(entries, fill, dists):
    labels = np.full(fill.shape, -1, np.int32)
    outside = ~fill
    for j in range(len(entries) - 1, -1, -1):
        _, radius, offset = entries[j]
        if offset not in dists:
            dists[offset] = _moved_dist(fill, offset)
        labels[dists[offset] <= radius] = len(entries) - 1 - j
        outside &= dists[offset] > radius + 1.5
    labels[fill] = len(entries)
    return labels, outside


def _shifted_px(entries, labels, lab, lbl, modes, assign_de):
    total = 0
    for j, (k, _, _) in enumerate(entries):
        region = labels == len(entries) - 1 - j
        if modes[k].count == 0:
            total += int((np.linalg.norm(lab[region] - modes[k].lab, axis=1) < assign_de).sum())
        else:
            total += int((region & np.isin(lbl, np.nonzero(_STATE.similar[k])[0])).sum())
    return total


def _shifted_runs(entries):
    runs, start = [], 0.0
    for k, radius, _ in entries:
        if radius > start:
            runs.append([k, int(round(start)), int(round(radius))])
            start = radius
    return runs


def _shifted_read(lab, fill, lbl, modes, grad, max_dist, assign_de):
    read = strata.read(lab, fill, modes, _STATE.similar, grad, max_dist, RIM_MIN_SHARE, RIM_MIN_SHARP, assign_de=assign_de)
    dists = {None: _moved_dist(fill, None)}
    found = _sharp_layers(read, fill, grad, dists, lab, max_dist)
    if _DEBUG:
        print("  strata", len(found), "of", [(lab_to_rgb(layer["lab"]).astype(int).tolist(), layer["kind"], round(layer["radius"], 1),
                                              layer["offset"] and tuple(round(v, 1) for v in layer["offset"]), round(layer["share"], 2)) for layer in read])
    if not any(layer["kind"] != "ring" for layer in found[:-1]):
        return False
    entries, excess = _shifted_entries(found, modes, assign_de)
    labels, outside = _shifted_labels(entries, fill, dists)
    return dict(entries=entries, excess=excess, labels=labels, outside=outside, runs=_shifted_runs(entries),
                px=_shifted_px(entries, labels, lab, lbl, modes, assign_de))


GRADIENT_TOUCH = 3.0    # グラデの隣どうしの色の山とみなす、平らな画素どうしが直に接する数 ÷ 小さい方の平らな画素の数の平方根
GRADIENT_STEP_DE = 30.0  # グラデの隣どうしの色の山の色差の上限(山は 12 以上離れて立つので、隣は 12〜25 ほど)
GRADIENT_RING = 0.6     # 今の塗りの周り 3px の帯のこの割合以上を占める色は、塗りを囲む縁なので塗りに足さない
GRADIENT_ATTACHED_SHARE = 0.2  # グラデで足した画素のうち、似た色だけの塗りの塊につながる割合の下限(これ未満は離れた塊を足しただけ)


def _smooth_links(modes, lbl, flat, cand):
    """グラデの隣どうしの色の山の組(n×n の bool)。テロップの候補の中で、平らな画素どうしが直に(1px で)接し、
    接する所が広い組。色の山はなめらかな色の変わり目でだけ平らなまま接する(縁と塗りの境は急に色が変わるので、
    境の画素は平らにならず、平らな画素どうしは接しない)。"""
    n = len(modes)
    links = np.zeros((n, n), bool)
    masks = [flat & cand & (lbl == k) for k in range(n)]
    counts = [int(m.sum()) for m in masks]
    grown = [ndi.binary_dilation(m) if c >= 30 else None for m, c in zip(masks, counts)]
    for a in range(n):
        if grown[a] is None:
            continue
        for b in range(a + 1, n):
            if grown[b] is None or np.linalg.norm(modes[a].lab - modes[b].lab) > GRADIENT_STEP_DE:
                continue
            near = int((grown[a] & masks[b]).sum())
            if near >= GRADIENT_TOUCH * np.sqrt(min(counts[a], counts[b])):
                links[a, b] = links[b, a] = True
    return links


GLOSS_TOUCH_FILL = 0.15
GLOSS_TOUCH_BORDER = 0.3
GLOSS_ENCLOSED = 0.85
GLOSS_MIN_SHARE = 0.1
GLOSS_BAND = 4
GLOSS_BEYOND = 16
GLOSS_BEYOND_FILL = 0.3


def _gloss_pieces(j, fill, lbl, cand, border):
    cc, _ = ndi.label(cand & (lbl == j))
    for c, sl in enumerate(ndi.find_objects(cc), start=1):
        win = tuple(slice(max(0, s.start - GLOSS_BAND), s.stop + GLOSS_BAND) for s in sl)
        piece = cc[win] == c
        band = ndi.binary_dilation(piece, iterations=GLOSS_BAND) & ~piece & (lbl[win] >= 0)
        total = max(int(band.sum()), 1)
        yield win, piece, float((band & fill[win]).sum()) / total, float((band & border[win]).sum()) / total


def _apart_from_fill(piece, fill, lbl, win):
    pad = GLOSS_BEYOND
    big = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in win)
    local = np.zeros(fill[big].shape, bool)
    local[win[0].start - big[0].start:win[0].start - big[0].start + piece.shape[0],
          win[1].start - big[1].start:win[1].start - big[1].start + piece.shape[1]] = piece
    beyond = ndi.binary_dilation(local, iterations=pad) & ~ndi.binary_dilation(local, iterations=GLOSS_BAND) & (lbl[big] >= 0)
    return float((beyond & fill[big]).sum()) <= GLOSS_BEYOND_FILL * max(int(beyond.sum()), 1)


def _gloss_group(i, fill, lbl, cand):
    similar = _STATE.similar
    ring = ndi.binary_dilation(fill, iterations=3) & ~fill & (lbl >= 0) & ~np.isin(lbl, np.nonzero(similar[i])[0])
    if not ring.any():
        return None
    k = int(np.bincount(lbl[ring]).argmax())
    border = np.isin(lbl, np.nonzero(similar[k])[0])
    members = set(np.nonzero(similar[i])[0].tolist())
    region = fill.copy()
    found = []
    for j in range(similar.shape[0]):
        if similar[i][j] or similar[k][j]:
            continue
        pieces = list(_gloss_pieces(j, fill, lbl, cand, border))
        if not any(f >= GLOSS_TOUCH_FILL and b >= GLOSS_TOUCH_BORDER and f + b >= GLOSS_ENCLOSED for _, _, f, b in pieces):
            continue
        members |= set(np.nonzero(similar[j])[0].tolist())
        found.append(pieces)
    for pieces in found:
        for win, piece, on_fill, on_border in pieces:
            if on_fill >= GLOSS_TOUCH_FILL and on_border >= GLOSS_TOUCH_BORDER and on_fill + on_border >= GLOSS_ENCLOSED:
                near = ndi.binary_dilation(piece, iterations=GLOSS_BAND) & ndi.binary_dilation(fill[win], iterations=GLOSS_BAND)
                region[win] |= piece | (near & (lbl[win] < 0))
            elif on_fill + on_border >= GLOSS_ENCLOSED and _apart_from_fill(piece, fill, lbl, win):
                region[win] |= piece
    if region.sum() - fill.sum() < GLOSS_MIN_SHARE * fill.sum():
        return None
    return sorted(members), region


def _gradient_group(i, fill, links, lbl, cand, flat):
    """種の色 i の塗り fill から、なめらかにつながる色の山(_smooth_links)の塊を、塗りに平らなまま接する物だけたどって
    足した、グラデの塗りの (色の添字の並び, 塗りの形)。足すのは今の塗りに接する塊だけ(離れた背景の同じ色の所は足さない。
    白い字と同じ色の背景の白い板から灰色へのなめらかな移りをたどり、背景を塗りにしないため)。
    今の塗りの周りを縁として囲む色は足さない(グラデの暗い端が黒い縁へなめらかに続く時に、縁まで塗りにしない)。
    つながる山が無ければ、似た色(_STATE.similar)の添字と fill のまま。"""
    members = set(np.nonzero(_STATE.similar[i])[0].tolist())
    if not links[list(members)].any():
        return sorted(members), fill
    region = fill.copy()
    refused: set[int] = set()
    while True:
        nxt = {int(j) for k in members for j in np.nonzero(links[k])[0]} - members - refused
        if not nxt:
            break
        band = ndi.binary_dilation(region, iterations=3) & ~region & (lbl >= 0)
        total = max(int(band.sum()), 1)
        touch = ndi.binary_dilation(region & flat)
        added = False
        for j in sorted(nxt):
            same = np.isin(lbl, np.nonzero(_STATE.similar[j])[0])
            if float((band & same).sum() / total) >= GRADIENT_RING:
                refused.add(j)
                continue
            cc, n = ndi.label(cand & same)
            if n == 0:
                refused.add(j)
                continue
            contact = np.bincount(cc[touch & flat & same], minlength=n + 1)
            size = np.bincount(cc.ravel(), minlength=n + 1)
            keep = [c for c in range(1, n + 1) if contact[c] >= max(5, GRADIENT_TOUCH * np.sqrt(size[c]) / 4)]
            if not keep:
                refused.add(j)
                continue
            region |= np.isin(cc, keep)
            members |= set(np.nonzero(_STATE.similar[j])[0].tolist())
            added = True
        if not added:
            break
    return sorted(members), region


APART_ROW_DE = 10.0
APART_INNER = 2


def _apart_px(fill, base, lab=None):
    cc, _ = ndi.label(fill)
    ids = np.unique(cc[base & fill])
    apart = fill & ~base & ~np.isin(cc, ids[ids > 0])
    if lab is None or not apart.any():
        return int(apart.sum())
    beside = ndi.binary_erosion(fill, iterations=APART_INNER) & ~base & ~apart
    pieces, _ = ndi.label(apart)
    left = 0
    for k, sl in enumerate(ndi.find_objects(pieces), start=1):
        piece = pieces == k
        rows = beside[sl[0]]
        if rows.any() and np.linalg.norm(lab[piece].mean(0) - lab[sl[0]][rows].mean(0)) < APART_ROW_DE:
            continue
        left += int(piece.sum())
    return left


def _adds_only_apart(fill, base):
    """グラデの塗り fill が、似た色だけの塗り base に足した画素の多くが base の塊につながらない(離れた塊を足しただけ)か。
    本物のグラデは字の中の別の色を足すので、足した画素は似た色の塗りと同じ塊になる。黒い字の白い縁が行の間で
    つながって囲んだ影のすき間は、背景の焦げ茶からオレンジへの色の移りでグラデの仲間になっても字とは離れている。"""
    added = fill & ~base
    if not added.any():
        return False
    cc, _ = ndi.label(fill)
    ids = np.unique(cc[base & fill])
    attached = added & np.isin(cc, ids[ids > 0])
    return float(attached.sum() / added.sum()) < GRADIENT_ATTACHED_SHARE


ROW_PIECE_DE = 6.0


def _row_matched_pieces(fill, lbl, cand, members, lab):
    cc, _ = ndi.label(cand & np.isin(lbl, members) & ~fill)
    out = np.zeros_like(fill)
    reach = int(fill.any(axis=1).sum())
    for c, box in enumerate(ndi.find_objects(cc), 1):
        piece = cc[box] == c
        near = fill[:, max(0, box[1].start - reach):box[1].stop + reach]
        here = lab[:, max(0, box[1].start - reach):box[1].stop + reach]
        de = [np.linalg.norm(lab[box][y][piece[y]].mean(axis=0) - here[box[0].start + y][near[box[0].start + y]].mean(axis=0))
              for y in np.nonzero(piece.any(axis=1) & near[box[0]].any(axis=1))[0]] or [np.inf]
        if np.median(de) <= ROW_PIECE_DE:
            out[box] |= piece
    return out


def _close_gradient_gaps(fill, lbl, members):
    """グラデの塗りの中で、どの色の山にも近くない(色の付かない)画素の穴を塗りに入れる。
    色の山の間が 24 以上離れたグラデでは、間の色の画素が色の山から外れ、塗りに帯状の穴が開く。"""
    holes = ndi.binary_fill_holes(fill) & ~fill
    cc, n = ndi.label(holes)
    if n == 0:
        return fill
    ok = (lbl == -1) | np.isin(lbl, members)
    share = ndi.mean(ok.astype(np.float32), cc, index=np.arange(1, n + 1))
    keep = np.nonzero(np.asarray(share) >= 0.8)[0] + 1
    return fill | np.isin(cc, keep)


WORD_RING = 6  # 語の塊の周りを見る幅(px)。ぼけ・圧縮で語の色と縁の色の間に混ざった色が 3px ほど挟まっても縁まで届く幅
WORD_RING_SHARE = 0.6  # その周り(語の色に近い色を除く)のうち、一番内の縁の色が占める割合の下限
WORD_BARRIER = 1  # 一番内の縁の色を太らせて、語と塗りの間の仕切りにする幅(px)。仕切りを越えずに塗りへつながる塊はグラデの塗りの一部
WORD_MIN_SHARE = 0.02  # 語の色と決める塊の大きさの下限(塗りの画素数に対する割合)
WORD_MIN_PX = 15  # 語の色と決まった色で、足す小片(濁点など)の大きさの下限
WORD_STROKE = (0.5, 2.0)  # 語の塊の線の太さ(深さの上位 1 割)の、塗りの線の太さに対する範囲
WORD_IN_HOLES = 0.5  # 塗りと縁で囲まれた穴(字の中の隙間)に入る割合がこれ以上の塊は語にしない
WORD_BAND_SHARE = 0.3
WORD_RING_GAP = 0.15


def _stroke(mask):
    depth = ndi.distance_transform_edt(mask)
    return float(np.percentile(depth[mask], 90)) if mask.any() else 0.0


def _word_fills(i, fill, runs, lbl, cand, dist):
    joined = np.zeros(fill.shape, bool)
    if not runs:
        return [], joined
    inner = _STATE.similar[runs[0][0]]
    taken = _STATE.similar[i].copy()
    for r in runs:
        taken |= _STATE.similar[r[0]]
    outline = fill | (dist <= runs[-1][2])
    holes = ndi.binary_fill_holes(outline) & ~outline
    stroke = _stroke(fill)
    need = max(30, int(WORD_MIN_SHARE * fill.sum()))
    barrier = ndi.binary_dilation((lbl >= 0) & inner[np.maximum(lbl, 0)], iterations=WORD_BARRIER)
    parts, _ = ndi.label(~barrier)
    fill_parts = np.setdiff1d(np.unique(parts[fill & ~barrier]), [0])
    around = ndi.binary_dilation(fill, iterations=WORD_RING) & ~fill & (lbl >= 0) & ~_STATE.similar[i][np.maximum(lbl, 0)]
    enclosed = (inner[lbl[around]].mean() if around.any() else 1.0) - WORD_RING_GAP
    found = {}
    for j in np.nonzero(~taken)[0]:
        cc, n = ndi.label(cand & (lbl == j))
        if not n:
            continue
        sizes = np.bincount(cc.ravel())
        pieces = []
        for c in np.nonzero(sizes[1:] >= WORD_MIN_PX)[0] + 1:
            piece = cc == c
            if (piece & holes).sum() >= WORD_IN_HOLES * sizes[c]:
                continue
            ring = ndi.binary_dilation(piece, iterations=WORD_RING) & ~piece & (lbl >= 0)
            ring &= ~_STATE.similar[j][np.maximum(lbl, 0)]
            share = inner[lbl[ring]].mean() if ring.any() else 0.0
            if share < WORD_RING_SHARE:
                continue
            if np.isin(parts[piece & ~barrier], fill_parts).any():
                continue
            big = share >= enclosed and sizes[c] >= need and WORD_STROKE[0] * stroke <= _stroke(piece) <= WORD_STROKE[1] * stroke
            band = fill & np.isin(np.arange(fill.shape[0]), np.nonzero(piece.any(axis=1))[0])[:, None] & (lbl >= 0)
            if big and band.sum() >= WORD_MIN_PX and _STATE.similar[j][lbl[band]].mean() >= WORD_BAND_SHARE:
                joined |= piece
                continue
            pieces.append((big, piece))
        if any(big for big, _ in pieces):
            found[j] = np.logical_or.reduce([piece for _, piece in pieces])
    if found:
        text = np.logical_or.reduce([fill] + list(found.values()))
        outside = (ndi.distance_transform_edt(~text) > runs[-1][2] + WORD_RING) & (lbl >= 0)
        found = {j: m for j, m in found.items() if (outside & _STATE.similar[j][np.maximum(lbl, 0)]).sum() <= m.sum()}
    return _merge_similar(found), joined


def _merge_similar(found):
    words = []
    for j in sorted(found, key=lambda k: -int(found[k].sum())):
        same = next((w for w in words if _STATE.similar[w[0]][j]), None)
        if same is None:
            words.append([j, found[j]])
        else:
            same[1] = same[1] | found[j]
    return [tuple(w) for w in words]


PLATE_GROUND_DE = 25.0
PLATE_FILL_MEMBER = 0.05
PLATE_WORD_GROUND = 0.8
PLATE_WORD_LINE = 0.9


def _line_spans(fill):
    cc, n = ndi.label(fill)
    if not n:
        return []
    sizes = ndi.sum(fill, cc, range(1, n + 1))
    body = OFF_LINE_BODY * np.median(sizes)
    spans = sorted((sl[0].start, sl[0].stop) for size, sl in zip(sizes, ndi.find_objects(cc)) if size >= body)
    lines = []
    for a, b in spans:
        if lines and a < lines[-1][1]:
            lines[-1][1] = max(lines[-1][1], b)
        else:
            lines.append([a, b])
    return lines


def _on_line(piece, lines):
    ys = np.nonzero(piece.any(axis=1))[0]
    return any(((ys >= a) & (ys < b)).mean() >= PLATE_WORD_LINE for a, b in lines)


def _plate_words(i, fill, lbl, cand, ground_modes):
    safe = np.maximum(lbl, 0)
    ground_modes = np.pad(ground_modes, (0, len(_STATE.similar) - len(ground_modes)))
    present = np.bincount(lbl[fill & (lbl >= 0)], minlength=len(ground_modes))
    members = present >= PLATE_FILL_MEMBER * max(int(fill.sum()), 1)
    members[i] = True
    taken = ground_modes | _STATE.similar[members].any(axis=0)
    ground = (lbl >= 0) & ground_modes[safe]
    holes = ndi.binary_fill_holes(fill) & ~fill
    lines = _line_spans(fill)
    stroke = _stroke(fill)
    need = max(30, int(WORD_MIN_SHARE * fill.sum()))
    found = {}
    for j in np.nonzero(~taken)[0]:
        cc, n = ndi.label(cand & (lbl == j))
        if not n:
            continue
        sizes = np.bincount(cc.ravel())
        pieces, big = [], False
        for c in np.nonzero(sizes[1:] >= WORD_MIN_PX)[0] + 1:
            piece = cc == c
            if (piece & holes).sum() >= WORD_IN_HOLES * sizes[c] or not _on_line(piece, lines):
                continue
            ring = ndi.binary_dilation(piece, iterations=WORD_RING) & ~piece & (lbl >= 0) & ~_STATE.similar[j][safe]
            if not ring.any() or ground[ring].mean() < PLATE_WORD_GROUND:
                continue
            pieces.append(piece)
            big = big or (sizes[c] >= need and WORD_STROKE[0] * stroke <= _stroke(piece) <= WORD_STROKE[1] * stroke)
        if big:
            found[j] = np.logical_or.reduce(pieces)
    return _merge_similar(found)


def _with_words(i, fill, words):
    every = [(i, fill)] + list(words)
    every.sort(key=lambda w: -int(w[1].sum()))
    union = fill.copy()
    for _, piece in words:
        union |= piece
    return every[0][0], union, every[1:]


POCKET_RING = 2  # 塊のすぐ外を見る幅(px)
POCKET_INNER_SHARE = 0.1  # そこに一番内の縁の色がこれ未満で(字は 0.27〜0.47。残りは輪郭のにじみの中間色)、
POCKET_OUTER_SHARE = 0.1  # 外側の縁の色がこれ以上なら、縁に囲まれた背景のすき間
POCKET_MIN_INNER = 3  # 一番内の縁がこれより細いと、すぐ外がにじみで埋まって縁の色が数えられない
POCKET_MAX_DROP = 0.5  # 外す面積がこれを超えるなら、字のほうを外している見込みなので外さない
STRAY_BAND_SHARE = 0.15  # 一番内の縁より外の帯に縁の色がこれ未満の塊は、縁の無い所の暗い粒(字は 0.3 以上、チャットの字の穴は 0.04)


def _drop_pockets(fill, runs, lbl):
    """縁が 2 層以上ある時、字の縁の並びになっていない塗りの塊を外す。

    字は一番内の縁に囲まれ、その外に外側の縁が続く。行や字の間で外側の縁どうしがつながって囲んだ背景のすき間
    (暗い背景なら塗りと同じ色の仲間になる)は、内側の縁を挟まずに外側の縁に接する(行の間のすき間)。
    白いチャットの字の中の暗い穴は、白に囲まれていても、その外に外側の縁が無い。
    """
    if runs[0][2] - runs[0][1] < POCKET_MIN_INNER:
        return fill
    inner = lbl == runs[0][0]
    outer = np.isin(lbl, [r[0] for r in runs[1:]])
    border = inner | outer
    reach = int(np.ceil(runs[-1][2]))
    cc, n = ndi.label(fill)
    keep = np.ones(n + 1, bool)
    keep[0] = False
    for c, sl in enumerate(ndi.find_objects(cc), start=1):
        y0, y1 = max(0, sl[0].start - reach), sl[0].stop + reach
        x0, x1 = max(0, sl[1].start - reach), sl[1].stop + reach
        piece = cc[y0:y1, x0:x1] == c
        others = fill[y0:y1, x0:x1]
        ring = ndi.binary_dilation(piece, iterations=POCKET_RING) & ~others
        if (ring.any() and inner[y0:y1, x0:x1][ring].mean() < POCKET_INNER_SHARE
                and outer[y0:y1, x0:x1][ring].mean() >= POCKET_OUTER_SHARE):
            keep[c] = False
            continue
        d = ndi.distance_transform_edt(~piece)
        band = (d > runs[0][2] + 1) & (d <= runs[-1][2] - 1) & ~others
        if band.any() and border[y0:y1, x0:x1][band].mean() < STRAY_BAND_SHARE:
            keep[c] = False
    kept = keep[cc]
    return fill if kept.sum() < (1 - POCKET_MAX_DROP) * fill.sum() else kept


UNBORDERED_RING = 6
UNBORDERED_SHARE = 0.5


def _drop_unbordered(fill, runs, lbl):
    if not runs:
        return fill
    ring = ndi.binary_dilation(fill, iterations=UNBORDERED_RING) & ~fill
    groups = [np.isin(lbl, np.nonzero(_STATE.similar[r[0]])[0]) for r in runs]
    border = max(groups, key=lambda g: int((g & ring).sum()))
    whole = float(border[ring].mean()) if ring.any() else 0.0
    cc, n = ndi.label(fill)
    if n < 2 or whole <= 0.0:
        return fill
    keep = np.ones(n + 1, bool)
    keep[0] = False
    for c, sl in enumerate(ndi.find_objects(cc), start=1):
        win = tuple(slice(max(0, s.start - UNBORDERED_RING), s.stop + UNBORDERED_RING) for s in sl)
        piece = cc[win] == c
        around = ndi.binary_dilation(piece, iterations=UNBORDERED_RING) & ~fill[win]
        share = float(border[win][around].mean()) if around.any() else 1.0
        if share < UNBORDERED_SHARE * whole:
            keep[c] = False
    kept = keep[cc]
    return fill if kept.sum() < (1 - POCKET_MAX_DROP) * fill.sum() else kept


INSIDE_DE = 20.0


def _unlabeled_inside(fill, border, lbl, lab):
    to_bg = ndi.distance_transform_edt(~((lbl >= 0) & ~fill & ~border))
    edge = fill & ~ndi.binary_erosion(fill)
    inside = ndi.binary_opening((lbl < 0) & ~fill & (to_bg > np.median(to_bg[edge])), np.ones((3, 3)))
    cc, _ = ndi.label(inside)
    out = fill.copy()
    for c, sl in enumerate(ndi.find_objects(cc), start=1):
        win = tuple(slice(max(0, s.start - 3), s.stop + 3) for s in sl)
        piece = cc[win] == c
        near = ndi.binary_dilation(piece, iterations=3) & fill[win]
        if near.any() and np.linalg.norm(lab[win][piece].mean(axis=0) - lab[win][near].mean(axis=0)) <= INSIDE_DE:
            out[win] |= piece
    return out


OFF_LINE_BODY = 0.5
OFF_LINE_OVERLAP = 0.5


def _drop_off_line(fill):
    cc, n = ndi.label(fill)
    if n < 3:
        return fill
    sizes = ndi.sum(fill, cc, range(1, n + 1))
    boxes = ndi.find_objects(cc)
    ys, xs = np.nonzero(fill)
    axis = 1 if np.ptp(ys) > np.ptp(xs) else 0
    rows = np.zeros(fill.shape[axis], int)
    for size, sl in zip(sizes, boxes):
        if size >= OFF_LINE_BODY * np.median(sizes):
            rows[sl[axis]] += 1
    rows = rows >= 2
    keep = np.ones(n + 1, bool)
    keep[0] = False
    for c, sl in enumerate(boxes, start=1):
        if rows[sl[axis]].mean() < OFF_LINE_OVERLAP:
            keep[c] = False
    kept = keep[cc]
    return fill if kept.sum() < (1 - POCKET_MAX_DROP) * fill.sum() else kept


def decompose_candidates(rgb: np.ndarray, top=3, assign_de=12.0, min_purity=0.7, max_dist=60, ground=None) -> list:
    """塗りの候補ごとの層分解を、縁らしさの得点が高い順に top 個返す。最終判断は描き直しの誤差で行う。"""
    lab = to_lab(rgb)
    modes = find_flat_modes(lab)
    if not modes:
        raise ValueError(msg("no_flat"))
    lbl = _label_modes(lab, modes, assign_de)
    centers = np.stack([m.lab for m in modes])
    _STATE.similar = np.linalg.norm(centers[:, None] - centers[None], axis=2) < 25
    ground_modes = None if ground is None else np.linalg.norm(centers - np.asarray(ground), axis=1) < PLATE_GROUND_DE
    if ground_modes is not None and not ground_modes.any():
        ground_modes = None
    H, W = lbl.shape
    edge = np.zeros((H, W), bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True

    # 塗り候補: 端に接しない成分だけ残した各色で、端からの深さが最大のもの
    bg = np.zeros((H, W), bool)
    for i in range(len(modes)):
        bg |= _edge_components(lbl == i, edge)
    cand = (lbl >= 0) & ~bg
    outside0 = _edge_components(~cand, edge)
    depth = ndi.distance_transform_edt(~outside0)
    # 塗り候補ごとに「周りに純度の高い輪がどれだけ続くか」を測り、最も縁らしい構造を持つ色を塗りとする
    tries = []
    for i in range(len(modes)):
        m = cand & (lbl == i)
        if m.sum() < 30:
            continue
        tries.append((float(np.percentile(depth[m], 90)), i))
    tries.sort(reverse=True)
    flat = flat_mask(lab)
    sm = cv2.GaussianBlur(lab, (0, 0), 0.7)
    gy, gx = np.gradient(sm, axis=(0, 1))
    grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))  # 色差の勾配(色相だけ違う縁も拾う)
    scored = []
    shifted_at = {}
    pre_at = {}
    ranked_at = {}
    soft_at = {}
    links = _smooth_links(modes, lbl, flat, cand)
    for deep, i in tries[:24]:
        seed = cand & (lbl == i)
        plain = sorted(np.nonzero(_STATE.similar[i])[0].tolist())
        cc, _ = ndi.label(cand & np.isin(lbl, plain))
        ids = np.unique(cc[seed])
        plain_fill = _clean(np.isin(cc, ids[ids > 0]))  # 割れた同色のうち、種の色とつながる部分だけ
        group, group_fill = _gradient_group(i, plain_fill, links, lbl, cand, flat)
        gloss = _gloss_group(i, plain_fill, lbl, cand) if len(group) <= len(plain) else None
        if gloss is not None:
            group, group_fill = gloss
        # 似た色だけの塗り(今までの形)と、グラデの色の山をまとめた塗りの 2 通りを候補にする。グラデの方は縁が残る時と、縁が無くても塗りの外に背景が残り、似た色だけの塗りから離れた塊を足さない時だけ
        # (縁の無い字では、背景のなめらかな色の移りをたどって背景を塗りにしてしまう)
        plain_kept = None
        plain_sharp = set()
        for members in [plain] + ([group] if len(group) > len(plain) else []):
            gradient = members is not plain
            fill = plain_fill
            if gradient:
                fill = _close_gradient_gaps(_clean(group_fill), lbl, members)
            pre = fill
            fill = _consistent_components(fill, lbl, grad, modes=modes)
            if fill.sum() < 30 or (gradient and plain_kept is not None and _adds_only_apart(fill, plain_kept)):
                continue
            if not gradient:
                plain_kept = fill
            dist = ndi.distance_transform_edt(~fill)
            profile = _profile(dist, lbl, len(modes), max_dist)
            runs = _runs(profile, i, min_purity)
            if gradient:  # 塗りの輪郭の名残(グラデの別の色の山)は縁にしない
                while runs and runs[0][0] in members and runs[0][1] <= 2:
                    runs = runs[1:]
            # 背景の区間を先に捨ててから似た色をまとめる(逆だと縁の外の似た色の背景が縁に吸われ、縁ごと捨てられる)
            before = runs
            runs, edge_kept = _drop_background_run(runs, dist, lbl, edge, max_dist, i)
            outside_k = before[len(runs)][0] if len(before) > len(runs) + 1 else None
            beyond = before[len(runs):]
            wide_end = _dropped_wide_end(before, runs)
            if _DEBUG:
                print("  runs before drop", before, "after", runs, "members", members if gradient else "-")
            # 端に接したのに縁として残した区間の色は、cand(端につながる成分を除いた物)に入っていない。
            # そのままでは _explained が 0 になって捨てるので、その色の画素のうち帯につながる成分を足して数える
            held = cand
            if edge_kept is not None:
                k_e, s_e, e_e = edge_kept[:3]
                same_e = lbl == k_e
                cc_e, _ = ndi.label(same_e)
                ids_e = np.unique(cc_e[same_e & (dist > s_e) & (dist <= e_e)])
                held = cand | np.isin(cc_e, ids_e[ids_e > 0])
            # 一番外の層の外側の色(捨てた背景の区間の色)。一番外の層が文字と背景の中間色かを確かめるのに使う
            bg_rgb = modes[before[-1][0]].rgb if len(before) > len(runs) else None
            bg_start = before[-1][1] if len(before) > len(runs) else None
            while runs and runs[-1][2] - runs[-1][1] < 2:  # 1px の区間は外に縁が続くときだけ意味がある
                runs = runs[:-1]
            wide = {}
            runs = _merge_runs(runs, modes, i, dist=dist, lbl=lbl, flat=flat, grad=grad, wide=wide, beyond=beyond)
            runs = _drop_mixtures(runs, modes, i, outside_rgb=bg_rgb)
            runs = _fill_gaps(runs, rgb, lab, dist, modes, i, bg_start, bg_rgb)
            whole = len(runs)
            sharp = _sharp_runs(runs, dist, grad, modes=modes, outside=outside_k)
            if gradient:
                sharp = _with_plain_sharp(sharp, runs, plain_sharp)
            else:
                plain_sharp = {r[0] for r in sharp}
            # 一番外の層が帯の外まで広がる色なら背景(背景の一部が縁の外側に偶然ひと回り並んだもの)
            by_band = edge_kept is not None and edge_kept[-1] == "band"
            enclosed = ndi.binary_fill_holes(fill) & ~fill

            def explained(r, last):
                # 帯の中と外の割合で残した縁は、同じ色の背景につながって帯の外まで続いて見えるので、帯で終わる事を
                # 確かめた上で収まっているとみなす
                if by_band and r[0] == edge_kept[0] and r is last:
                    return 1.0
                return _explained_merged(r, wide, dist, lbl, held, enclosed)

            def kept(rs):
                while rs and explained(rs[-1], rs[-1]) < 0.6:
                    rs = rs[:-1]
                return rs

            ranked = kept(sharp)
            cut = _cut_faded_runs(sharp, lab, fill, modes, max_dist, wide)
            soft = wide_end if wide_end is not None else _soft_reach(runs, cut, modes)
            runs = kept(cut)
            ring_px = sum(profile[b][2] * explained(r, ranked[-1]) for r in ranked for b in range(r[1], r[2]))
            shifted = _shifted_read(lab, fill, lbl, modes, grad, max_dist, assign_de) if len(runs) < whole else None
            shifted_at[len(scored)] = shifted
            if shifted:
                runs, ring_px = shifted["runs"], shifted["px"]
            # 文字の輪郭は鋭い。ぼけた背景の色の塊と見分けるため、輪郭の鋭い画素数も足す
            rim = ndi.binary_dilation(fill) & ~fill
            sharp_px = int((grad[rim] > 10).sum())
            key = (ring_px + sharp_px, deep)
            if _DEBUG:
                print("try", i, lab_to_rgb(modes[i].lab).astype(int), "ring", ring_px, "sharp", sharp_px, "fillpx", int(fill.sum()), "runs", runs)
            if gradient and not runs:
                if not before or (plain_kept is not None and _apart_px(fill, plain_kept, lab) >= 30):
                    continue
                before = []
            if runs:
                fill = fill | _cut_own_fills(fill, dist, lbl, edge, sorted(set(members) - {r[0] for r in runs}), runs[0][0])
            runs = [[wide.get((r[0], r[1]), r[0])] + list(r[1:]) for r in runs] if not shifted else runs
            pre_at[len(scored)] = pre
            ranked_at[len(scored)] = [] if shifted else ranked
            soft_at[len(scored)] = soft
            scored.append((key, i, fill, dist, profile, runs, members if gradient else None, before))
    if not scored:
        raise ValueError(msg("no_fill"))
    scored = [t + (shifted_at.get(n), pre_at[n], ranked_at[n], soft_at[n]) for n, t in enumerate(scored)]
    scored.sort(key=lambda t: t[0], reverse=True)
    scored = _prefer_pure_fill(scored, modes, lbl=lbl)
    scored = _prefer_unsplit_fill(scored, modes)
    scored = _prefer_enclosed_fill(scored, lbl)
    scored = _prefer_holed_fill(scored)
    scored = _prefer_gradient_of_seed(scored)
    out = []
    for t in scored[:top]:
        shifted = t[8] if t[8] is not None else _shifted_read(lab, t[2], lbl, modes, grad, max_dist, assign_de)
        if shifted:
            out.append(_build_shifted(modes, t[1], t[2], t[4], shifted))
            continue
        rim_run, rim_excess = _lost_rim(t[7], t[5], lab, t[2], modes, grad, max_dist)
        runs = t[5]
        if rim_run is None and rim_excess is None:
            runs, rim_excess = _one_sided_tail(t[7], runs, lab, t[2], modes, max_dist)
        if _DEBUG:
            print("rim", t[1], rim_run, rim_excess)
        fill = t[2]
        dist = t[3]
        if t[6] is not None:
            apart = _row_matched_pieces(fill, lbl, cand, t[6], lab)
            if apart.any():
                fill, dist = fill | apart, ndi.distance_transform_edt(~(fill | apart))
        if len(runs) >= 2:
            open_fill = _drop_pockets(fill, runs, lbl)
            if open_fill.sum() < fill.sum():
                fill, dist = open_fill, ndi.distance_transform_edt(~open_fill)
        if not runs:
            fill = fill | _rescue_dropped(t[9], fill, grad)
            fill = fill | _rescue_cut_pieces(fill, lbl, np.nonzero(_STATE.similar[t[1]])[0], edge, grad)
        bordered = _drop_off_line(_drop_unbordered(fill, runs, lbl))
        if bordered.sum() < fill.sum():
            fill, dist = bordered, ndi.distance_transform_edt(~bordered)
        inner = _unlabeled_inside(fill, np.isin(lbl, np.nonzero(np.any([_STATE.similar[r[0]] for r in runs] + [np.zeros(len(modes), bool)], axis=0))[0]), lbl, lab)
        if inner.sum() > fill.sum():
            fill, dist = inner, ndi.distance_transform_edt(~inner)
        if runs or ground_modes is None:
            words, joined = _word_fills(t[1], fill, runs, lbl, cand, dist)
        else:
            words, joined = _plate_words(t[1], fill, lbl, cand, ground_modes), np.zeros(fill.shape, bool)
        best_i = t[1]
        if joined.any():
            fill = fill | joined
            dist = ndi.distance_transform_edt(~fill)
        if words:
            best_i, fill, words = _with_words(t[1], fill, words)
            dist = ndi.distance_transform_edt(~fill)
        out.append(_build(modes, lbl, best_i, fill, dist, t[4], runs, rim_run=rim_run, rim_excess=rim_excess,
                          words=[(modes[j], piece) for j, piece in words] or None, soft_reach=t[11]))
    return out


def _build(modes, lbl, best_i, fill, dist, profile, runs, rim_run=None, rim_excess=None, words=None, soft_reach=None):
    if rim_run is not None:
        runs = runs + [rim_run]
    H, W = lbl.shape

    # 区間の境界を層の累積幅にする
    layer_modes = [modes[r[0]] for r in runs][::-1] + [modes[best_i]]  # 外側→内側, 最後が塗り
    bounds = [0.0] + [float(r[2]) for r in runs]
    labels = np.full((H, W), -1, np.int32)
    n_b = len(runs)
    for j, r in enumerate(runs):
        lo, hi = bounds[j], bounds[j + 1]
        if modes[r[0]].count == 0:  # 帯から足した層は色の候補の画素を持たないので、帯そのものを層の画素とする
            m = (dist > lo) & (dist <= hi)
        else:
            m = (dist > lo - 1.5) & (dist <= hi + 1.5) & np.isin(lbl, np.nonzero(_STATE.similar[r[0]])[0])
        labels[m & (labels == -1)] = n_b - 1 - j
    labels[fill] = n_b
    total = bounds[-1]
    outside = dist > total + 1.5
    rejected = [m for i, m in enumerate(modes) if i != best_i and i not in {r[0] for r in runs}]
    return LayerDecomposition(modes=layer_modes, labels=labels, outside=outside, rejected=rejected,
                              profile=profile, rim_excess=rim_excess, rim_total=total if rim_run is not None else None,
                              offsets=[None] * len(runs), words=words, soft_reach=soft_reach)


def _build_shifted(modes, best_i, fill, profile, shifted):
    entries = shifted["entries"]
    labels = shifted["labels"].copy()
    labels[fill] = len(entries)
    used = {e[0] for e in entries} | {best_i}
    return LayerDecomposition(modes=[modes[e[0]] for e in entries][::-1] + [modes[best_i]], labels=labels, outside=shifted["outside"] & ~fill,
                              rejected=[m for i, m in enumerate(modes) if i not in used], profile=profile, rim_excess=shifted["excess"],
                              rim_total=entries[-1][1] if shifted["excess"] is not None else None,
                              offsets=[e[2] for e in entries][::-1], radii=[e[1] for e in entries][::-1])
