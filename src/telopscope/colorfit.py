# SPDX-License-Identifier: MIT
"""層の色(単色・グラデーション)を「描き直し → 劣化の再現 → 元画像と比較」で詰める。

1. 各層の「線の中心」(層の中で輪郭から遠い画素)でグラデーションか単色かを決め、初期値を出す
2. 元画像の劣化(縮小→拡大のぼけ、またはガウスぼけ、と JPEG)を、描き直しと元画像が最も合う組で推定する
3. 描き直し→劣化→元画像と比べ、単色はその色、グラデーションは両端の色を、ずれの分だけ直す(数回)
"""
import io
import os

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _hex(c01):
    r, g, b = (int(round(float(v) * 255)) for v in np.clip(c01, 0, 1))
    return f"#{r:02X}{g:02X}{b:02X}"


def _lab(c01):
    return cv2.cvtColor(np.float32(c01).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]


def grad_u(cov, angle):
    """層の形(cov>0.01 の外接範囲)で 0→1 に正規化した、向き angle の位置 u。SVG・CSS の書き出しと同じ向き(0 度が右、90 度が下)。"""
    h, w = cov.shape
    d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    yy, xx = np.mgrid[0:h, 0:w]
    proj = xx * d[0] + yy * d[1]
    m = cov > 0.01
    if not m.any():
        return np.zeros((h, w), np.float32)
    lo, hi = proj[m].min(), proj[m].max()
    return np.clip((proj - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def stop_basis(u, stops):
    """位置 u(0..1)での各色の点の重み(区分一次の補間)。戻り値 (N, 点の数)。"""
    u = np.clip(np.asarray(u, np.float32).ravel(), 0, 1)
    st = np.asarray(stops, np.float32)
    B = np.zeros((len(u), len(st)), np.float32)
    for j in range(len(st)):
        if j > 0:
            a, b = st[j - 1], st[j]
            m = (u >= a) & (u <= b)
            B[m, j] = (u[m] - a) / max(b - a, 1e-6)
        if j < len(st) - 1:
            a, b = st[j], st[j + 1]
            m = (u >= a) & (u < b) if j + 1 < len(st) - 1 else (u >= a) & (u <= b)
            B[m, j] = np.maximum(B[m, j], (b - u[m]) / max(b - a, 1e-6))
    B[u < st[0], 0] = 1.0
    B[u > st[-1], -1] = 1.0
    return B / np.maximum(B.sum(axis=1, keepdims=True), 1e-6)


def grad_map(cov, colors, stops, angle):
    """層の形に、色の点 colors(位置 stops)を向き angle で並べたグラデの色の像。"""
    u = grad_u(cov, angle)
    h, w = u.shape
    return (stop_basis(u, stops) @ np.asarray(colors, np.float32)).reshape(h, w, 3)


def stroke_depths(region, q=None):
    depth = ndi.distance_transform_edt(region)
    cc, n = ndi.label(region)
    if n == 0:
        return depth, np.zeros(region.shape, np.float64)
    index = np.arange(1, n + 1)
    if q is None:
        per = ndi.maximum(depth, cc, index)
    else:
        per = ndi.labeled_comprehension(depth, cc, index, lambda v: np.percentile(v, q), np.float64, 0.0)
    return depth, np.concatenate([[0.0], np.atleast_1d(per)])[cc]


def deepest_core(region):
    depth, thick = stroke_depths(region, 90)
    deep = thick >= 1.5
    core = deep & (depth >= np.maximum(1.5, 0.8 * thick))
    if core.sum() < 15:
        core = deep & (depth >= np.maximum(1.5, 0.6 * thick))
    return core


def _deep_core(vis, roi, solid=None):
    """層の中で輪郭から遠い画素。線が細くて中心が取れない時は None。"""
    region = (vis >= 0.5) & roi
    if region.sum() < 10:
        return None
    # 線の太さの代表値は上位 10% の深さ(最大値だと、1か所の太い塊だけが「中心」になってしまう)
    depth, thick = stroke_depths(region if solid is None else region | solid, 90)
    core = (thick >= 1.5) & (depth >= np.maximum(1.5, 0.6 * thick)) & region
    return core if core.sum() >= 15 else None


TINT_BRIDGE = 3


def tint_solid(tint, vis, roi):
    region = (vis >= 0.5) & roi
    return tint | (ndi.binary_dilation(tint, iterations=TINT_BRIDGE) & ndi.binary_dilation(region, iterations=TINT_BRIDGE))


def core_mask(vis, roi, solid=None):
    """層の中で輪郭から遠い画素(ぼけ・圧縮が届きにくい)。細い層は見えている所全体。"""
    core = _deep_core(vis, roi, solid)
    if core is not None:
        return core
    region = (vis >= 0.5) & roi
    return region if region.sum() < 10 else (vis >= 0.6) & roi


GRAD_BINS = 32
GRAD_MAX_STOPS = 8
ANGLE_BINS = 24
STOP_GRID = np.round(np.arange(0.03, 0.975, 0.01), 2)
STOP_ENOUGH = 0.012
STOP_GAMUT_SLACK = 0.05


def _binned(u, px):
    """位置 u を区間に分け、区間ごとの色の中央値・中心・画素数(少ない区間は除く)。輪郭の混ざりやむらに強くする。"""
    edges = np.linspace(0, 1, GRAD_BINS + 1)
    need = max(10, int(0.01 * len(u)))
    cs, ms, ns = [], [], []
    for i in range(GRAD_BINS):
        sel = (u >= edges[i]) & (u < edges[i + 1]) if i < GRAD_BINS - 1 else (u >= edges[i])
        if sel.sum() >= need:
            cs.append(float(np.median(u[sel])))
            ms.append(np.median(px[sel], axis=0))
            ns.append(float(sel.sum()))
    return np.array(cs, np.float32), np.array(ms, np.float32), np.sqrt(np.array(ns, np.float32))


def _wfit(B, M, w):
    sol, *_ = np.linalg.lstsq(B * w[:, None], M * w[:, None], rcond=None)
    return sol, float((((B @ sol - M) ** 2).sum(axis=1) * w ** 2).sum())


def _stop_ok(c, knots):
    inner = knots[1:-1]
    return not inner or ((c < inner[0]).sum() >= 2 and (c > inner[-1]).sum() >= 2
                         and all(((c > a) & (c < b)).sum() >= 1 or b - a >= 0.03 for a, b in zip(knots, knots[1:])))


def _best_insert(c, M, w, knots, count):
    best = None
    grid = STOP_GRID if count == 1 else STOP_GRID[::2]
    picks = [(t,) for t in grid] if count == 1 else [(a, b) for i, a in enumerate(grid) for b in grid[i + 1:]]
    for ts in picks:
        if any(t in knots for t in ts):
            continue
        ks = sorted(knots + list(ts))
        if not _stop_ok(c, ks):
            continue
        sol, r = _wfit(stop_basis(c, ks), M, w)
        if best is None or r < best[0]:
            best = (r, ks, sol)
    return best


def _settle(c, M, w, knots, res, sol):
    for j in range(1, len(knots) - 1):
        for t in np.round(np.arange(knots[j] - 0.03, knots[j] + 0.031, 0.01), 2):
            if not knots[j - 1] < t < knots[j + 1]:
                continue
            ks = knots[:j] + [float(t)] + knots[j + 1:]
            if not _stop_ok(c, ks):
                continue
            s, r = _wfit(stop_basis(c, ks), M, w)
            if r < res:
                knots, res, sol = ks, r, s
    return knots, res, sol


def _in_gamut(sol) -> bool:
    return float(np.min(sol)) >= -STOP_GAMUT_SLACK and float(np.max(sol)) <= 1 + STOP_GAMUT_SLACK


def _fit_stops(c, M, w, in_gamut=False):
    """in_gamut: 色の点が 0〜1 の外へはみ出した段は採らず、はみ出さなかった最後の段で止める。区間の中央値の 1〜2 個だけが
    別の色の時、それに合わせて点を足すと点の色が外挿で範囲の外へ飛ぶ(縁の層に混ざった塗りの画素を帯として当てた時に起きた)。"""
    knots = [0.0, 1.0]
    sol, res = _wfit(stop_basis(c, knots), M, w)
    enough = STOP_ENOUGH ** 2 * float((w ** 2).sum())
    kept = (knots, res, sol)
    while len(knots) < GRAD_MAX_STOPS and res > enough:
        got = _best_insert(c, M, w, knots, 1)
        if got is None or got[0] >= 0.5 * res:
            got = _best_insert(c, M, w, knots, 2) if len(knots) + 2 <= GRAD_MAX_STOPS else None
            if got is None or got[0] >= 0.5 * res:
                break
        knots, res, sol = _settle(c, M, w, [float(t) for t in got[1]], got[0], got[2])
        if not in_gamut or _in_gamut(sol):
            kept = (knots, res, sol)
    knots, res, sol = kept
    return [np.clip(v, 0, 1) for v in sol], [round(t, 2) for t in knots], res


def _angle_spread(px, ys, xs, cov, th):
    u = grad_u(cov, th)[ys, xs]
    k = np.minimum((u * ANGLE_BINS).astype(int), ANGLE_BINS - 1)
    n = np.maximum(np.bincount(k, minlength=ANGLE_BINS), 1).astype(np.float64)
    res = 0.0
    for ch in range(px.shape[1]):
        s = np.bincount(k, px[:, ch], ANGLE_BINS)
        res += float((np.bincount(k, px[:, ch] ** 2, ANGLE_BINS) - s ** 2 / n).sum())
    return res


def detect_gradient(img, cov, core, min_de=10.0, min_gain=0.6, in_gamut=False):
    """線の中心の画素の色が、位置の区分一次式で説明できるか。戻り値 None か (色の点の並び, 位置の並び, 向き)。

    向きは帯に区切った時の帯の中のばらつきが最小の向き、色の点は位置の区間ごとの中央値に足していく(_fit_stops)。"""
    if core.sum() < 30:
        return None
    ys, xs = np.nonzero(core)
    px = img[ys, xs]
    if float(((px - px.mean(axis=0)) ** 2).sum()) <= 1e-9:
        return None
    spread = {float(th): _angle_spread(px, ys, xs, cov, th) for th in np.arange(0, 180, 7.5)}
    th0 = min(spread, key=spread.get)
    for th in np.arange(th0 - 6, th0 + 6.1, 1.5):
        spread[float(th)] = _angle_spread(px, ys, xs, cov, th)
    th = min(spread, key=spread.get)
    u = grad_u(cov, th)[ys, xs]
    if float(np.ptp(u)) < 0.5:  # 線の中心が向きの半分も覆わないと、両端の色は外挿になり当てにならない
        return None
    c, M, w = _binned(u, px)
    if len(c) < 4:
        return None
    mean = (M * (w ** 2)[:, None]).sum(axis=0) / (w ** 2).sum()
    base = float((((M - mean) ** 2).sum(axis=1) * w ** 2).sum())
    if base <= 1e-9:
        return None
    colors, stops, res = _fit_stops(c, M, w, in_gamut)
    if 1 - res / base < min_gain:
        return None
    if max(np.linalg.norm(_lab(colors[i]) - _lab(colors[j])) for i in range(len(colors)) for j in range(i)) < min_de:
        return None
    return colors, stops, float(th) % 360


def _jpeg(img01, q):
    if q is None:
        return img01
    buf = io.BytesIO()
    Image.fromarray((np.clip(img01, 0, 1) * 255).astype(np.uint8)).save(buf, "JPEG", quality=q)
    return np.asarray(Image.open(buf).convert("RGB"), np.float32) / 255.0


def degrade_in_place(m, pred01, deg):
    """切り抜きの描き直しを元画像の同じ位置に埋め戻し、画像全体に劣化を掛けてから切り抜き直す
    (JPEG のブロックや縮小の画素の区切りを元画像と揃える)。"""
    y0, y1, x0, x1 = m.box
    full = m.full.copy()
    full[y0:y1, x0:x1] = pred01
    return degrade(full, deg)[y0:y1, x0:x1]


def degrade(pred01, deg):
    kind, val, q = deg
    x = pred01.astype(np.float32)
    if kind == "gauss" and val > 0:
        x = cv2.GaussianBlur(x, (0, 0), val)
    elif kind == "resize" and val < 1:
        h, w = x.shape[:2]
        small = cv2.resize(x, (max(1, int(w * val)), max(1, int(h * val))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return _jpeg(x, q)


def jpeg_quality(full01) -> int | None:
    """JPEG ゴースト: 画像を品質 q で再圧縮した時の変化が、元の品質の所で谷になる。谷が浅ければ非圧縮とみなす。"""
    errs = {}
    for q in range(60, 100, 5):
        errs[q] = float(np.abs(_jpeg(full01, q) - full01).mean())
    qs = sorted(errs)
    # 品質を上げるほど変化は減るので、そのぶんを差し引いた谷を探す(隣より明らかに小さい所)
    best, best_drop = None, 0.0
    for k in range(1, len(qs) - 1):
        q = qs[k]
        drop = min(errs[qs[k - 1]], errs[qs[k + 1]]) - errs[q]
        if drop > best_drop:
            best, best_drop = q, drop
    return best if best_drop > 0.0003 else None


def estimate_degradation(m, widths, shadow):
    """劣化の組(ぼけの種類と量、JPEG の品質)。品質は JPEG ゴースト、ぼけはテロップ内の層の境目だけで比べる
    (背景の推定誤差を入れないため)。"""
    q = jpeg_quality(m.full)
    pred, covs = m.render(widths, shadow)
    layers = covs + [m.alpha_fill]
    edge = np.zeros(m.alpha_fill.shape, bool)
    for a in layers:
        edge |= (a > 0.05) & (a < 0.95)
    inside = (covs[0] if covs else m.alpha_fill) > 0.5
    region = ndi.binary_dilation(edge, iterations=2) & ndi.binary_erosion(inside, iterations=2)
    if region.sum() < 50:
        region = m.roi
    best = None
    blurs = [("gauss", s) for s in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)] + [("resize", s) for s in (0.5, 0.6, 0.7, 0.8, 0.9)]
    for kind, val in blurs:
        x = degrade_in_place(m, pred, (kind, val, q))
        err = float(((x - m.img)[region] ** 2).mean())
        if best is None or err < best[0]:
            best = (err, (kind, val, q))
    return best[1]


GRAD_MAX_RATIO = 0.6  # グラデを採るのは、位置ごとの色の誤差が単色の 6 割未満の時
STRAY_END_SPAN = 0.2  # 縁のグラデの端の区間がこれより短く、
STRAY_END_DE = 30.0   # 端の色が隣の色の点とこれより離れていれば、端は縁の外の物（背景・切り抜きの端）を拾った物


def _cut_stray_head(cols, stops):
    for j in range(len(cols) - 2):
        if stops[j + 1] - stops[0] >= STRAY_END_SPAN:
            return None
        if float(np.linalg.norm(_lab(cols[j]) - _lab(cols[j + 1]))) > STRAY_END_DE:
            return list(cols[j + 1:]), list(stops[j + 1:])
    return None


def trim_stray_ends(g):
    """縁のグラデの両端で、短い区間のうちに急に別の色へ飛ぶ所を切り、端の外はその先の色で埋まる（SVG の線形グラデと同じ）。字が切り抜きの端で切れると、
    縁の層の端の所に背景が入り、縁が「黒→水色」のような端だけ別の色のグラデとして当たった（例: 位置 0〜0.15 で
    黒から水色）。塗りのつや（途中の帯）は端でなく途中にあるので、塗りには使わない。"""
    if not g or len(g[0]) < 3:
        return g
    cols, stops = list(g[0]), [float(v) for v in g[1]]
    head = _cut_stray_head(cols, stops)
    if head:
        cols, stops = head
    tail = _cut_stray_head(cols[::-1], [1.0 - v for v in stops[::-1]]) if len(cols) >= 3 else None
    if tail:
        cols, stops = tail[0][::-1], [1.0 - v for v in tail[1][::-1]]
    return g if head is None and tail is None else (cols, stops, g[2])


def _stray_end(g) -> bool:
    return trim_stray_ends(g) is not g


BORDER_FIT_RATIO = 0.75


def _mean_de(px_lab, rgb):
    ref = cv2.cvtColor(np.float32(np.clip(rgb, 0, 1)).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab)[:, 0]
    return float(np.linalg.norm(px_lab - ref, axis=-1).mean())


def border_fit_ratio(img, cov, core, g) -> float:
    """縁の線の中心の画素とグラデの色差の平均が、中央値の単色との色差の平均の何倍か。"""
    ys, xs = np.nonzero(core)
    px = np.float32(img[ys, xs])
    px_lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab)[:, 0]
    solid = _mean_de(px_lab, np.broadcast_to(np.median(px, axis=0), px.shape))
    return _mean_de(px_lab, grad_map(cov, g[0], g[1], g[2])[ys, xs]) / max(solid, 1e-6)


def border_gradient_explains(img, cov, core, g) -> bool:
    """縁のグラデが単色より画素の色をよく言い当てるか。層の分け方で別の層の画素が一部の行に混ざると、区間の中央値がその色になり、
    色の点を足せる当てはめは混ざりを狭い帯として当てる。帯の中には混ざった色ともとの色の両方が残るので、色差は単色と変わらない。"""
    return border_fit_ratio(img, cov, core, g) <= BORDER_FIT_RATIO


def border_gradient_ok(g, vis, roi) -> bool:
    """縁の層に当たったグラデを採るか。線の中心が取れない細い縁の物は採らない。端の飛びは先に trim_stray_ends で切っておく。"""
    return bool(g) and _deep_core(vis, roi) is not None


def _refine_parts(m, cores, sim):
    palette = [np.asarray(c, np.float32) for c in m.fill_palette]
    for p, core in enumerate(cores):
        if core.sum() >= 10:
            palette[p] = np.clip(palette[p] + np.median(m.img[core], axis=0) - np.median(sim[core], axis=0), 0, 1)
    m.fill_palette = palette
    m.paint_fill()


def _settle_after_degrade(m, widths, shadow, deg, layer, core, param, k, reach=(-0.02, -0.01, 0.01, 0.02)):
    cols, stops, th = param
    stops = [float(t) for t in stops]
    ys, xs = np.nonzero(core)
    u = grad_u(layer, th)[ys, xs]
    _, M_obs, w = _binned(u, m.img[ys, xs])

    def err(st):
        m.colors[k] = grad_map(layer, cols, st, th)
        pred, _ = m.render(widths, shadow)
        _, M_sim, _ = _binned(u, degrade_in_place(m, pred, deg)[ys, xs])
        return float((np.abs(M_sim - M_obs).sum(axis=1) * w).sum())

    best = err(stops)
    for j in range(1, len(stops) - 1):
        base = stops[j]
        for dt in reach:
            t = round(base + dt, 2)
            if not stops[j - 1] < t < stops[j + 1]:
                continue
            st = stops[:j] + [t] + stops[j + 1:]
            e = err(st)
            if e < best:
                best, stops = e, st
    return [cols, stops, th]


def refine_layer_colors(m, widths, shadow, layers, vis, iters=3, tint=None):
    """戻り値: 層ごとの色の指定(外側の縁→…→塗り)。単色は '#RRGGBB'、グラデは dict(gradient=...)。
    m.colors は描き直しに使う形(単色 (3,) かグラデの色の像 HxWx3)に置き換わる。"""
    n = len(layers)
    ink_solid = None if tint is None else tint_solid(tint, vis[n - 1], m.roi)
    cores = [core_mask(vis[k], m.roi, ink_solid if k == n - 1 else None) for k in range(n)]
    if tint is not None:
        cores[n - 1] = cores[n - 1] | (tint & m.roi)
    grads = [detect_gradient(m.img, layers[k], cores[k], in_gamut=k < n - 1) for k in range(n)]
    grads = [g if k == n - 1 else trim_stray_ends(g) for k, g in enumerate(grads)]
    # 線の中心が取れない細い縁(2〜3px)は、どの画素も縁の外の背景と混ざるので、位置で色が変わって見えるのは背景の色。
    # グラデにしない(例: 幅 2px の黒縁が、背景の明るい所で「薄い黄色→茶→黒」のグラデに当たり、
    # 描き直すと縁の上半分が薄くなって、元より細く見えた)
    grads = [g if k == n - 1 or (border_gradient_ok(g, vis[k], m.roi) and border_gradient_explains(m.img, layers[k], cores[k], g))
             else None for k, g in enumerate(grads)]
    parts = m.fill_part_masks()
    if parts is not None:
        grads[n - 1] = None
        part_cores = [core_mask(vis[n - 1] * part, m.roi) for part in parts]
        cores[n - 1] = part_cores[0]
    for k, g in enumerate(grads):
        if g:
            m.colors[k] = grad_map(layers[k], g[0], g[1], g[2])
    deg = estimate_degradation(m, widths, shadow)
    m.degradation = deg
    params = [list(g) if g else np.asarray(m.colors[k], np.float32).copy() for k, g in enumerate(grads)]
    if parts is not None:
        params[n - 1] = np.asarray(m.fill_palette[0], np.float32)
    raw = [list(g) if g else None for g in grads]  # 詰める前のグラデ(詰めると悪くなる場合に戻す)
    for _ in range(iters):
        pred, _ = m.render(widths, shadow)
        sim = degrade_in_place(m, pred, deg)
        for k in range(n):
            core = cores[k]
            if k == n - 1 and parts is not None:
                _refine_parts(m, part_cores, sim)
                params[k] = np.asarray(m.fill_palette[0], np.float32)
                continue
            if core.sum() < 10:
                continue
            if grads[k] is None:
                delta = np.median(m.img[core], axis=0) - np.median(sim[core], axis=0)
                params[k] = np.clip(params[k] + delta, 0, 1)
                m.colors[k] = params[k]
            else:
                cols, stops, th = params[k]
                ys, xs = np.nonzero(core)
                B = stop_basis(grad_u(layers[k], th)[ys, xs], stops)
                so, *_ = np.linalg.lstsq(B, m.img[ys, xs], rcond=None)
                ss, *_ = np.linalg.lstsq(B, sim[ys, xs], rcond=None)
                cols = [np.clip(c + (a - b), 0, 1) for c, a, b in zip(cols, so, ss)]
                params[k] = [cols, stops, th]
                m.colors[k] = grad_map(layers[k], cols, stops, th)
    # グラデにした層は、単色で描いた時より位置ごとの色(区間ごとの中央値)の誤差が十分減っているかを確かめる
    # (圧縮・ぼけによる明るさのむらを傾きと取り、両端の補正で外挿が膨らむことがある。画素ごとの誤差はつや・圧縮の
    # むらに埋もれるので、検出と同じく区間の中央値で比べる)
    for k in range(n):
        if grads[k] is None or cores[k].sum() < 10:
            continue
        core = cores[k]
        ys, xs = np.nonzero(core)
        u = grad_u(layers[k], params[k][2])[ys, xs]
        _, M_obs, w = _binned(u, m.img[ys, xs])

        def binned_err():
            pred, _ = m.render(widths, shadow)
            _, M_sim, _ = _binned(u, degrade_in_place(m, pred, deg)[ys, xs])
            return float((np.abs(M_sim - M_obs).sum(axis=1) * w).sum() / max(w.sum(), 1e-6))

        err_g = binned_err()
        keep_c, keep_p = m.colors[k], params[k]
        m.colors[k] = grad_map(layers[k], *raw[k])
        err_raw = binned_err()
        if err_raw < err_g:
            err_g, keep_c, keep_p = err_raw, m.colors[k], raw[k]
        solid = np.median(m.img[core], axis=0).astype(np.float32)
        for _ in range(iters):
            m.colors[k] = solid
            pred, _ = m.render(widths, shadow)
            sim = degrade_in_place(m, pred, deg)
            solid = np.clip(solid + np.median(m.img[core], axis=0) - np.median(sim[core], axis=0), 0, 1)
        m.colors[k] = solid
        err_s = binned_err()
        if os.environ.get("TELOPSCOPE_DEBUG"):
            print("grad check", k, round(err_g, 4), round(err_s, 4), [_hex(c) for c in keep_p[0]], keep_p[1])
        if err_g > GRAD_MAX_RATIO * err_s:
            grads[k], params[k] = None, solid
        else:
            m.colors[k], params[k] = keep_c, keep_p
    k = n - 1
    if grads[k] is not None and parts is None and cores[k].sum() >= 10:
        params[k] = _settle_after_degrade(m, widths, shadow, deg, layers[k], cores[k], params[k], k)
        m.colors[k] = grad_map(layers[k], *params[k])
    specs = []
    for k in range(n):
        if grads[k] is None:
            specs.append(_hex(params[k]))
        else:
            cols, stops, th = params[k]
            g = {"colors": [_hex(c) for c in cols], "angle": round(th, 1)}
            if len(cols) > 2 or stops[0] > 0 or stops[-1] < 1:
                g["stops"] = [round(float(v), 3) for v in stops]
            specs.append({"gradient": g})
    return specs
