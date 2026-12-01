# SPDX-License-Identifier: MIT
import cv2
import numpy as np
from scipy import ndimage as ndi

SECTORS = 16
ENV_RADIUS = 15
DIRECTION_SIGMA = 2.0
MIN_SECTOR_PX = 15
STEP_DE = 8.0
STEP_RUN = 2
FIT_TOL = 1.5
EXCESS_MIN_TOLS = 2.0
MIN_SECTORS = 6
MAX_SHIFT = 16
SHARP_PERCENTILE = 90
SPREAD_BACK = 8
SPREAD_TAIL = 20
SPREAD_START = 0.5
SPREAD_STOP = 0.25
LEVEL_PX = 4  # 外の端からの色の移りが、平らに止まったとみなす長さ(px)
LEVEL_DE = 3.0  # その間の色差の揺れの上限


def _sector_map(fill, sectors):
    dist, (iy, ix) = ndi.distance_transform_edt(~fill, return_indices=True)
    yy, xx = np.indices(fill.shape)
    away = cv2.GaussianBlur(np.dstack([xx - ix, yy - iy]).astype(np.float32), (0, 0), DIRECTION_SIGMA)
    ang = np.arctan2(away[..., 1], away[..., 0]) % (2 * np.pi)
    return dist, np.floor((ang + np.pi / sectors) / (2 * np.pi / sectors)).astype(np.int32) % sectors


def _outside(fill, dist):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ENV_RADIUS + 1, 2 * ENV_RADIUS + 1))
    env = ndi.binary_fill_holes(cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0)
    return ~env | (dist <= 1.5)


def _band_medians(lab, dist, sec, usable, start, max_d, sectors):
    n_b = max_d - start
    med = np.full((sectors * n_b, 3), np.nan, np.float32)
    cnt = np.zeros(sectors * n_b, np.int32)
    sel = usable & (dist > start) & (dist <= max_d)
    key = sec[sel] * n_b + np.clip(np.ceil(dist[sel]).astype(np.int32) - 1 - start, 0, n_b - 1)
    if len(key):
        order = np.argsort(key, kind="stable")
        key_s, vals_s = key[order], lab[sel][order]
        cuts = np.flatnonzero(np.diff(key_s)) + 1
        for k, group in zip(key_s[np.concatenate([[0], cuts])], np.split(vals_s, cuts)):
            med[k] = np.median(group, axis=0)
            cnt[k] = len(group)
    return med.reshape(sectors, n_b, 3), cnt.reshape(sectors, n_b)


def sector_ends(lab, fill, color_lab, start, max_d, sectors=SECTORS, de_end=STEP_DE):
    if not fill.any() or max_d - start < STEP_RUN + 1:
        return [None] * sectors
    dist, sec = _sector_map(fill, sectors)
    med, cnt = _band_medians(lab, dist, sec, _outside(fill, dist), int(start), int(max_d), sectors)
    de = np.linalg.norm(med - np.asarray(color_lab, np.float32), axis=2)
    de[cnt < MIN_SECTOR_PX] = np.nan
    ends = []
    for s in range(sectors):
        far = de[s] >= de_end
        hit = next((j for j in range(len(far) - STEP_RUN + 1) if far[j:j + STEP_RUN].all()), None)
        ends.append(None if cnt[s, 0] < MIN_SECTOR_PX or hit is None else float(start + hit))
    return ends


def _shift_grid():
    r = np.arange(-MAX_SHIFT, MAX_SHIFT + 1, dtype=float)
    return np.stack(np.meshgrid(r, r), axis=-1).reshape(-1, 2)


def _best_model(vals, units, tol):
    grid = _shift_grid()
    push = np.clip(grid @ units.T, 0, None)
    size = np.hypot(grid[:, 0], grid[:, 1])
    best = None
    for w in np.unique(vals):
        inl = np.abs(w + push - vals[None, :]) <= tol
        n = inl.sum(axis=1)
        top = np.flatnonzero(n == n.max())
        g = top[np.argmin(size[top])]
        cand = (int(n[g]), -float(size[g]), -float(w), float(w), grid[g].copy(), inl[g])
        if best is None or cand[:3] > best[:3]:
            best = cand
    return best[3], best[4], best[5]


def _refine_shift(vals, units, w, s, inlier):
    ex = vals[inlier] - w
    u = units[inlier]
    for _ in range(8):
        active = u @ s > 0
        if not active.any():
            break
        jac = u * active[:, None]
        resid = np.where(active, u @ s, 0.0) - ex
        s = s - np.linalg.lstsq(jac.T @ jac + 1e-3 * np.eye(2), jac.T @ resid, rcond=None)[0]
    return s


def ring_split(ends, start, tol=FIT_TOL, min_sectors=MIN_SECTORS):
    idx = [i for i, e in enumerate(ends) if e is not None]
    if len(idx) < min_sectors:
        return None
    vals = np.array([ends[i] for i in idx], float)
    th = 2 * np.pi * np.asarray(idx) / len(ends)
    units = np.stack([np.cos(th), np.sin(th)], axis=1)
    w, s, inlier = _best_model(vals, units, tol)
    s = _refine_shift(vals, units, w, s, inlier)
    pushed = int((units @ s > tol).sum())
    one_sided = pushed >= 2 and float(np.hypot(s[0], s[1])) >= EXCESS_MIN_TOLS * tol
    bare = inlier & (units @ s <= tol)
    return dict(width=float(w - start), share=float(inlier.sum() / len(vals)), persist=float((vals > start).mean()),
                excess=(float(s[0]), float(s[1])) if one_sided else None,
                bare=[(idx[i], float(vals[i])) for i in np.flatnonzero(bare if bare.any() else inlier)])


def end_spread(lab, fill, color_lab, bare, max_d, sectors=SECTORS):
    if not bare:
        return None
    dist, sec = _sector_map(fill, sectors)
    reach = min(int(max_d), int(max(e for _, e in bare)) + SPREAD_TAIL)
    med, cnt = _band_medians(lab, dist, sec, _outside(fill, dist), 0, reach, sectors)
    de = np.linalg.norm(med - np.asarray(color_lab, np.float32), axis=2)
    de[cnt < MIN_SECTOR_PX] = np.nan
    spreads = []
    for s, e in bare:
        row = de[s, max(0, int(e) - SPREAD_BACK):min(reach, int(e) + SPREAD_TAIL)]
        if not np.isfinite(row[:SPREAD_BACK + 1]).any():
            continue
        low = int(np.nanargmin(row[:SPREAD_BACK + 1]))
        change = _filled(row[low:] - row[low])
        change = change[:_first_level(change)]
        settled = _first_step(change)
        if settled is None:
            continue
        spreads.append(int(np.argmax(change >= 0.8 * settled)) - int(np.argmax(change >= 0.2 * settled)))
    return float(np.median(spreads)) if spreads else None


def _first_level(change):
    for k in range(len(change) - LEVEL_PX):
        seg = change[k:k + LEVEL_PX + 1]
        if change[k] >= STEP_DE and seg.max() - seg.min() <= LEVEL_DE:
            return k + 1
    return len(change)


def _filled(row):
    out = row.copy()
    last = float(out[np.isfinite(out)][0])
    for i, v in enumerate(out):
        if np.isfinite(v):
            last = float(v)
        else:
            out[i] = last
    return out


def _first_step(change):
    rise = np.diff(change)
    if not len(rise) or rise.max() <= 0:
        return None
    j = int(np.argmax(rise >= SPREAD_START * rise.max()))
    peak = rise[j]
    for k in range(j, len(rise)):
        peak = max(peak, rise[k])
        if rise[k] < SPREAD_STOP * peak:
            break
    else:
        k = len(rise)
    settled = float(change[k])
    return settled if settled >= STEP_DE else None


def end_sharpness(grad, fill, bare, sectors=SECTORS):
    if not bare:
        return 0.0
    dist, sec = _sector_map(fill, sectors)
    usable = _outside(fill, dist)
    picked = [grad[usable & (sec == s) & (dist > e - 1) & (dist <= e + 2)] for s, e in bare]
    picked = [p for p in picked if len(p)]
    return float(np.percentile(np.concatenate(picked), SHARP_PERCENTILE)) if picked else 0.0
