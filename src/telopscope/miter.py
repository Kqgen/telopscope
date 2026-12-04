# SPDX-License-Identifier: MIT
from __future__ import annotations

import cv2
import numpy as np

MITER_LIMIT = 4.0
MIN_TURN_DEG = 40.0
MIN_EDGE_PX = 2.5
APPROX_PX = 0.6


def _unit(v):
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else v


def corners(hi: np.ndarray, ss: int, limit: float = MITER_LIMIT):
    contours, _ = cv2.findContours(hi.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    h, w = hi.shape
    found = []
    for c in contours:
        poly = cv2.approxPolyDP(c, APPROX_PX * ss, True)[:, 0, :].astype(np.float64)
        n = len(poly)
        if n < 3:
            continue
        for i in range(n):
            p, v, q = poly[i - 1], poly[i], poly[(i + 1) % n]
            if np.hypot(*(v - p)) < MIN_EDGE_PX * ss or np.hypot(*(q - v)) < MIN_EDGE_PX * ss:
                continue
            u1, u2 = _unit(p - v), _unit(q - v)
            theta = float(np.arccos(np.clip(u1 @ u2, -1.0, 1.0)))
            if np.pi - theta < np.deg2rad(MIN_TURN_DEG) or 1.0 / max(np.sin(theta / 2), 1e-9) > limit:
                continue
            inward = _unit(u1 + u2)
            y, x = (v + 2 * ss * inward).round().astype(int)[::-1]
            if not (0 <= y < h and 0 <= x < w) or not hi[y, x]:
                continue
            n1 = np.array([-(v - p)[1], (v - p)[0]])
            n1 = _unit(n1 if n1 @ inward < 0 else -n1)
            n2 = np.array([-(q - v)[1], (q - v)[0]])
            n2 = _unit(n2 if n2 @ inward < 0 else -n2)
            found.append((v, n1, n2, 1.0 / np.sin(theta / 2)))
    return found


def miter_distance(hi: np.ndarray, dist: np.ndarray, ss: int, reach: float, limit: float = MITER_LIMIT) -> np.ndarray:
    out = dist.copy()
    h, w = hi.shape
    for v, n1, n2, tip in corners(hi, ss, limit):
        half = int(np.ceil(reach * ss * tip)) + 2
        x0, x1 = max(0, int(v[0]) - half), min(w, int(v[0]) + half + 1)
        y0, y1 = max(0, int(v[1]) - half), min(h, int(v[1]) + half + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        X = np.stack([xx - v[0], yy - v[1]], -1).astype(np.float64)
        inv = np.linalg.inv(np.stack([n1, n2], 1))
        ab = X @ inv.T
        wedge = (ab[..., 0] >= 0) & (ab[..., 1] >= 0)
        dm = np.maximum(X @ n1, X @ n2) / ss
        block = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = np.where(wedge, np.minimum(block, dm), block)
    return out.astype(np.float32)


JOIN_GAIN = 0.2
JOIN_MIN_PX = 30
JOIN_CHANGE = 0.03


def set_layer_dist(m, maps) -> None:
    m.layer_dist = maps
    m._cache = None
    m._rc_key = None
    if m._gpu is not None:
        m._gpu._shape_key = None


def choose_joins(m, widths, shadow, ss: int):
    nb = m.n_borders
    if not nb or m.layer_dist is not None:
        return None
    hi = m.dist_hi <= 0
    dm = miter_distance(hi, m.dist_hi, ss, float(np.sum(m.solid(widths))))
    joins = ["round"] * nb
    maps = [m.dist_hi] * nb
    pred, _ = m.render(widths, shadow)
    err = ((pred - m.img) ** 2).sum(axis=2)
    for k in range(nb):
        trial = list(maps)
        trial[k] = dm
        set_layer_dist(m, trial)
        p, _ = m.render(widths, shadow)
        e = ((p - m.img) ** 2).sum(axis=2)
        changed = np.abs(p - pred).sum(axis=2) > JOIN_CHANGE
        if changed.sum() >= JOIN_MIN_PX and e[changed].mean() < err[changed].mean() * (1 - JOIN_GAIN):
            joins[k], maps, pred, err = "miter", trial, p, e
    set_layer_dist(m, maps if "miter" in joins else None)
    return joins
