# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .rim import FIT_TOL as MIN_REACH

SECTORS = 8
MIN_GAIN = 0.2
TIE = 0.05
TIE_GAIN_SHARE = 0.5
ONE_SIDED = 2.0
SECTOR_MIN_PIXELS = 30
MIN_SHIFT = 0.07
MIN_CONTRAST = 5.0
CORE = 0.5
BEYOND = (1, 4)
REACH_PCT = 90


def sector_index(inside: np.ndarray, n: int = SECTORS) -> np.ndarray:
    _, (iy, ix) = ndi.distance_transform_edt(~inside, return_indices=True)
    yy, xx = np.indices(inside.shape)
    angle = np.arctan2(yy - iy, xx - ix)
    return np.floor(((angle + np.pi / n) % (2 * np.pi)) / (2 * np.pi / n)).astype(int) % n


def ring_asymmetry(profile: list) -> float:
    n = len(profile)

    def mean_of(ks):
        vals = [profile[k % n] for k in ks if profile[k % n] is not None]
        return float(np.mean(vals)) if len(vals) >= 2 else None

    best = 1.0
    for k in range(n):
        a, b = mean_of((k - 1, k, k + 1)), mean_of((k + n // 2 - 1, k + n // 2, k + n // 2 + 1))
        if a is not None and b is not None and b > 0:
            best = max(best, a / b)
    return best


def common_shift(residual: np.ndarray) -> float:
    if not len(residual):
        return 0.0
    mean = residual.mean(axis=0)
    power = float((residual * residual).sum(axis=1).mean())
    return float(mean @ mean) / power if power > 0 else 0.0


def sector_contrast(lab: np.ndarray, core: np.ndarray, beyond: np.ndarray, sectors: np.ndarray, n: int = SECTORS) -> float:
    gaps = []
    for k in range(n):
        inside, outside = core & (sectors == k), beyond & (sectors == k)
        if inside.sum() >= SECTOR_MIN_PIXELS and outside.sum() >= SECTOR_MIN_PIXELS:
            gaps.append(float(np.linalg.norm(np.median(lab[inside], axis=0) - np.median(lab[outside], axis=0))))
    return float(np.median(gaps)) if gaps else float("inf")


def core_reach(outside_dist: np.ndarray, core: np.ndarray, pct: float = REACH_PCT) -> float:
    d = outside_dist[core]
    return float(np.percentile(d, pct)) if len(d) else 0.0


def choose_effect(cands: list[dict], min_gain: float = MIN_GAIN, tie: float = TIE, min_shift: float = MIN_SHIFT,
                  min_contrast: float = MIN_CONTRAST, min_reach: float = MIN_REACH, tie_gain_share: float = TIE_GAIN_SHARE) -> dict | None:
    eligible = [c for c in cands if not c["pinned"] and c["gain"] >= min_gain and c["shift"] >= min_shift and c["contrast"] >= min_contrast
                and c["reach"] > min_reach]
    if not eligible:
        return None
    best = min(eligible, key=lambda c: c["loss"])
    near = [c for c in eligible if c["loss"] <= best["loss"] * (1 + tie)]
    top_gain = max(c["gain"] for c in near)
    near = [c for c in near if c["gain"] >= tie_gain_share * top_gain]
    if len(near) == 1:
        return near[0]
    pool = [c for c in near if c["directional"]] or near
    return min(pool, key=lambda c: (c["params"], c["loss"]))
