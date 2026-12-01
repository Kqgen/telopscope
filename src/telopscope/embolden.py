# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np

from . import fontmatch as fm
from .metrics import gap_closure, outline_length, thicken
from .render import FontRef

EMBOLDEN_MIN = 0.5    # これより小さい太らせは付けない（px）
EMBOLDEN_GAIN = 0.01  # 太らせて重なりがこれ以上上がる時だけ付ける
EMBOLDEN_ITER = 3
EMBOLDEN_SETTLED = 0.25
CLOSE_LIMIT = 0.1
CLOSE_STEP = 0.25


def trim(alpha: np.ndarray) -> np.ndarray:
    y0, y1, x0, x1 = fm._ink_box(alpha)
    return alpha[y0:y1, x0:x1]


def _thinned(obs: np.ndarray, e: float) -> np.ndarray | None:
    thin = thicken(obs, -e)
    return trim(thin) if (thin >= 0.5).any() else None


def shape_of(d: dict, text: str) -> np.ndarray | None:
    ref = FontRef(d["path"], d["index"], d["variation"])
    m = fm._render_alpha(ref, text.strip(), d["size"], d["tracking"], d.get("scale_x", 1.0), fm.feature_of(d))
    if m is None or not d.get("embolden"):
        return m
    return trim(thicken(m, float(d["embolden"])))


def _area_embolden(ink_area: float, m: np.ndarray) -> float:
    return (ink_area - float(m.sum())) / max(outline_length(m), 1.0)


def refit(d: dict, text: str, obs: np.ndarray) -> dict | None:
    text = text.strip()
    ref = FontRef(d["path"], d["index"], d["variation"])
    base = fm._render_alpha(ref, text, d["size"], d["tracking"], d.get("scale_x", 1.0), fm.feature_of(d))
    if base is None:
        return None
    ink_area = float(obs.sum())
    e = _area_embolden(ink_area, base)
    if abs(e) < EMBOLDEN_MIN:
        return None
    fit = m = None
    for _ in range(EMBOLDEN_ITER):
        thin = _thinned(obs, e)
        fit = None if thin is None else fm._fit_one(ref, text, thin)
        if fit is None:
            return None
        m = fm._render_alpha(ref, text, max(6, fit[1]), fit[2], fit[3], fit[4])
        if m is None:
            return None
        settled = abs(_area_embolden(ink_area, m) - e) < EMBOLDEN_SETTLED
        e = _area_embolden(ink_area, m)
        if settled:
            break
    while e >= EMBOLDEN_MIN and gap_closure(obs, thicken(m, e)) - gap_closure(obs, m) > CLOSE_LIMIT:
        if e <= EMBOLDEN_MIN:
            return None
        e = round(max(e - CLOSE_STEP, EMBOLDEN_MIN), 2)
        thin = _thinned(obs, e)
        fit = None if thin is None else fm._fit_one(ref, text, thin)
        if fit is None:
            return None
        m = fm._render_alpha(ref, text, max(6, fit[1]), fit[2], fit[3], fit[4])
        if m is None:
            return None
    if abs(e) < EMBOLDEN_MIN:
        return None
    _, size, tracking, scale_x, feature = fit
    iou = fm._score(obs, trim(thicken(m, e))) - fm._tracking_penalty(tracking, size)
    if iou < d["iou"] + EMBOLDEN_GAIN:
        return None
    return dict(d, size=max(6, size), tracking=round(tracking, 2), scale_x=round(float(scale_x), 3), palt=feature == "palt",
                halt=feature == "halt", iou=round(float(iou), 4), embolden=round(float(e), 2))
