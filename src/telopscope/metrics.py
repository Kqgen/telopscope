# SPDX-License-Identifier: MIT
from __future__ import annotations

import cv2
import numpy as np

GAP_FAR_PX = 40.0
NARROW_RATIO = 0.5
NO_BORDER_INNER = 2.0
GAP_POCKET_R = 3
GAP_ALIGN_Y = 3
GAP_ALIGN_X = 12
GAP_MIN_CORE = 20


def inner_width(borders: list) -> float:
    return float(borders[-1]["width"]) if borders else NO_BORDER_INNER


def ink_spacing(fill: np.ndarray, inner_width: float) -> dict:
    fill = np.asarray(fill, bool)
    ys, xs = np.nonzero(fill)
    if not len(ys):
        return {"ink_width": 0, "ink_height": 0, "gap_p10": None, "gap_median": None, "narrow_gap_px": 0}
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    out = {"ink_width": x1 - x0, "ink_height": y1 - y0, "gap_p10": None, "gap_median": None, "narrow_gap_px": 0}
    mask = fill.astype(np.uint8)
    count, comp = cv2.connectedComponents(mask, connectivity=8)
    if count <= 2:
        return out
    dist, near = cv2.distanceTransformWithLabels(1 - mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    owner = np.zeros(int(near.max()) + 1, np.int32)
    owner[near[ys, xs]] = comp[ys, xs]
    nearest = owner[near]
    border = np.zeros(fill.shape, bool)
    border[:, 1:] |= nearest[:, 1:] != nearest[:, :-1]
    border[1:, :] |= nearest[1:, :] != nearest[:-1, :]
    window = np.zeros(fill.shape, bool)
    window[y0:y1, x0:x1] = True
    width = 2.0 * dist[border & ~fill & window]
    if not len(width):
        return out
    out["narrow_gap_px"] = int((width < NARROW_RATIO * inner_width).sum())
    between = width[width <= GAP_FAR_PX]
    if len(between):
        out["gap_p10"] = round(float(np.percentile(between, 10)), 2)
        out["gap_median"] = round(float(np.median(between)), 2)
    return out


def thicken(alpha: np.ndarray, e: float) -> np.ndarray:
    if abs(e) < 1e-6:
        return alpha
    pad = int(np.ceil(abs(e))) + 2
    inside = np.pad(alpha >= 0.5, pad)
    d_in = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
    signed = np.where(inside, d_in - 0.5, 0.5 - d_out)
    return np.clip(signed + e + 0.5, 0.0, 1.0).astype(np.float32)


def outline_length(alpha: np.ndarray) -> float:
    contours, _ = cv2.findContours(np.pad((alpha >= 0.5).astype(np.uint8), 1), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(c, True) for c in contours))


def _narrow_gaps(ink: np.ndarray) -> np.ndarray:
    pad = GAP_POCKET_R + 2
    padded = np.pad(ink.astype(np.uint8), pad)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GAP_POCKET_R + 1, 2 * GAP_POCKET_R + 1))
    pocket = (cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel) > 0) & (padded == 0)
    return pocket[pad:-pad, pad:-pad]


def gap_closure(obs: np.ndarray, cand: np.ndarray) -> float:
    """観測した塗り obs の、字の穴・画と画の狭い隙間（幅 2*GAP_POCKET_R px 未満の背景）のうち、cand の墨がふさぐ割合。
    字ごとに字間のずれがたまるので、obs の高さほどの幅の区間ごとに、cand を重なりが最も高い位置
    （縦 ±GAP_ALIGN_Y・横 ±GAP_ALIGN_X px）へずらして数える。obs に狭い隙間が無ければ 0。"""
    core = _narrow_gaps(obs >= 0.5)
    if int(core.sum()) < GAP_MIN_CORE:
        return 0.0
    height, width = obs.shape
    margin_y, margin_x = GAP_ALIGN_Y + height, GAP_ALIGN_X + width
    canvas = np.zeros((height + 2 * margin_y, width + 2 * margin_x), np.float32)
    top = margin_y + (height - cand.shape[0]) // 2
    canvas[top:top + cand.shape[0], margin_x:margin_x + cand.shape[1]] = cand
    blurred = cv2.GaussianBlur(canvas, (0, 0), 1.0)
    soft = cv2.GaussianBlur(obs.astype(np.float32), (0, 0), 1.0)
    step = max(height, 24)
    covered = 0
    for x0 in range(0, width, step):
        x1 = min(width, x0 + step)
        window_core = core[:, x0:x1]
        if not window_core.any():
            continue
        window = soft[:, x0:x1]
        best = None
        for dy in range(-GAP_ALIGN_Y, GAP_ALIGN_Y + 1):
            for dx in range(-GAP_ALIGN_X, GAP_ALIGN_X + 1):
                ys, xs = margin_y - dy, margin_x + x0 - dx
                part = blurred[ys:ys + height, xs:xs + x1 - x0]
                score = float(np.minimum(window, part).sum() / max(float(np.maximum(window, part).sum()), 1e-6))
                if best is None or score > best[0]:
                    best = (score, ys, xs)
        _, ys, xs = best
        ink = canvas[ys:ys + height, xs:xs + x1 - x0] >= 0.5
        covered += int(ink[window_core].sum())
    return covered / int(core.sum())
