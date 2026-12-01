# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np
import pytest

from telopscope import colorfit


def _thin_strokes_and_one_blob() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    thin = np.zeros((160, 1500), bool)
    blob = np.zeros(thin.shape, bool)
    for index in range(12):
        x = 150 + index * 40
        thin[30:130, x:x + 10] = True
    blob[30:130, 20:120] = True
    return (thin | blob).astype(np.float32), thin, blob


def test_core_of_a_layer_keeps_the_thin_strokes_when_one_thick_blob_is_in_it() -> None:
    vis, thin, blob = _thin_strokes_and_one_blob()
    core = colorfit.core_mask(vis, np.ones(vis.shape, bool))
    assert core[blob].any(), "前提: 太い塊の中心も線の中心に入る"
    share = float(core[thin].sum()) / float(core.sum())
    assert share >= 0.5, f"線の中心が太い塊に持っていかれた: 細い線の画素の割合 {share:.2f}"


def test_deepest_core_keeps_the_thin_strokes_when_one_thick_blob_is_in_it() -> None:
    vis, thin, blob = _thin_strokes_and_one_blob()
    core = colorfit.deepest_core(vis >= 0.5)
    share = float(core[thin].sum()) / float(core.sum())
    assert share >= 0.5, f"いちばん深い所が太い塊だけになった: 細い線の画素の割合 {share:.2f}"


def test_deepest_core_keeps_the_thin_strokes_when_a_thick_blob_is_joined_to_them() -> None:
    thin = np.zeros((160, 600), bool)
    for index in range(12):
        x = 100 + index * 40
        thin[30:130, x:x + 10] = True
    thin[30:40, 60:570] = True
    blob = np.zeros(thin.shape, bool)
    blob[30:60, 40:70] = True
    region = thin | blob
    from scipy import ndimage as ndi

    assert ndi.label(region)[1] == 1, "前提: 細い線と太い塊が 1 つにつながっている"
    core = colorfit.deepest_core(region)
    share = float(core[thin & ~blob].sum()) / float(core.sum())
    assert share >= 0.5, f"つながった太い塊だけがいちばん深い所になった: 細い線の画素の割合 {share:.2f}"


def test_core_of_a_single_stroke_is_unchanged() -> None:
    vis = np.zeros((80, 400), np.float32)
    vis[30:50, 40:360] = 1.0
    core = colorfit.core_mask(vis, np.ones(vis.shape, bool))
    rows = np.nonzero(core.any(axis=1))[0]
    assert (int(rows[0]), int(rows[-1])) == (35, 44)


def _border_case(paint) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = 200, 600
    cov = np.ones((h, w), np.float32)
    img = paint(h, w) + np.random.default_rng(3).normal(0, 0.01, (h, w, 3)).astype(np.float32)
    img = np.clip(img, 0, 1).astype(np.float32)
    return img, cov, colorfit.core_mask(cov, np.ones((h, w), bool))


def test_a_strip_of_another_layer_inside_a_border_is_not_taken_for_a_gradient_band() -> None:
    def leak(h, w):
        img = np.full((h, w, 3), 0.01, np.float32)
        img[int(0.25 * h):int(0.36 * h), :int(0.8 * w)] = (0.75, 0.0, 0.12)
        return img

    img, cov, core = _border_case(leak)
    g = colorfit.detect_gradient(img, cov, core)
    assert g is not None and len(g[1]) > 2, "前提: 混ざった帯が色の点の並びとして当たる"
    assert not colorfit.border_gradient_explains(img, cov, core, g), "縁の一部の行に混ざった別の層の色を、縁のグラデの帯として採った"


@pytest.mark.parametrize("top, bottom", [((0.02, 0.02, 0.02), (0.1, 0.3, 0.9)), ((0.0, 0.0, 0.0), (0.15, 0.15, 0.15))])
def test_a_real_border_gradient_is_still_taken(top, bottom) -> None:
    def ramp(h, w):
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        return np.broadcast_to((1 - t) * np.array(top, np.float32) + t * np.array(bottom, np.float32), (h, w, 3)).copy()

    img, cov, core = _border_case(ramp)
    g = colorfit.detect_gradient(img, cov, core)
    assert g is not None
    assert colorfit.border_gradient_explains(img, cov, core, g), "縁の本物のグラデを採らなかった"


# 白い縁の層の線の中心に、塗りの赤と内側の黄色の縁の画素が一部の位置で混ざった時の、区間ごとの中央値(位置・色・重み)
MIXED_BINS_U = np.array([0.015, 0.0384, 0.1189, 0.137, 0.1715, 0.2029, 0.2342, 0.2573, 0.3048, 0.3197, 0.393, 0.4114, 0.4921, 0.5161, 0.5493, 0.5818, 0.6094, 0.6354, 0.6681, 0.7002, 0.7727, 0.7889, 0.8547, 0.8863, 0.9588, 0.9798], np.float32)
MIXED_BINS_RGB = np.array([
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9804, 0.9725, 0.0000),
    (0.6549, 0.0039, 0.1137),
    (0.6471, 0.0039, 0.1098),
    (0.6510, 0.0039, 0.1098),
    (0.6529, 0.0039, 0.1118),
    (0.6510, 0.0039, 0.1098),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490),
    (0.9647, 0.9569, 0.9490)], np.float32)
MIXED_BINS_W = np.array([8.185, 3.464, 5.292, 7.681, 6.928, 6.928, 6.928, 3.873, 7.81, 6.782, 6.557, 4.359, 5.0, 6.245, 4.472, 6.083, 6.928, 5.568, 6.245, 7.0, 3.873, 4.0, 5.099, 3.464, 4.69, 3.873], np.float32)


def test_border_stops_that_would_overshoot_the_color_range_are_not_taken() -> None:
    _, free, _ = colorfit._fit_stops(MIXED_BINS_U, MIXED_BINS_RGB, MIXED_BINS_W)
    sol, _ = colorfit._wfit(colorfit.stop_basis(MIXED_BINS_U, free), MIXED_BINS_RGB, MIXED_BINS_W)
    assert float(sol.max()) > 1.05 or float(sol.min()) < -0.05, "前提: 縛らない当てはめは点の色が範囲の外へ飛ぶ"
    _, stops, _ = colorfit._fit_stops(MIXED_BINS_U, MIXED_BINS_RGB, MIXED_BINS_W, in_gamut=True)
    sol, _ = colorfit._wfit(colorfit.stop_basis(MIXED_BINS_U, stops), MIXED_BINS_RGB, MIXED_BINS_W)
    assert -0.05 <= float(sol.min()) and float(sol.max()) <= 1.05, f"範囲の外へ飛ぶ色の点の並び {stops} を縁に採った"
