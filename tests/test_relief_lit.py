# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np


def _white_with_inner_shadow():
    from telopscope import inset

    alpha = np.zeros((120, 320), np.float32)
    for x in (20, 120, 220):
        alpha[20:100, x:x + 80] = 1.0
        alpha[46:73, x + 26:x + 53] = 0.0
    white = np.ones(alpha.shape + (3,), np.float32)
    img = inset.shade(white, alpha, dict(distance=5.0, angle=53.0, blur=3.0, opacity=0.6, color="#3B2A10"))
    img = img * alpha[..., None] + np.float32([0.07, 0.07, 0.07]) * (1 - alpha[..., None])
    m = type("Model", (), {})()
    m.img, m.alpha_fill = img, alpha
    m.colors = [np.float32([0.07, 0.07, 0.07]), img[alpha > 0.95].mean(axis=0)]
    return m


def test_an_inner_shadow_on_a_flat_fill_is_read_from_the_unshadowed_fill() -> None:
    from telopscope import fit

    bevel, inner_shadow, fill = fit.fit_relief(_white_with_inner_shadow())
    assert bevel is None and inner_shadow is not None, "影で暗くなった平均の色を塗りにして、内側の影をベベルと取った"
    assert fill is not None and min(int(fill[i:i + 2], 16) for i in (1, 3, 5)) >= 0xF0, "塗りの色を影の無い所の色にしていない"


def test_a_plain_fill_with_soft_edges_gets_no_relief_from_the_lit_color() -> None:
    import cv2

    from telopscope import fit

    m = _white_with_inner_shadow()
    alpha = cv2.GaussianBlur(m.alpha_fill, (0, 0), 1.5)
    rng = np.random.default_rng(0)
    m.img = np.clip(alpha[..., None] * 0.97 + (1 - alpha[..., None]) * 0.07 + rng.normal(0, 0.02, m.img.shape), 0, 1).astype(np.float32)
    m.alpha_fill = alpha
    m.colors = [np.float32([0.07, 0.07, 0.07]), m.img[alpha > 0.95].mean(axis=0)]
    bevel, inner_shadow, fill = fit.fit_relief(m)
    assert bevel is None and inner_shadow is None and fill is None, "影の無い塗りに、明るい所の色を元にした影を付けた"
