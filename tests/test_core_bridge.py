# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np

from telopscope.colorfit import core_mask, tint_solid


def _stroke_with_dropped_band(ring: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vis = np.zeros((60, 60))
    vis[5:56, 20:30] = 1.0
    vis[25:33, 20:30] = 0.0
    tint = np.zeros((60, 60), bool)
    tint[25 + ring:33 - ring, 20:30] = True
    return vis, np.ones((60, 60), bool), tint


def test_the_stroke_just_past_a_dropped_band_keeps_its_core_when_the_band_ink_closes_the_hole() -> None:
    for ring in (0, 2):
        vis, roi, tint = _stroke_with_dropped_band(ring)
        bare = core_mask(vis, roi)
        bridged = core_mask(vis, roi, tint_solid(tint, vis, roi))
        assert not bare[33:35].any()
        assert bridged[33:35].any()
        assert not (bridged & (vis < 0.5)).any()
