# SPDX-License-Identifier: MIT
"""塗りの形から直に測る字の間（metrics.ink_spacing）。"""
from __future__ import annotations

import numpy as np

from telopscope import metrics


def _two_squares(gap: int, side: int = 40, margin: int = 10) -> np.ndarray:
    fill = np.zeros((side + 2 * margin, 2 * side + gap + 2 * margin), bool)
    fill[margin:margin + side, margin:margin + side] = True
    fill[margin:margin + side, margin + side + gap:margin + 2 * side + gap] = True
    return fill


def test_gap_of_six_and_two_pixels_are_measured_and_only_the_narrow_one_is_narrow() -> None:
    wide = metrics.ink_spacing(_two_squares(6), inner_width=8.0)
    narrow = metrics.ink_spacing(_two_squares(2), inner_width=8.0)
    assert abs(wide["gap_median"] - 6) <= 0.5 and abs(narrow["gap_median"] - 2) <= 0.5
    assert abs(wide["gap_p10"] - 6) <= 0.5 and abs(narrow["gap_p10"] - 2) <= 0.5
    assert wide["narrow_gap_px"] == 0 and narrow["narrow_gap_px"] > 0
    assert wide["ink_height"] == 40 and wide["ink_width"] == 86


def test_one_blob_or_far_apart_blobs_have_no_gap() -> None:
    one = np.zeros((60, 60), bool)
    one[10:50, 10:50] = True
    got = metrics.ink_spacing(one, inner_width=8.0)
    assert got["gap_p10"] is None and got["gap_median"] is None and got["narrow_gap_px"] == 0
    far = metrics.ink_spacing(_two_squares(90), inner_width=8.0)
    assert far["gap_p10"] is None and far["narrow_gap_px"] == 0


def test_empty_fill_does_not_fail() -> None:
    got = metrics.ink_spacing(np.zeros((20, 20), bool), inner_width=4.0)
    assert got["ink_width"] == 0 and got["ink_height"] == 0 and got["gap_median"] is None
