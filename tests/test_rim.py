# SPDX-License-Identifier: MIT
"""telopscope の縁の方向ごとの断面（rim.py）の軽い試験。"""
from __future__ import annotations

import math

import numpy as np

from telopscope import rim
from telopscope.layers import to_lab

BLACK = (12, 12, 13)
GRAY = (53, 53, 53)


def _disc_picture(ring: int, shift: tuple[int, int], split: int = 235) -> tuple[np.ndarray, np.ndarray]:
    size, radius, cx, cy = 400, 60, 200, 170
    yy, xx = np.indices((size, size))
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[:] = GRAY
    rgb[split:] = BLACK
    r = np.hypot(xx - cx, yy - cy)
    if shift != (0, 0):
        rgb[np.hypot(xx - cx - shift[0], yy - cy - shift[1]) <= radius + ring] = BLACK
    rgb[r <= radius + ring] = BLACK
    rgb[r <= radius] = 255
    return rgb, r <= radius


def _split(ring: int, shift: tuple[int, int]) -> dict | None:
    rgb, fill = _disc_picture(ring, shift)
    lab = to_lab(rgb)
    color = to_lab(np.array([[BLACK]], np.uint8))[0, 0]
    return rim.ring_split(rim.sector_ends(lab, fill, color, 0, 30), 0)


def test_ring_that_goes_one_way_only_is_split_into_width_and_excess() -> None:
    got = _split(2, (5, 5))
    assert got is not None
    assert abs(got["width"] - 2) <= 0.5, got
    assert got["share"] >= 0.5, got
    dx, dy = got["excess"]
    assert abs(math.degrees(math.atan2(dy, dx)) - 45) <= 20, got
    assert abs(dx - 5) <= 1.5 and abs(dy - 5) <= 1.5, got


def test_ring_that_is_even_all_around_has_no_excess() -> None:
    got = _split(7, (0, 0))
    assert got is not None
    assert abs(got["width"] - 7) <= 0.5, got
    assert got["excess"] is None, got


def test_ends_that_run_long_by_about_the_tolerance_in_a_few_sectors_are_not_an_excess() -> None:
    for bump in (1.6, 2.0, 2.4):
        ends = [4.0] * rim.SECTORS
        ends[0] = ends[1] = ends[15] = 4.0 + bump
        got = rim.ring_split(ends, 0)
        assert got is not None
        assert abs(got["width"] - 4) <= 0.5, (bump, got)
        assert got["excess"] is None, (bump, got)


def test_ends_that_run_long_well_past_the_tolerance_keep_their_excess() -> None:
    ends = [4.0 + max(0.0, 4.0 * math.cos(2 * math.pi * i / rim.SECTORS)) for i in range(rim.SECTORS)]
    got = rim.ring_split(ends, 0)
    assert got is not None and got["excess"] is not None, got
    dx, dy = got["excess"]
    assert abs(dx - 4) <= 1.0 and abs(dy) <= 1.0, got


def _ring_spread(blur: float) -> float | None:
    import cv2

    rgb, fill = _disc_picture(20, (0, 0), split=400)
    if blur:
        halo = cv2.GaussianBlur((rgb[..., 0] != GRAY[0]).astype(np.float32), (0, 0), blur)[..., None]
        rgb = np.where(fill[..., None], 255, GRAY + halo * (np.float32(BLACK) - GRAY)).astype(np.uint8)
    lab = to_lab(rgb)
    color = to_lab(np.array([[BLACK]], np.uint8))[0, 0]
    got = rim.ring_split(rim.sector_ends(lab, fill, color, 0, 40), 0)
    return rim.end_spread(lab, fill, color, got["bare"], 60)


def test_outer_edge_spread_tells_a_cut_ring_from_a_fading_one() -> None:
    assert _ring_spread(0) <= 1, _ring_spread(0)
    assert _ring_spread(4.0) >= 5, _ring_spread(4.0)
