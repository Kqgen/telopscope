# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from telopscope import pipeline as analyze_module
from telopscope import miter

slow = pytest.mark.skipif(not os.environ.get("TELOPSCOPE_SLOW_TESTS"),
                          reason="1 件に 0.5〜2 分かかる。TELOPSCOPE_SLOW_TESTS=1 の時だけ走らせる")
FONTS = Path(__file__).resolve().parent / "fonts"
W, H = 900, 360
TEXT = "回田口目"


def _glyphs(size: int, ss: int = 1) -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), size * ss)
    image = Image.new("L", (W * ss, H * ss), 0)
    ImageDraw.Draw(image).text((W * ss // 2, H * ss // 2), TEXT, font=font, fill=255, anchor="mm")
    return np.asarray(image) >= 128


def _cover(hi: np.ndarray, r: int, sharp: bool) -> np.ndarray:
    if sharp:
        k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    else:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(hi.astype(np.uint8), k) > 0


def _telop(sharp_outer: bool) -> np.ndarray:
    ss = 4
    hi = _glyphs(100, ss)
    yy, xx = np.indices((H, W))
    bg = np.stack([60 + 30 * np.sin(xx / 23.0), 90 + 20 * np.cos(yy / 17.0), 120 + 0 * xx], -1).astype(np.float32)
    out = np.clip(bg + np.random.default_rng(5).normal(0, 3, bg.shape), 0, 255)
    for mask, color in ((_cover(hi, 15 * ss, sharp_outer), (200, 30, 40)), (_cover(hi, 6 * ss, False), (255, 255, 255)), (hi, (30, 30, 30))):
        alpha = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)[..., None]
        out = out * (1 - alpha) + np.asarray(color, np.float32) * alpha
    return out


def test_corners_are_the_sharp_outward_turns_of_square_strokes_and_a_ring_has_none() -> None:
    assert len(miter.corners(_glyphs(100, 2), 2)) >= 16
    ring = np.zeros((400, 400), bool)
    yy, xx = np.indices(ring.shape)
    r = np.hypot(yy - 200, xx - 200)
    ring[(r < 150) & (r > 90)] = True
    assert miter.corners(ring, 2) == []


def test_miter_distance_reaches_a_corner_of_the_square_offset_that_the_round_one_misses() -> None:
    ss = 2
    hi = np.zeros((200, 200), bool)
    hi[60:140, 60:140] = True
    dist = ndi.distance_transform_edt(~hi).astype(np.float32) / ss
    sharp = miter.miter_distance(hi, dist, ss, 10.0)
    corner = (60 - 8 * ss, 60 - 8 * ss)
    assert dist[corner] > 10.0 >= sharp[corner]
    side = (100, 60 - 8 * ss)
    assert sharp[side] == pytest.approx(dist[side])


def test_a_miter_join_stays_on_its_border_when_a_thin_layer_next_to_it_is_dropped() -> None:
    from telopscope import fit

    layer_colors = [np.array([1.0, 1.0, 1.0]), np.array([0.8, 0.1, 0.1]), np.array([0.1, 0.1, 0.1])]
    specs = ["#FFFFFF", "#CC1A1A", "#1A1A1A"]
    kept_w, kept_c, kept_o = fit.drop_thin_layers([0.0, 9.0, 4.0], layer_colors, [None] * 3, np.ones(3), np.zeros(3))
    borders = fit.merge_same_color(kept_w, kept_c, offsets=kept_o)
    fit.attach_border_specs(borders, kept_c, layer_colors, specs, joins=["miter", "miter", None])
    assert [b.get("join") for b in borders] == ["miter", None], "落とした層の join は付けず、残った層には元の層の join を付ける"


@slow
def test_a_border_with_square_corners_is_read_as_miter_and_a_round_one_is_not() -> None:
    sharp = analyze_module.analyze(np.clip(_telop(True), 0, 255).astype(np.uint8), None)
    round_ = analyze_module.analyze(np.clip(_telop(False), 0, 255).astype(np.uint8), None)
    assert [b.get("join") for b in sharp["borders"]] == ["miter", None]
    assert [b.get("join") for b in round_["borders"]] == [None, None]
