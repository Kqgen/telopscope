# SPDX-License-Identifier: MIT
"""太らせ（embolden）: 塗りが書体の形より太い・細い時の太らせの px。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from telopscope import fontmatch as fm
from telopscope.embolden import shape_of
from telopscope.metrics import gap_closure

FONTS = Path(__file__).resolve().parent / "fonts"
BIZ = FONTS / "BIZUDPGothic-Bold.ttf"
SET = (BIZ, FONTS / "NotoSansJP-Bold.otf", FONTS / "ZenKakuGothicNew-Bold.ttf")
TEXT = "テロップの太さ"
HOLES = "俺参回東春"
HEAVY = FONTS / "ZenKakuGothicNew-Black.ttf"
CLOSE_LIMIT = 0.1


def _draw(stroke: int) -> np.ndarray:
    font = ImageFont.truetype(str(BIZ), 90)
    image = Image.new("L", (900, 220), 0)
    ImageDraw.Draw(image).text((40, 40), TEXT, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
    return np.asarray(image, np.float32) / 255.0


def test_a_fill_thickened_by_three_pixels_is_matched_with_its_font_and_an_embolden_of_three(tmp_path: Path) -> None:
    for path in SET:
        (tmp_path / path.name).write_bytes(path.read_bytes())
    alpha = _draw(3)
    found = fm.match_fonts(alpha, TEXT, top=3, font_dirs=[tmp_path])
    ranked = fm.rerank_by_area(found, TEXT, float(alpha.sum()), alpha)
    assert Path(ranked[0]["path"]).name == BIZ.name
    assert abs(ranked[0]["embolden"] - 3) <= 1



def test_a_fill_thinner_than_its_font_is_matched_with_a_negative_embolden(tmp_path: Path) -> None:
    from telopscope.metrics import thicken

    for path in SET:
        (tmp_path / path.name).write_bytes(path.read_bytes())
    alpha = thicken(_draw(0), -2.0)
    ranked = fm.rerank_by_area(fm.match_fonts(alpha, TEXT, top=3, font_dirs=[tmp_path]), TEXT, float(alpha.sum()), alpha)
    assert Path(ranked[0]["path"]).name == BIZ.name
    assert -3 <= ranked[0].get("embolden", 0) <= -1

def test_a_fill_that_is_not_thickened_gets_no_embolden(tmp_path: Path) -> None:
    for path in SET:
        (tmp_path / path.name).write_bytes(path.read_bytes())
    alpha = _draw(0)
    ranked = fm.rerank_by_area(fm.match_fonts(alpha, TEXT, top=3, font_dirs=[tmp_path]), TEXT, float(alpha.sum()), alpha)
    assert Path(ranked[0]["path"]).name == BIZ.name
    assert "embolden" not in ranked[0]


def _draw_heavy_open(blur: float) -> np.ndarray:
    font = ImageFont.truetype(str(HEAVY), 90)
    image = Image.new("L", (680, 190), 0)
    ImageDraw.Draw(image).text((40, 30), HOLES, font=font, fill=255)
    alpha = np.asarray(image, np.float32) / 255.0
    return cv2.GaussianBlur(alpha, (0, 0), blur) if blur else alpha


def test_an_embolden_does_not_close_the_gaps_that_are_open_in_the_fill(tmp_path: Path) -> None:
    for path in (FONTS / "NotoSansJP-Bold.otf", BIZ):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    for blur in (0.0, 0.7):
        alpha = _draw_heavy_open(blur)
        found = fm.match_fonts(alpha, HOLES, top=3, font_dirs=[tmp_path])
        top = fm.rerank_by_area(found, HOLES, float(alpha.sum()), alpha)[0]
        obs = fm.observed(alpha, HOLES)[2]
        closed = gap_closure(obs, shape_of(top, HOLES)) - gap_closure(obs, shape_of(dict(top, embolden=0), HOLES))
        assert closed <= CLOSE_LIMIT, (blur, top.get("embolden"), closed)


def test_gap_closure_counts_the_narrow_gap_a_candidate_fills() -> None:
    obs = np.zeros((40, 60), np.float32)
    obs[8:32, 6:26] = 1.0
    obs[8:32, 30:54] = 1.0
    open_gap = obs.copy()
    filled = obs.copy()
    filled[8:32, 26:30] = 1.0
    assert gap_closure(obs, open_gap) < 0.05
    assert gap_closure(obs, filled) > 0.9
    assert gap_closure(np.ones((40, 60), np.float32), filled) == 0.0
