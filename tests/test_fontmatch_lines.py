# SPDX-License-Identifier: MIT
"""2 行の字幕のフォント照合: 改行のある文字列を 1 行として描いて重ね、大きさを 2 行分の高さから測ると、
丸ゴシックの字が横 0.625 倍の別の書体に当たってしまう。塗りを行に分け、字の一番多い行で照合する。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from telopscope import fontmatch as fm

FONTS = Path(__file__).resolve().parent / "fonts"
FONT = FONTS / "BIZUDPGothic-Bold.ttf"
LONG_FIRST = ("まさか わたしが一番重いとは", "思いませんでした")
LONG_SECOND = ("じゃあ世の中に もし", "わたしは軽いと思ってるけど")
SIZE = 64


def _two_lines(lines: tuple[str, ...], size: int, gap: int, bridge: bool = False) -> np.ndarray:
    font = ImageFont.truetype(str(FONT), size)
    widths = [font.getlength(t) for t in lines]
    canvas = (int(max(widths)) + 80, len(lines) * (size + gap) + 80)
    img = Image.new("L", canvas, 0)
    draw = ImageDraw.Draw(img)
    for i, (t, w) in enumerate(zip(lines, widths)):
        draw.text(((canvas[0] - w) / 2, 40 + i * (size + gap)), t, font=font, fill=255)
    a = np.asarray(img, np.float32) / 255.0
    if bridge:
        on = (a >= 0.5).any(axis=1)
        gap = np.nonzero(~on[np.argmax(on):len(on) - np.argmax(on[::-1])])[0] + np.argmax(on)
        x = canvas[0] // 2
        a = a.copy()
        a[gap.min() - 1:gap.max() + 2, x:x + 6] = 1.0
    return a


@pytest.fixture()
def one_font(tmp_path: Path) -> list[Path]:
    (tmp_path / FONT.name).write_bytes(FONT.read_bytes())
    return [tmp_path]


@pytest.mark.parametrize("lines", [LONG_FIRST, LONG_SECOND], ids=["long_first", "long_second"])
@pytest.mark.parametrize("bridge,tol,iou", [(False, 0.05, 0.85), (True, 0.08, 0.82)], ids=["gap", "joined"])
def test_two_line_text_is_matched_at_the_line_size(one_font: list[Path], lines: tuple[str, str], bridge: bool, tol: float, iou: float) -> None:
    alpha = _two_lines(lines, SIZE, gap=24, bridge=bridge)
    text = "\n".join(lines)
    best = fm.match_fonts(alpha, text, top=1, font_dirs=one_font)[0]
    assert abs(best["size"] - SIZE) <= tol * SIZE
    assert abs(best["scale_x"] - 1.0) <= tol
    assert best["iou"] >= iou
    ranked = fm.rerank_by_area([best], text, float(alpha.sum()), alpha)[0]
    assert abs(ranked["size"] - SIZE) <= tol * SIZE
    assert ranked["area_ratio"] is not None and abs(ranked["area_ratio"] - 1.0) < 0.1


def test_lines_are_split_where_the_ink_is_thinnest() -> None:
    first = np.nonzero((_two_lines(LONG_SECOND[:1], SIZE, gap=24) >= 0.5).any(axis=1))[0]
    alpha = _two_lines(LONG_SECOND, SIZE, gap=24, bridge=True)
    clean = _two_lines(LONG_SECOND, SIZE, gap=24)
    rows = np.nonzero((clean >= 0.5).any(axis=1))[0]
    bands = fm.line_bands(alpha, 2)
    assert bands is not None and len(bands) == 2
    (a0, a1), (b0, b1) = bands
    assert a0 <= first.min() and first.max() < a1 <= b0
    assert b0 > first.max() and b1 >= rows.max() + 1


def test_one_line_given_two_line_text_is_not_cut() -> None:
    alpha = _two_lines(LONG_SECOND[1:], SIZE, gap=24)
    assert fm.line_bands(alpha, 2) is None
    got, text = fm.focus_line(alpha, "\n".join(LONG_SECOND))
    assert got is alpha and text == "\n".join(LONG_SECOND)


def test_one_line_text_is_left_as_it_is() -> None:
    alpha = _two_lines(LONG_SECOND[1:], SIZE, gap=24)
    got, text = fm.focus_line(alpha, LONG_SECOND[1])
    assert text == LONG_SECOND[1] and got is alpha
