# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from telopscope.layers import decompose_candidates, to_lab

FONTS = Path(__file__).resolve().parent / "fonts"
BLACK, RED, INNER, OUTER = "#141414", "#FE342A", "#FFFFFF", "#76BDFF"


def _lab(hex_color: str) -> np.ndarray:
    return to_lab(np.array([[[int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]]], np.uint8))[0, 0]


def _two_colored_text(blur: float, quality: int | None) -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 80)
    lines = (("普段が", "遊ばなすぎて"), ("マジでいらないと思ってる",))
    width, height = 1100, 280
    rng = np.random.default_rng(7)
    blocks = rng.integers(60, 140, (height // 15 + 1, width // 15 + 1, 3))
    bg = np.repeat(np.repeat(blocks, 15, axis=0), 15, axis=1)[:height, :width].astype(np.uint8)
    bg[..., 2] //= 2
    image = Image.fromarray(bg)
    draw = ImageDraw.Draw(image)
    for stroke, layer in ((12, OUTER), (5, INNER), (0, None)):
        for row, words in enumerate(lines):
            x, y = 30, 30 + row * 110
            for word in words:
                fill = layer or (RED if word == "遊ばなすぎて" else BLACK)
                draw.text((x, y), word, font=font, fill=fill, stroke_width=stroke, stroke_fill=fill)
                x += draw.textlength(word, font=font)
    image = image.filter(ImageFilter.GaussianBlur(blur))
    if quality:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        image = Image.open(buffer).convert("RGB")
    return np.asarray(image)


@pytest.mark.parametrize("blur,quality", [(0.6, None), (0.8, 85)])
def test_fill_is_the_majority_color_and_the_other_word_is_returned_apart(blur: float, quality: int | None) -> None:
    dec = decompose_candidates(_two_colored_text(blur, quality), top=1)[0]
    layers = [m.rgb.astype(int).tolist() for m in dec.modes]
    assert np.linalg.norm(dec.modes[-1].lab - _lab(BLACK)) < 12, f"塗りは字の多くを占める黒のはず: {layers}"
    words = getattr(dec, "words", None) or []
    assert len(words) == 1 and np.linalg.norm(words[0][0].lab - _lab(RED)) < 12, \
        f"赤い語だけを塗りとは別の色の語として返すはず: {[m.rgb.astype(int).tolist() for m, _ in words]}"
    assert [np.linalg.norm(m.lab - _lab(c)) < 12 for m, c in zip(dec.modes[:-1], (OUTER, INNER))] == [True, True], layers
