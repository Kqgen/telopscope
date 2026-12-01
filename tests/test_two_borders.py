# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from telopscope import rim
from telopscope.layers import decompose_candidates, to_lab

FONTS = Path(__file__).resolve().parent / "fonts"
FILL, INNER, OUTER = "#1B1B1B", "#FAFAFA", "#AAB9C2"


def _lab(hex_color: str) -> np.ndarray:
    return to_lab(np.array([[[int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]]], np.uint8))[0, 0]


def _two_borders(text: str = "よかった よかった", size: int = 96, inner: int = 5, outer: int = 15) -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), size)
    width, height = 1000, 190
    rng = np.random.default_rng(4)
    blocks = rng.integers(60, 140, (height // 15 + 1, width // 15 + 1, 3))
    bg = np.repeat(np.repeat(blocks, 15, axis=0), 15, axis=1)[:height, :width].astype(np.uint8)
    bg[..., 2] //= 2
    image = Image.fromarray(bg)
    draw = ImageDraw.Draw(image)
    for stroke, color in ((outer, OUTER), (inner, INNER), (0, FILL)):
        draw.text((30, 30), text, font=font, fill=color, stroke_width=stroke, stroke_fill=color)
    return np.asarray(image)


def _degraded(rgb: np.ndarray, blur: float, quality: int | None) -> np.ndarray:
    image = Image.fromarray(rgb)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    if quality:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        image = Image.open(buffer).convert("RGB")
    return np.asarray(image)


@pytest.mark.parametrize("blur,quality", [(0.0, None), (0.8, None), (1.0, 85)])
def test_two_flat_borders_of_near_colors_stay_two_layers(blur: float, quality: int | None) -> None:
    assert np.linalg.norm(_lab(INNER) - _lab(OUTER)) < 25, "色差 25 未満の 2 本の縁を確かめる試験"
    dec = decompose_candidates(_degraded(_two_borders(), blur, quality), top=1)[0]
    colors = [m.lab for m in dec.modes]
    assert len(colors) == 3, f"外の縁・内の縁・塗りの 3 層のはず: {[m.rgb.astype(int).tolist() for m in dec.modes]}"
    for got, want in zip(colors, (OUTER, INNER, FILL)):
        assert np.linalg.norm(got - _lab(want)) < 10, [m.rgb.astype(int).tolist() for m in dec.modes]


def _disc(inner: int = 6, outer: int = 9) -> tuple[np.ndarray, np.ndarray]:
    size, radius = 260, 60
    yy, xx = np.indices((size, size))
    r = np.hypot(xx - size / 2, yy - size / 2)
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[:] = (40, 25, 10)
    for reach, color in ((radius + inner + outer, OUTER), (radius + inner, INNER), (radius, FILL)):
        rgb[r <= reach] = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(1.0))), r <= radius


def test_inner_border_that_steps_to_a_flat_outer_border_does_not_fade_out() -> None:
    rgb, fill = _disc()
    bare = [(s, 6.0) for s in range(rim.SECTORS)]
    spread = rim.end_spread(to_lab(rgb), fill, _lab(INNER), bare, 60)
    assert spread is not None and spread <= 3.0, f"内の縁の外の端は灰青の縁へ一段で変わるので、ぼけの幅は小さいはず: {spread}"
