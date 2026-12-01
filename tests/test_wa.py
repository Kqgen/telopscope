# SPDX-License-Identifier: MIT
"""背景プレート・字の切れ（cut）と光彩の探す幅。合成の画で、範囲いっぱいの板・広い光彩・込み入った背景を確かめる。"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import telopscope
from telopscope import pipeline as analyze_module
from telopscope import fit as fit_module

slow = pytest.mark.skipif(not os.environ.get("TELOPSCOPE_SLOW_TESTS"),
                          reason="1 件に数分かかる。TELOPSCOPE_SLOW_TESTS=1 の時だけ走らせる")
FONTS = Path(__file__).resolve().parent / "fonts"
PLATE_COLOR = "#0F0D2F"


def _lab(color: str) -> np.ndarray:
    rgb = np.array([[[int(color[i:i + 2], 16) for i in (1, 3, 5)]]], np.float32) / 255.0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[0, 0]


def _delta_e(a: str, b: str) -> float:
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def _plate_picture(path: Path) -> tuple[float, float, float, float]:
    width, height = 600, 200
    ys, xs = np.mgrid[0:height, 0:width]
    base = np.stack([150 + 40 * xs / width, 120 + 30 * ys / height, 90 + 0 * xs], axis=2).astype(np.uint8)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 50, 559, 149), fill=PLATE_COLOR)
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 60)
    draw.text((300, 100), "お菓子五銃士", font=font, fill="#FFFFFF", anchor="mm")
    image.save(path)
    return 40 / width, 50 / height, 520 / width, 100 / height


def _pixels(box: tuple[float, float, float, float], size: tuple[int, int], pad: int) -> tuple[int, int, int, int]:
    width, height = size
    x, y, w, h = box
    return (int(x * width) - pad, int(y * height) - pad, int((x + w) * width) + pad, int((y + h) * height) + pad)


def test_a_plate_inside_the_region_is_found_with_its_color(tmp_path: Path) -> None:
    box = _plate_picture(tmp_path / "plate.png")
    style = telopscope.analyze(tmp_path / "plate.png", region=_pixels(box, (600, 200), 12)).to_dict()
    assert style["plate"] is not None and _delta_e(style["plate"]["color"], PLATE_COLOR) < 5


def _glow_picture() -> np.ndarray:
    width, height = 760, 420
    base = np.full((height, width, 3), (40, 44, 52), np.uint8)
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 150)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((width // 2, height // 2), "光彩", font=font, fill=255, anchor="mm", stroke_width=8, stroke_fill=255)
    halo = np.asarray(mask.filter(ImageFilter.GaussianBlur(18)), np.float32)[..., None] / 255.0 * 0.9
    color = np.array([0, 208, 255], np.float32)
    out = base.astype(np.float32) * (1 - halo) + color * halo
    text = Image.new("L", (width, height), 0)
    ImageDraw.Draw(text).text((width // 2, height // 2), "光彩", font=font, fill=255, anchor="mm")
    solid = np.asarray(text, np.float32)[..., None] / 255.0
    out = out * (1 - solid) + np.array([255, 255, 255], np.float32) * solid
    return np.clip(out, 0, 255).astype(np.uint8)


@slow
def test_wide_glow_is_not_set_aside_and_blur_is_found() -> None:
    result = analyze_module.analyze(_glow_picture(), None)
    glow = result["glow"]
    assert glow is not None, result.get("glow_at_limit")
    assert 18 * 0.7 <= glow["blur"] <= 18 * 1.3, glow


def test_cut_edges_lists_the_sides_the_letters_still_touch() -> None:
    mask = np.zeros((100, 200), bool)
    mask[40:60, 50:150] = True
    assert analyze_module._cut_edges(mask) == []
    mask[90:100, 20:180] = True
    assert analyze_module._cut_edges(mask) == ["bottom"]
    mask[:, 0:3] = True
    assert analyze_module._cut_edges(mask) == ["bottom", "left"]


def test_glow_limits_follow_the_letter_height() -> None:
    glow = {"color": "#00D0FF", "spread": 20.0, "blur": 15.0, "opacity": 0.9}
    small = {"glow": glow, "glow_spread_limit": 15.0, "glow_blur_limit": 12.0}
    assert analyze_module._drop_glow_at_limit(small)["glow_at_limit"] == glow
    wide = dict(small, glow_spread_limit=30.0, glow_blur_limit=24.0)
    assert analyze_module._drop_glow_at_limit(wide)["glow"] == glow


def test_shadow_reach_is_unchanged_until_the_glow_limits_exceed_the_old_ones() -> None:
    assert fit_module._shadow_reach([], 30, 15.0, 12.0) == 30
    assert fit_module._shadow_reach([4.0, 6.0], 30, 15.0, 12.0) == 30
    assert fit_module._shadow_reach([2.0], 5, 15.0, 12.0) == 7
    assert fit_module._shadow_reach([], 30, 22.5, 22.5) == 30 + 39


def _busy_background_picture(path: Path) -> tuple[float, float, float, float]:
    width, height = 400, 150
    ys, xs = np.mgrid[0:height, 0:width]
    image = Image.fromarray(np.stack([60 + 30 * xs / width, 70 + 20 * ys / height, 90 + 0 * xs], axis=2).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    palette = [(200, 120, 90), (40, 40, 60), (230, 190, 150), (90, 130, 60), (180, 40, 50), (70, 90, 170), (250, 230, 120)]
    rng = np.random.default_rng(3)
    for x in range(0, width, 32):
        tile = np.asarray(Image.fromarray(rng.integers(0, 255, (14, 10, 3)).astype(np.uint8)).resize((30, 46), Image.BICUBIC))
        tile = (0.55 * tile + 0.45 * np.array(palette[(x // 32) % len(palette)])).astype(np.uint8)
        image.paste(Image.fromarray(tile), (x, 15))
    small = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 10)
    for x in range(0, width, 45):
        draw.rectangle((x, 100, x + 42, 125), fill=palette[(x // 45 + 3) % len(palette)])
        draw.text((x + 3, 107), "Name", font=small, fill=(240, 240, 240))
    draw.rectangle((0, 125, width, 131), fill=(210, 170, 40))
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 36)
    shadow = Image.new("L", (width, height), 0)
    ImageDraw.Draw(shadow).text((203, 75), "俺は参加したよ", font=font, fill=255, anchor="mm")
    dark = np.asarray(image, np.float32) * (1 - np.asarray(shadow.filter(ImageFilter.GaussianBlur(2)), np.float32)[..., None] / 255 * 0.9)
    image = Image.fromarray(dark.astype(np.uint8))
    ImageDraw.Draw(image).text((200, 75), "俺は参加したよ", font=font, fill="#FFFFFF", anchor="mm", stroke_width=3, stroke_fill="#101010")
    image.save(path)
    return 5 / width, 50 / height, 390 / width, 50 / height


def test_busy_background_outside_an_uncut_region_is_not_pulled_in(tmp_path: Path) -> None:
    box = _busy_background_picture(tmp_path / "busy.png")
    row = telopscope.analyze(tmp_path / "busy.png", region=_pixels(box, (400, 150), 0)).to_dict()
    assert row["cut"] == []
    assert _delta_e(row["fill"], "#FFFFFF") < 8, row["fill"]
    assert len(row["borders"]) == 1, row["borders"]
    assert isinstance(row["borders"][0]["color"], str) and _delta_e(row["borders"][0]["color"], "#101010") < 12, row["borders"]
