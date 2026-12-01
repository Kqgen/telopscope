# SPDX-License-Identifier: MIT
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from telopscope import pipeline as analyze_module
from telopscope import embolden
from telopscope import layers as layers_module

FONTS = Path(__file__).resolve().parent / "fonts"
BOLD = FONTS / "BIZUDPGothic-Bold.ttf"


def _glow_letters(width: int, height: int, center_y: int, size: int) -> np.ndarray:
    font = ImageFont.truetype(str(BOLD), size)
    ys, xs = np.mgrid[0:height, 0:width]
    back = np.stack([150 + 50 * xs / width, 110 + 40 * ys / height, 80 + 30 * xs / width], axis=2).astype(np.float32)
    border = Image.new("L", (width, height), 0)
    ImageDraw.Draw(border).text((width // 2, center_y), "経験だ", font=font, fill=255, anchor="mm", stroke_width=7, stroke_fill=255)
    halo = np.asarray(border.filter(ImageFilter.GaussianBlur(10)), np.float32)[..., None] / 255.0 * 0.85
    out = back * (1 - halo) + np.array([60, 170, 255], np.float32) * halo
    ring = np.asarray(border, np.float32)[..., None] / 255.0
    out = out * (1 - ring) + np.array([80, 170, 240], np.float32) * ring
    fill = Image.new("L", (width, height), 0)
    ImageDraw.Draw(fill).text((width // 2, center_y), "経験だ", font=font, fill=255, anchor="mm")
    solid = np.asarray(fill, np.float32)[..., None] / 255.0
    top = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    paint = np.array([255, 255, 255], np.float32) * (1 - top) + np.array([254, 253, 174], np.float32) * top
    return np.ascontiguousarray(np.clip(out * (1 - solid) + paint * solid, 0, 255).astype(np.uint8))


def test_letters_cut_by_the_bottom_edge_report_bottom() -> None:
    assert analyze_module.probe_cut(_glow_letters(900, 260, 170, 200)) == ["bottom"]


def test_letters_inside_the_crop_report_no_cut() -> None:
    assert analyze_module.probe_cut(_glow_letters(900, 300, 150, 200)) == []


def test_fill_running_to_the_edge_is_a_cut_even_when_the_layer_map_stops_short_of_it() -> None:
    picture = _glow_letters(900, 260, 170, 200)
    labels = layers_module.decompose_candidates(picture, top=1)[0].labels.copy()
    labels[-15:] = -1
    assert analyze_module._cut_edges(labels >= 0) == []
    assert analyze_module.cut_sides(picture, labels) == ["bottom"]


def test_enclosed_letters_stay_uncut_when_the_fill_is_followed_to_where_it_stops() -> None:
    picture = _glow_letters(900, 300, 150, 200)
    labels = layers_module.decompose_candidates(picture, top=1)[0].labels
    assert analyze_module.cut_sides(picture, labels) == []


def _vote_map(monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    monkeypatch.setattr(layers_module._STATE, "similar", np.eye(4, dtype=bool))
    lbl = np.full((120, 1200), 2, np.int32)
    big = np.zeros(lbl.shape, bool)
    for index in range(3):
        x = 40 + index * 120
        lbl[37:100, x - 3:x + 63] = np.where(np.arange(x - 3, x + 63) < x + 8, 3, 0)[None, :]
        lbl[40:97, x:x + 60] = 1
        big[40:97, x:x + 60] = True
    bits = np.zeros(lbl.shape, bool)
    for index in range(40):
        x = 420 + index * 18
        bits[10:12, x:x + 2] = True
        lbl[10:12, x:x + 2] = 1
    return big | bits, big, lbl


def test_many_small_white_bits_do_not_outvote_the_big_letters_when_choosing_the_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    fill, big, lbl = _vote_map(monkeypatch)
    grad = np.full(lbl.shape, 20.0, np.float32)
    kept = layers_module._consistent_components(fill, lbl, grad)
    assert kept[big].all()


def test_refit_gives_up_when_thinning_the_observed_fill_would_erase_it() -> None:
    thin = np.zeros((40, 300), np.float32)
    thin[:, ::4] = 1.0
    thin[:, 1::4] = 1.0
    candidate = {"path": str(BOLD), "index": 0, "variation": None, "size": 12, "tracking": 0.0, "iou": 0.0, "scale_x": 1.0}
    assert embolden.refit(candidate, "なんだ", thin) is None


def _hud_picture() -> np.ndarray:
    width, height = 900, 300
    image = Image.fromarray(np.full((height, width, 3), (70, 74, 80), np.uint8))
    draw = ImageDraw.Draw(image)
    small = ImageFont.truetype(str(BOLD), 13)
    rng = np.random.default_rng(5)
    for row in range(6):
        for col in range(7):
            x, y = 640 + col * 36, 20 + row * 44
            draw.rectangle((x - 3, y - 3, x + 31, y + 22), fill=(110, 108, 104))
            draw.text((x, y), "".join(rng.choice(list("ABCDEF0123456789"), 3)), font=small, fill=(250, 250, 250))
    draw.text((330, 160), "なんだ", font=ImageFont.truetype(str(BOLD), 150), fill="#FFFFFF", anchor="mm", stroke_width=14, stroke_fill="#050505")
    return np.asarray(image)


def test_small_white_text_around_big_letters_does_not_stop_the_measurement() -> None:
    result = analyze_module.analyze(_hud_picture(), "なんだ")
    ink = np.asarray(result["_alpha_fill"]) >= 0.5
    ys, xs = np.nonzero(ink)
    assert ys.max() - ys.min() > 100 and xs.max() - xs.min() > 250, (ys.min(), ys.max(), xs.min(), xs.max())
