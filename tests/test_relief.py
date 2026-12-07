# SPDX-License-Identifier: MIT
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent / "fonts"


def _text_alpha() -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 90)
    mask = Image.new("L", (420, 150), 0)
    ImageDraw.Draw(mask).text((20, 20), "激アツ", font=font, fill=255)
    return np.asarray(mask, np.float32) / 255


def _flat(alpha: np.ndarray, color) -> np.ndarray:
    return np.broadcast_to(np.asarray(color, np.float32), (*alpha.shape, 3)).copy()


def test_bevel_fit_finds_the_light_direction_of_a_shaded_fill() -> None:
    from telopscope import bevel

    alpha = _text_alpha()
    base = _flat(alpha, (0.85, 0.14, 0.12))
    truth = dict(blur=3.0, height=8.0, azimuth=225.0, elevation=45.0, strength=0.6)
    img = bevel.shade(base, alpha, truth)
    got = bevel.fit(img, base, alpha, alpha > 0.95)
    assert got is not None
    assert got["azimuth"] == truth["azimuth"] and got["blur"] == truth["blur"] and got["height"] == truth["height"]
    assert abs(got["strength"] - truth["strength"]) < 0.05


def test_a_chamfered_bevel_lights_the_slope_out_to_its_depth() -> None:
    from telopscope import bevel

    alpha = np.zeros((80, 80), np.float32)
    alpha[10:70, 10:70] = 1
    base = _flat(alpha, (0.5, 0.5, 0.5))
    p = dict(blur=0.5, height=8.0, azimuth=180.0, elevation=45.0, strength=0.6, depth=8.0)
    lit = bevel.shade(base, alpha, p)[40, :, 0] - 0.5
    assert abs(lit[16]) > 0.05, "面取りの斜面（端から 6px）に照りが付かなかった"
    assert abs(lit[40]) < 0.01, "面取りの奥の平らな所に照りが付いた"


def test_bevel_fit_finds_the_depth_of_a_chamfered_bevel() -> None:
    from telopscope import bevel

    alpha = _text_alpha()
    base = _flat(alpha, (0.85, 0.14, 0.12))
    truth = dict(blur=2.1, height=6.0, azimuth=225.0, elevation=45.0, strength=0.6, depth=6.0)
    img = bevel.shade(base, alpha, truth)
    got = bevel.fit(img, base, alpha, alpha > 0.95)
    assert got is not None and got.get("depth") == 6.0 and (got["blur"], got["height"], got["azimuth"]) == (2.1, 6.0, 225.0)
    assert abs(got["strength"] - truth["strength"]) < 0.05


def test_bevel_fit_returns_none_for_a_flat_fill_with_noise() -> None:
    from telopscope import bevel

    alpha = _text_alpha()
    base = _flat(alpha, (0.85, 0.14, 0.12))
    img = np.clip(base + np.random.default_rng(0).normal(0, 0.02, base.shape), 0, 1).astype(np.float32)
    assert bevel.fit(img, base, alpha, alpha > 0.95) is None


def test_inset_fit_finds_a_dark_inner_shadow() -> None:
    from telopscope import inset

    alpha = _text_alpha()
    base = _flat(alpha, (0.97, 0.96, 0.96))
    truth = dict(distance=4.0, angle=60.0, blur=2.0, opacity=0.7, color="#303030")
    img = inset.shade(base, alpha, truth)
    got = inset.fit(img, base, alpha, alpha > 0.95)
    assert got is not None
    assert (got["distance"], got["angle"], got["blur"]) == (4.0, 60.0, 2.0)
    inside = alpha > 0.95
    assert np.sqrt(((inset.shade(base, alpha, got) - img)[inside] ** 2).mean()) < 0.01


def test_inset_fit_rejects_a_shade_lighter_than_the_fill() -> None:
    from telopscope import inset

    alpha = _text_alpha()
    base = _flat(alpha, (0.35, 0.35, 0.4))
    img = inset.shade(base, alpha, dict(distance=4.0, angle=60.0, blur=2.0, opacity=0.7, color="#E0E0E0"))
    assert inset.fit(img, base, alpha, alpha > 0.95) is None


def test_gloss_fit_finds_the_band_and_the_fill_under_it() -> None:
    from telopscope import gloss
    from telopscope.colorfit import grad_map

    alpha = _text_alpha()
    ends = [np.array([0.15, 0.45, 0.95], np.float32), np.array([0.05, 0.2, 0.6], np.float32)]
    under = grad_map(alpha, ends, [0.0, 1.0], 90.0)
    truth = dict(opacity=0.6, bottom=0.45, curve=0.08, soft=gloss.SOFT)
    img = gloss.shade(under, alpha, truth)
    found = gloss.fit(img, _flat(alpha, (0.1, 0.3, 0.8)), alpha, alpha > 0.95)
    assert found is not None
    p, got = found
    assert abs(p["bottom"] - 0.45) <= 0.025 and abs(p["opacity"] - 0.6) <= 0.05 and p["curve"] == 0.08
    assert all(np.abs(g - e).max() < 0.05 for g, e in zip(got, ends))


def test_gloss_fit_searches_on_a_thinned_sample_and_measures_the_pick_on_every_pixel(monkeypatch) -> None:
    from telopscope import gloss
    from telopscope.colorfit import grad_map

    alpha = _text_alpha()
    ends = [np.array([0.15, 0.45, 0.95], np.float32), np.array([0.05, 0.2, 0.6], np.float32)]
    img = gloss.shade(grad_map(alpha, ends, [0.0, 1.0], 90.0), alpha, dict(opacity=0.6, bottom=0.45, curve=0.08, soft=gloss.SOFT))
    sizes = []
    real = gloss._linear_fit
    monkeypatch.setattr(gloss, "SEARCH_PX", 1000)
    monkeypatch.setattr(gloss, "_linear_fit", lambda px, u, s: sizes.append(len(px)) or real(px, u, s))
    p, _ = gloss.fit(img, _flat(alpha, (0.1, 0.3, 0.8)), alpha, alpha > 0.95)
    full = int((alpha > 0.95).sum())
    assert sizes[0] == sizes[-1] == full and max(sizes[1:-1]) < 2000
    assert (p["bottom"], p["curve"]) == (0.45, 0.08)


def test_bevel_fit_searches_on_a_sample_and_measures_the_choice_on_every_pixel(monkeypatch) -> None:
    from telopscope import bevel

    alpha = _text_alpha()
    base = _flat(alpha, (0.85, 0.14, 0.12))
    truth = dict(blur=2.1, height=6.0, azimuth=225.0, elevation=45.0, strength=0.6, depth=6.0)
    img = bevel.shade(base, alpha, truth)
    calls = []
    real = bevel._best
    monkeypatch.setattr(bevel, "SEARCH_PX", 1000)
    monkeypatch.setattr(bevel, "_best", lambda img, base, alpha, ys, xs, shapes: calls.append((len(ys), len(shapes))) or real(img, base, alpha, ys, xs, shapes))
    got = bevel.fit(img, base, alpha, alpha > 0.95)
    full = int((alpha > 0.95).sum())
    assert calls[0][0] < 2000 and calls[0][1] > 1 and calls[-1] == (full, 1)
    assert got is not None and got.get("depth") == 6.0 and (got["blur"], got["height"], got["azimuth"]) == (2.1, 6.0, 225.0)


def test_bevel_fit_of_an_exact_match_does_not_take_the_root_of_a_negative_error() -> None:
    import warnings

    from telopscope import bevel

    alpha = _text_alpha()
    base = _flat(alpha, (0.85, 0.14, 0.12))
    img = bevel.shade(base, alpha, dict(blur=2.1, height=6.0, azimuth=225.0, elevation=45.0, strength=0.6, depth=6.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert bevel.fit(img, base, alpha, alpha > 0.95) is not None
