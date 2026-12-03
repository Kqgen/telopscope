# SPDX-License-Identifier: MIT
from __future__ import annotations

import dataclasses

import numpy as np

TOP, BOTTOM, BAND = 20, 120, slice(64, 76)


def _gold_with_a_dark_band():
    h, w = 140, 360
    img = np.zeros((h, w, 3), np.float32)
    img[:] = np.float32([14, 13, 47])
    u = np.clip((np.arange(h) - TOP) / (BOTTOM - TOP), 0, 1)
    stops = [(0.0, (255, 251, 230)), (0.4, (225, 169, 58)), (0.5, (122, 78, 18)), (0.56, (244, 207, 106)), (1.0, (176, 122, 34))]
    pos = [s for s, _ in stops]
    col = np.stack([np.interp(u, pos, [c[i] for _, c in stops]) for i in range(3)], axis=1)
    letter = np.zeros((h, w), bool)
    for x in (30, 140, 250):
        letter[TOP:BOTTOM, x:x + 18] = True
        letter[TOP:BOTTOM, x + 62:x + 80] = True
        letter[TOP:TOP + 16, x:x + 80] = True
        letter[BOTTOM - 16:BOTTOM, x:x + 80] = True
    img[letter] = col[np.nonzero(letter)[0]]
    return np.clip(img, 0, 255).astype(np.uint8), letter


def _band_left_out():
    from telopscope.layers import decompose_candidates

    img, letter = _gold_with_a_dark_band()
    dec = decompose_candidates(img, top=1)[0]
    band = np.zeros(letter.shape, bool)
    band[BAND] = True
    band &= letter
    labels = dec.labels.copy()
    labels[band] = -1
    return img, dataclasses.replace(dec, labels=labels), band


def _darkest(fill) -> float:
    from telopscope.layers import to_lab

    colors = fill["gradient"]["colors"] if isinstance(fill, dict) else [fill]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors], np.uint8)
    return float(to_lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)[:, 0].min())


def test_the_colors_of_a_band_the_layers_left_out_reach_the_fill_gradient() -> None:
    from telopscope.fit import fit

    img, dec, band = _band_left_out()
    assert _darkest(fit(img, dec).fill) > 45
    assert _darkest(fit(img, dec, tint=band).fill) < 45, "取り残した帯の色をグラデの色に入れていない"


def test_ink_inside_the_letters_is_the_tint_and_an_icon_apart_is_not() -> None:
    from telopscope import pipeline

    img, dec, band = _band_left_out()
    img = img.copy()
    img[50:90, 2:22] = (168, 180, 240)
    labels = dec.labels.copy()
    labels[50:90, 2:22] = -1
    dec = dataclasses.replace(dec, labels=labels)
    tint = pipeline._sandwiched_ink(img, dec, pipeline._plate_ground(img))
    assert tint is not None and tint[band].mean() > 0.8, "字の中の帯を拾っていない"
    assert not tint[50:90, 2:22].any(), "字から離れたアイコンを拾った"
