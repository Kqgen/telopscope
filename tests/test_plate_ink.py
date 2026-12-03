# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np


def _gold_on_navy():
    from telopscope.layers import LayerDecomposition

    img = np.zeros((80, 200, 3), np.uint8)
    img[:] = (14, 13, 47)
    img[10:70, 20:60] = (244, 211, 119)
    img[36:44, 20:60] = (122, 78, 18)
    img[34:46, 90:180] = (150, 100, 30)
    labels = np.full(img.shape[:2], -1, np.int64)
    labels[10:36, 20:60] = 0
    labels[44:70, 20:60] = 0
    mode = type("Mode", (), {})()
    mode.rgb = np.array([244, 211, 119], np.float32)
    dec = LayerDecomposition(modes=[mode], labels=labels, outside=labels < 0, rejected=[])
    return img, dec


def test_ink_on_a_plate_that_the_layers_left_out_joins_the_fill() -> None:
    from telopscope import pipeline

    img, dec = _gold_on_navy()
    ground = pipeline._plate_ground(img)
    assert ground is not None
    got = pipeline._take_plate_ink(img, dec, ground)
    assert (got.labels[37:43, 22:58] == 0).all(), "塗りの中の暗い帯（グラデの色の急な所）を塗りに入れていない"
    assert (got.labels[36:44, 92:178] == 0).all(), "塗りに接しない画（「一」）を塗りに入れていない"
    assert (got.labels[:8] == -1).all() and (got.labels[:, :15] == -1).all(), "座布団の地まで塗りに入れた"
    assert not got.outside[37:43, 22:58].any()


def test_a_textured_ground_is_not_taken_as_a_plate() -> None:
    from telopscope import pipeline

    img, _ = _gold_on_navy()
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(int) + rng.integers(-60, 60, img.shape), 0, 255).astype(np.uint8)
    assert pipeline._plate_ground(img) is None, "模様のある地を一色の座布団と取った"


def _fonts_by_shape(monkeypatch, icon_iou: float, plain_iou: float) -> dict:
    import dataclasses

    from telopscope import fontmatch, pipeline

    img = np.full((60, 220, 3), 250, np.uint8)
    img[15:45, 60:90] = (21, 106, 225)
    img[15:45, 110:140] = (21, 106, 225)
    img[15:45, 160:190] = (21, 106, 225)
    img[15:45, 10:40] = (168, 180, 240)
    icon = np.zeros(img.shape[:2], bool)
    icon[15:45, 10:40] = True

    def take(img, dec, ground):
        labels = dec.labels.copy()
        labels[icon] = len(dec.modes) - 1
        return dataclasses.replace(dec, labels=labels, outside=dec.outside & ~icon)

    def match(shape, text, **_):
        has_icon = shape[icon].mean() > 0.5
        return [dict(font="icon" if has_icon else "plain", path="x", iou=icon_iou if has_icon else plain_iou)]

    monkeypatch.setattr(pipeline, "_plate_ground", lambda img: np.zeros(3))
    monkeypatch.setattr(pipeline, "_take_plate_ink", take)
    monkeypatch.setattr(fontmatch, "match_fonts", match)
    monkeypatch.setattr(fontmatch, "rerank_by_area", lambda fonts, *a, **k: fonts)
    return pipeline.analyze(img, "あいう", plate_search=False, on_plate=True)


def test_ink_that_makes_the_letters_match_worse_is_not_used_for_fonts(monkeypatch) -> None:
    out = _fonts_by_shape(monkeypatch, icon_iou=0.37, plain_iou=0.95)
    assert out["fonts"][0]["font"] == "plain", "座布団の上のアイコンを字に足して書体を照らした"


def test_ink_that_makes_the_letters_match_better_is_used_for_fonts(monkeypatch) -> None:
    out = _fonts_by_shape(monkeypatch, icon_iou=0.95, plain_iou=0.45)
    assert out["fonts"][0]["font"] == "icon", "色の違う字を塗りに足して照らしていない"
