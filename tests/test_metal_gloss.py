# SPDX-License-Identifier: MIT
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from telopscope import colorfit

FONTS = Path(__file__).resolve().parent / "fonts"
GOLD7 = ((0.0, "#FFFBE6"), (0.18, "#FBE08A"), (0.4, "#E1A93A"), (0.5, "#7A4E12"), (0.54, "#F4CF6A"),
         (0.78, "#FFF0B0"), (1.0, "#B07A22"))
SILVER = ((0.0, "#FFFFFF"), (0.35, "#D5DAE0"), (0.5, "#6E757E"), (0.56, "#E8EBEE"), (1.0, "#99A1AA"))


def _rgb(c: str) -> np.ndarray:
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def _metal_text(stops, angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 120)
    mask = Image.new("L", (800, 220), 0)
    ImageDraw.Draw(mask).text((30, 40), "大勝利確定", font=font, fill=255)
    cov = np.asarray(mask, np.float32) / 255
    u = colorfit.grad_u(cov, angle)
    pos = np.array([p for p, _ in stops])
    cols = np.stack([_rgb(c) for _, c in stops])
    truth = np.stack([np.interp(u, pos, cols[:, k]) for k in range(3)], -1).astype(np.float32)
    img = truth * cov[..., None] + np.array([0.1, 0.1, 0.15], np.float32) * (1 - cov[..., None])
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.6), cov, truth


def _found(stops, angle):
    img, cov, truth = _metal_text(stops, angle)
    found = colorfit.detect_gradient(img, cov, colorfit.core_mask(cov, np.ones(cov.shape, bool)))
    assert found is not None, "金属の光沢がグラデとして当たらない"
    return found, cov, truth


@pytest.mark.parametrize("stops, angle", [(GOLD7, 60.0), (GOLD7, 105.0), (SILVER, 60.0)])
def test_the_angle_of_a_metal_band_that_turns_dark_midway_is_found(stops, angle) -> None:
    (_, _, got), _, _ = _found(stops, angle)
    assert abs((got - angle + 90) % 180 - 90) <= 3, f"光沢の帯の向きが {got:.1f}° になった（正しくは {angle}°）"


def test_a_gold_band_keeps_its_dark_horizon_and_both_highlights() -> None:
    import cv2

    (colors, stops, angle), cov, truth = _found(GOLD7, 90.0)
    rebuilt = colorfit.grad_map(cov, colors, stops, angle)
    lab = lambda x: cv2.cvtColor(np.asarray(x, np.float32), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(lab(rebuilt) - lab(truth), axis=-1)[cov > 0.99]
    assert len(stops) >= 6, f"色の点が {len(stops)} つで、地平線の暗い線と上下の照りを描き分けられない"
    assert de.mean() < 3 and np.percentile(de, 95) < 8, f"描き直した光沢の色が ΔE 平均 {de.mean():.1f} ずれる"


def test_a_plain_two_color_gradient_is_not_split_into_more_stops() -> None:
    (colors, stops, angle), _, _ = _found(((0.0, "#FFE14D"), (1.0, "#F2601C")), 90.0)
    assert len(stops) == 2 and abs(angle - 90) <= 3


def _strokes_in_a_border(lone_rows: tuple[int, int], lone_cols: tuple[int, int] = (20, 50)) -> tuple[np.ndarray, np.ndarray]:
    lbl = np.zeros((60, 130), np.int64)
    lbl[10:50, 60:90] = 1
    lbl[14:30, 64:86] = 3
    lbl[30:46, 64:86] = 2
    lbl[lone_rows[0] - 4:lone_rows[1] + 4, lone_cols[0] - 4:lone_cols[1] + 4] = 1
    lbl[lone_rows[0]:lone_rows[1], lone_cols[0]:lone_cols[1]] = 3
    fill = np.zeros(lbl.shape, bool)
    fill[14:46, 64:86] = True
    return lbl, fill


@pytest.mark.parametrize("lone_rows, is_word", [((14, 30), False), ((30, 46), True)])
def test_a_stroke_in_the_bright_band_of_a_chrome_fill_is_not_a_word_of_its_own(monkeypatch, lone_rows, is_word) -> None:
    from scipy import ndimage as ndi

    from telopscope import layers

    monkeypatch.setattr(layers._STATE, "similar", np.eye(4, dtype=bool), raising=False)
    lbl, fill = _strokes_in_a_border(lone_rows)
    words, joined = layers._word_fills(2, fill, [[1, 0, 4]], lbl, lbl >= 1, ndi.distance_transform_edt(~fill))
    lone = np.zeros(lbl.shape, bool)
    lone[lone_rows[0]:lone_rows[1], 20:50] = True
    if is_word:
        assert [j for j, _ in words] == [3] and not joined.any(), "塗りの同じ高さに無い色の画は、別の色の語のまま"
    else:
        assert not words, "塗りの明るい帯と同じ高さで同じ色の画を、別の色の語と取った"
        assert (joined & lone).sum() >= 0.9 * lone.sum(), "帯の中の画は塗りの一部として足す"


def test_a_dark_end_caught_from_the_background_is_cut_off_a_gold_border() -> None:
    h = _rgb
    caught = ([h(c) for c in ("#3C341F", "#423833", "#FDEDA2", "#F1D27F", "#DCA235", "#8E5D14", "#FFFC7F")],
              [0.0, 0.11, 0.14, 0.24, 0.43, 0.53, 1.0], 90.0)
    cols, stops, _ = colorfit.trim_stray_ends(caught)
    assert stops == [0.14, 0.24, 0.43, 0.53, 1.0], "上端で背景の暗い色に当たった 2 点を切り、明るい金から始める"
    assert np.allclose(cols[0], h("#FDEDA2"))
    u = np.array([0.0, 0.07, 0.14, 0.5, 1.0])
    painted = colorfit.stop_basis(u, stops) @ np.stack(cols)
    assert np.allclose(painted[:3], h("#FDEDA2"), atol=1e-6), "切った端の外は SVG と同じく端の色で埋める"


def test_a_gold_border_keeps_its_gradient_when_a_thin_layer_next_to_it_is_dropped() -> None:
    from telopscope import fit

    layer_colors = [np.array([1.0, 0.8, 0.2]), np.array([0.73, 0.62, 0.3]), np.array([0.33, 0.0, 0.0])]
    gold = {"gradient": {"colors": ["#FDEDA2", "#8E5D14", "#F2C75A"], "angle": 90.0, "stops": [0.0, 0.5, 1.0]}}
    specs = ["#FFCA2F", gold, "#550000"]
    kept_w, kept_c, kept_o = fit.drop_thin_layers([0.0, 8.99, 0.18], layer_colors, [None] * 3, np.ones(3), np.zeros(3))
    borders = fit.merge_same_color(kept_w, kept_c, offsets=kept_o)
    fit.attach_border_specs(borders, kept_c, layer_colors, specs)
    assert [b["color"] for b in borders] == [gold], "幅 0 の層を除いた後も、残った縁に金のグラデを付ける"


def test_a_gold_border_split_in_two_layers_keeps_the_gradient_of_the_wider_one_when_merged() -> None:
    from telopscope import fit

    layer_colors = [np.array([0.1, 0.04, 0.0]), np.array([0.85, 0.66, 0.3]), np.array([0.87, 0.7, 0.33]),
                    np.array([0.9, 0.07, 0.1])]
    gold = {"gradient": {"colors": ["#FDEEA6", "#D9A036", "#8B5C14", "#EFC65A"], "angle": 90.0,
                         "stops": [0.0, 0.42, 0.54, 1.0]}}
    rim = {"gradient": {"colors": ["#FFF093", "#E09F41", "#F1B256"], "angle": 90.0, "stops": [0.0, 0.5, 1.0]}}
    specs = ["#1B0A00", gold, rim, "#E4121B"]
    kept_w, kept_c, kept_o = fit.drop_thin_layers([5.9, 6.5, 2.5], layer_colors[:3], [None] * 3, layer_colors[3],
                                                  np.zeros(3))
    borders = fit.border_records(kept_w, kept_c, kept_o, layer_colors[:3], specs[:3])
    assert [b["color"] for b in borders] == ["#1B0A00", gold], "同じ金の 2 層を 1 本の縁にまとめても、幅の広い層の金のグラデを付ける"
    assert [b["width"] for b in borders] == [5.9, 9.0]


def test_a_small_speck_of_the_bright_band_color_is_not_added_to_the_fill(monkeypatch) -> None:
    from scipy import ndimage as ndi

    from telopscope import layers

    monkeypatch.setattr(layers._STATE, "similar", np.eye(4, dtype=bool), raising=False)
    lbl, fill = _strokes_in_a_border((18, 23), (30, 34))
    words, joined = layers._word_fills(2, fill, [[1, 0, 4]], lbl, lbl >= 1, ndi.distance_transform_edt(~fill))
    assert not words and not joined.any(), "語にならない小さな粒は、塗りと同じ高さに同じ色があっても塗りに足さない"
