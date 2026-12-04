# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ndi

from telopscope import pipeline as analyze_module
from telopscope import effects
from telopscope import fit as fit_module

slow = pytest.mark.skipif(not os.environ.get("TELOPSCOPE_SLOW_TESTS"),
                          reason="1 件に 0.5〜2 分かかる。TELOPSCOPE_SLOW_TESTS=1 の時だけ走らせる")
FONTS = Path(__file__).resolve().parent / "fonts"
W, H = 900, 360
RMSE_LOW = 21.0


def test_pinned_lists_values_stuck_at_a_search_edge() -> None:
    bounds = [(-6.0, 2.0), (6.0, 14.0), (None, 8.0)]
    assert fit_module._pinned([-6.015, 6.015, 7.985], bounds) == [0, 1, 2]
    assert fit_module._pinned([-1.0, 9.0, 2.0], bounds) == []
    assert fit_module._pinned([1.97, 13.96, 7.9], bounds) == [0, 1]
    assert fit_module._pinned([-3.0, 9.0, 0.0], bounds) == []


def _cand(kind: str, loss: float, gain: float, params: int, directional: bool = True, pinned: bool = False, shift: float = 1.0,
          contrast: float = 100.0, reach: float = 10.0) -> dict:
    return dict(kind=kind, loss=loss, gain=gain, params=params, directional=directional, pinned=pinned, shift=shift, contrast=contrast,
                reach=reach)


def test_choose_effect_takes_the_glow_the_old_order_gave_to_a_shadow() -> None:
    cyan_glow = [_cand("shadow", 0.01419, 0.287, 4, directional=False), _cand("glow", 0.01335, 0.41, 6, directional=True)]
    assert effects.choose_effect(cyan_glow)["kind"] == "glow"
    cyan_sub = [_cand("extrude", 0.01344, 0.81, 8), _cand("glow", 0.00422, 0.92, 6)]
    assert effects.choose_effect(cyan_sub)["kind"] == "glow"


def test_choose_effect_never_takes_an_effect_stuck_at_the_search_edge() -> None:
    cands = [_cand("shadow", 0.001, 0.9, 4, pinned=True), _cand("glow", 0.01, 0.5, 6)]
    assert effects.choose_effect(cands)["kind"] == "glow"
    assert effects.choose_effect([_cand("shadow", 0.001, 0.9, 4, pinned=True)]) is None


def test_choose_effect_needs_the_gain() -> None:
    assert effects.choose_effect([_cand("glow", 0.01, 0.1, 6)]) is None


def test_choose_effect_decides_a_near_tie_by_direction_then_by_parameter_count() -> None:
    shadow_wins = [_cand("shadow", 0.0100, 0.5, 4, directional=True), _cand("glow", 0.0098, 0.5, 6, directional=False)]
    assert effects.choose_effect(shadow_wins)["kind"] == "shadow"
    glow_wins = [_cand("shadow", 0.0100, 0.5, 4, directional=False), _cand("glow", 0.0099, 0.5, 6, directional=True)]
    assert effects.choose_effect(glow_wins)["kind"] == "glow"
    neither = [_cand("extrude", 0.0100, 0.5, 8, directional=False), _cand("shadow", 0.0102, 0.5, 4, directional=False)]
    assert effects.choose_effect(neither)["kind"] == "shadow"
    far = [_cand("shadow", 0.0100, 0.5, 4, directional=True), _cand("glow", 0.0080, 0.5, 6, directional=False)]
    assert effects.choose_effect(far)["kind"] == "glow"


def test_choose_effect_leaves_out_of_a_near_tie_a_glow_that_explains_its_own_ring_far_less_than_the_shadow() -> None:
    glow_on_background = [_cand("shadow", 0.00768, 0.66, 4, directional=False, shift=0.591, contrast=19.9),
               _cand("shadow", 0.00769, 0.70, 4, directional=False, shift=0.613, contrast=21.0),
               _cand("extrude", 0.00794, 0.72, 8, directional=False, shift=0.0),
               _cand("glow", 0.00752, 0.32, 6, directional=True, shift=0.0701, contrast=9.7)]
    chosen = effects.choose_effect(glow_on_background)
    assert chosen["kind"] == "shadow" and chosen["loss"] == 0.00768
    real_glow = [_cand("shadow", 0.00955, 0.59, 4, directional=False), _cand("glow", 0.00920, 0.62, 6, directional=True)]
    assert effects.choose_effect(real_glow)["kind"] == "glow"
    half = [_cand("shadow", 0.00768, 0.70, 4, directional=False), _cand("glow", 0.00752, 0.36, 6, directional=True)]
    assert effects.choose_effect(half)["kind"] == "glow"


def test_common_shift_is_the_share_of_the_difference_that_is_one_shared_color_change() -> None:
    one_way = np.tile([0.2, -0.1, 0.05], (40, 1))
    assert effects.common_shift(one_way) == pytest.approx(1.0)
    assert effects.common_shift(np.concatenate([one_way, -one_way])) == pytest.approx(0.0, abs=1e-12)
    assert effects.common_shift(np.concatenate([one_way, np.zeros((40, 3))])) == pytest.approx(0.5)
    assert effects.common_shift(np.zeros((0, 3))) == 0.0
    assert effects.common_shift(np.zeros((5, 3))) == 0.0


def test_sector_contrast_is_the_typical_color_step_from_an_effect_to_what_lies_just_past_it() -> None:
    lab = np.zeros((40, 80, 3), np.float32)
    sectors = np.zeros((40, 80), int)
    sectors[:, 40:] = 1
    core = np.zeros((40, 80), bool)
    core[5:15] = True
    beyond = np.zeros((40, 80), bool)
    beyond[20:30] = True
    lab[5:15, :40, 0] = 30
    assert effects.sector_contrast(lab, core, beyond, sectors) == pytest.approx(15.0)
    lab[5:15, 40:, 0] = 30
    assert effects.sector_contrast(lab, core, beyond, sectors) == pytest.approx(30.0)
    assert effects.sector_contrast(lab, core, np.zeros((40, 80), bool), sectors) == float("inf")


def test_choose_effect_leaves_out_what_only_covers_the_pattern_around_the_letters() -> None:
    purple = [_cand("shadow", 0.01434, 0.28, 7, shift=0.007, contrast=13.3), _cand("extrude", 0.01532, 0.28, 8, shift=0.008, contrast=9.8),
              _cand("glow", 0.01494, 0.21, 6, directional=False, shift=0.002, contrast=2.5)]
    darkred = [_cand("shadow", 0.01877, 0.24, 7, shift=0.001, contrast=11.0), _cand("extrude", 0.01989, 0.17, 8, shift=0.001, contrast=13.8),
               _cand("glow", 0.01957, 0.14, 6, directional=False, shift=0.003, contrast=9.0)]
    host = [_cand("shadow", 0.02100, 0.35, 7, shift=0.005, contrast=9.7), _cand("extrude", 0.02113, 0.37, 8, shift=0.005, contrast=9.0),
            _cand("glow", 0.02268, 0.20, 6, directional=False, shift=0.003, contrast=5.6)]
    for pool in (purple, darkred, host):
        assert effects.choose_effect(pool) is None


def test_choose_effect_leaves_out_what_looks_the_same_as_the_background_just_past_it() -> None:
    busy_below = [_cand("extrude", 0.00261, 0.37, 8, shift=0.286, contrast=1.4), _cand("glow", 0.00227, 0.46, 6, directional=False, shift=0.122, contrast=0.4)]
    assert effects.choose_effect(busy_below) is None


def test_choose_effect_keeps_an_effect_that_shifts_the_colors_one_way_and_stands_out() -> None:
    shadow_on_split = [_cand("shadow", 0.05466, 0.70, 4, shift=0.793, contrast=16.6), _cand("extrude", 0.05450, 0.88, 8, shift=0.831, contrast=20.2)]
    assert effects.choose_effect(shadow_on_split)["kind"] == "shadow"


def test_choose_effect_leaves_out_what_stays_within_the_border_fit_tolerance() -> None:
    note_card = [_cand("shadow", 0.0100, 0.46, 7, shift=0.554, contrast=18.7, reach=1.0)]
    assert effects.choose_effect(note_card) is None
    assert effects.choose_effect([_cand("glow", 0.0100, 0.5, 6, reach=4.0)])["kind"] == "glow"


def test_core_reach_is_how_far_past_the_border_the_dense_part_of_an_effect_lies() -> None:
    inside = np.zeros((40, 40), bool)
    inside[10:30, 10:30] = True
    dist = ndi.distance_transform_edt(~inside)
    ring1 = ndi.binary_dilation(inside) & ~inside
    assert effects.core_reach(dist, ring1) == pytest.approx(1.0)
    ring5 = ndi.binary_dilation(inside, iterations=5) & ~inside
    assert effects.core_reach(dist, ring5) > 4.0
    assert effects.core_reach(dist, np.zeros_like(inside)) == 0.0


def test_sector_index_splits_the_ring_around_the_letters_into_eight_directions() -> None:
    inside = np.zeros((41, 41), bool)
    inside[20, 20] = True
    sectors = effects.sector_index(inside)
    assert [int(sectors[20, 20 + 10]), int(sectors[20 + 10, 20]), int(sectors[20, 20 - 10]), int(sectors[20 - 10, 20])] == [0, 2, 4, 6]
    assert int(sectors[20 + 8, 20 + 8]) == 1 and int(sectors[20 - 8, 20 - 8]) == 5


def test_ring_asymmetry_tells_a_one_sided_shadow_from_an_all_round_glow() -> None:
    blue_yellow = [245.6, 314.6, 327.7, 302.6, 159.0, 119.1, 93.1, 124.8]
    dark_corner = [42.9, 59.9, 37.5, 19.6, 7.0, 2.4, 1.5, 6.3]
    cyan_glow = [40.8, 42.0, 53.9, 40.4, 64.8, 40.8, 46.1, 48.7]
    glow_neighbors = [121.8, 53.8, 74.2, 63.2, 100.3, 91.9, 110.9, 81.2]
    for one_sided in (blue_yellow, dark_corner):
        assert effects.ring_asymmetry(one_sided) >= effects.ONE_SIDED
    for all_round in (cyan_glow, glow_neighbors):
        assert effects.ring_asymmetry(all_round) < effects.ONE_SIDED
    assert effects.ring_asymmetry([None] * 8) == 1.0
    assert effects.ring_asymmetry([5.0] * 8) == 1.0


def test_a_layer_thinner_than_the_fit_floor_is_dropped_whatever_its_color() -> None:
    fill = np.array([1.0, 1.0, 1.0])
    outside = np.array([0.42, 0.5, 0.4])
    odd = np.array([0.10, 0.80, 0.10])
    widths, colors = fit_module.drop_thin_mixtures([0.3], [odd], fill, outside)
    assert widths == [] and colors == []
    widths, colors = fit_module.drop_thin_mixtures([6.0], [odd], fill, outside)
    assert widths == [6.0]


def test_a_sub_pixel_layer_between_the_fill_and_a_border_is_dropped_as_a_blurred_mixture() -> None:
    fill = np.array([0x22, 0x93, 0xEB]) / 255.0
    white = np.array([0xFC, 0xFE, 0xFF]) / 255.0
    dark_blue = np.array([0x00, 0x65, 0xA9]) / 255.0
    widths, colors = fit_module.drop_thin_mixtures([7.0, 0.51], [white, dark_blue], fill, white)
    assert len(widths) == 1 and abs(sum(widths) - 7.51) < 1e-6 and colors[0] is white
    widths, colors = fit_module.drop_thin_mixtures([7.0, 1.6], [white, dark_blue], fill, white)
    assert len(widths) == 2
    widths, colors = fit_module.drop_thin_mixtures([0.51], [dark_blue], fill, white)
    assert len(widths) == 1


def test_a_one_and_a_half_pixel_layer_between_the_fill_and_a_border_is_dropped_as_a_blurred_mixture() -> None:
    def rgb(code: int) -> np.ndarray:
        return np.array([code >> 16, (code >> 8) & 255, code & 255]) / 255.0

    widths, colors = fit_module.drop_thin_mixtures(
        [7.71, 6.42, 1.5], [rgb(0xB5353B), rgb(0xFFFBF8), rgb(0xCB6367)], rgb(0xE8131A), rgb(0x808080))
    assert len(widths) == 2 and abs(widths[0] - 7.71) < 1e-6 and abs(widths[1] - 7.92) < 1e-6


def _mask(text: str, size: int, stroke: int, dx: int = 0, dy: int = 0) -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), size)
    image = Image.new("L", (W, H), 0)
    ImageDraw.Draw(image).text((W // 2 + dx, H // 2 + dy), text, font=font, fill=255, anchor="mm", stroke_width=stroke, stroke_fill=255)
    return np.asarray(image, np.float32)[..., None] / 255.0


def _over(out: np.ndarray, alpha: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    return out * (1 - alpha) + np.asarray(color, np.float32) * alpha


def _split_background(top: tuple, bottom: tuple, split: float = 0.55) -> np.ndarray:
    bg = np.zeros((H, W, 3), np.float32)
    cut = int(H * split)
    bg[:cut] = top
    bg[cut:] = bottom
    return np.clip(bg + np.random.default_rng(3).normal(0, 3, bg.shape), 0, 255)


def _halo(text: str, size: int, stroke: int, sigma: float) -> np.ndarray:
    mask = _mask(text, size, stroke)
    blurred = Image.fromarray((mask[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(blurred, np.float32)[..., None] / 255.0


def _glow_text(out: np.ndarray, text: str, size: int, stroke: int, halo_stroke: int, sigma: float, strength: float, glow: tuple, rim: tuple, fill: tuple) -> np.ndarray:
    out = _over(out, np.clip(_halo(text, size, halo_stroke, sigma) * strength, 0, 1), glow)
    out = _over(out, _mask(text, size, stroke), rim)
    return _over(out, _mask(text, size, 0), fill)


def glow_neighbors() -> np.ndarray:
    out = _split_background((30, 30, 34), (36, 32, 28))
    out = _over(out, _mask("ほかの行の字です", 110, 5, 0, -150), (245, 253, 255))
    out = _over(out, _mask("ほかの行の字です", 110, 0, 0, -150), (34, 147, 233))
    out[:, :70] = (240, 240, 235)
    return _glow_text(out, "卵黄を使った", 110, 5, 8, 6, 1.4, (34, 147, 233), (245, 253, 255), (34, 147, 233))


def glow_diag() -> np.ndarray:
    yy, xx = np.indices((H, W))
    out = np.zeros((H, W, 3), np.float32) + (40, 40, 52)
    out[(yy - 0.35 * xx) > 40] = (205, 185, 150)
    out = np.clip(out + np.random.default_rng(4).normal(0, 3, out.shape), 0, 255)
    return _glow_text(out, "経験だよ", 150, 7, 11, 7, 0.95, (90, 170, 240), (86, 172, 235), (255, 252, 210))


def glow_split() -> np.ndarray:
    return _glow_text(_split_background((40, 40, 52), (200, 190, 150)), "経験だよ", 150, 7, 11, 7, 0.95, (90, 170, 240), (86, 172, 235), (255, 252, 210))


def glow_same_as_fill() -> np.ndarray:
    return _glow_text(_split_background((30, 30, 34), (36, 32, 28)), "卵黄を使った", 110, 5, 8, 6, 1.4, (34, 147, 233), (245, 253, 255), (34, 147, 233))


def three_layers_stripe() -> np.ndarray:
    out = np.zeros((H, W, 3), np.float32) + (95, 105, 115)
    yy, xx = np.indices((H, W))
    out[(xx - 0.8 * yy > 80) & (xx - 0.8 * yy < 170)] = (235, 238, 240)
    out[yy < 60] = (60, 70, 70)
    out = np.clip(out + np.random.default_rng(5).normal(0, 4, out.shape), 0, 255)
    for stroke, color in ((22, (0, 0, 2)), (15, (82, 163, 225)), (7, (0, 0, 0)), (0, (255, 254, 255))):
        out = _over(out, _mask("それは言い", 120, stroke), color)
    return out


def outline_hard_shadow() -> np.ndarray:
    out = _split_background((56, 51, 49), (27, 28, 28), split=0.62)
    out = _over(out, _mask("俺はみんなと", 110, 2, 5, 5), (25, 25, 26))
    out = _over(out, _mask("俺はみんなと", 110, 2), (12, 12, 13))
    return _over(out, _mask("俺はみんなと", 110, 0), (255, 255, 255))


ROW = ((16, (255, 254, 255)), (8, (1, 0, 0)), (0, (176, 154, 237)))
ROW_WIDTHS = [8.0, 8.0]
ROW_TEXT = "まぁでもちょっと"


def _row(out: np.ndarray, text: str, dy: int) -> np.ndarray:
    for stroke, color in ROW:
        out = _over(out, _mask(text, 100, stroke, 0, dy), color)
    return out


def _soft(mask: np.ndarray, sigma: float) -> np.ndarray:
    blurred = Image.fromarray((mask[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(blurred, np.float32)[..., None] / 255.0


def busy_below() -> np.ndarray:
    out = _split_background((39, 27, 24), (62, 44, 38), split=0.5)
    yy, xx = np.indices((H, W))
    out[((xx - 330) ** 2 + (yy - 215) ** 2) < 70 ** 2] = (150, 120, 95)
    out[((xx - 640) ** 2 / 4 + (yy - 230) ** 2) < 45 ** 2] = (200, 190, 185)
    out = _row(out, "こんばんはです", 75)
    return _row(out, ROW_TEXT, -70)[: H // 2 + 12]


def next_row_below() -> np.ndarray:
    out = np.clip(np.zeros((H, W, 3), np.float32) + (88, 104, 118) + np.random.default_rng(6).normal(0, 3, (H, W, 3)), 0, 255)
    out = _row(out, "こんばんはです", 62)
    return _row(out, ROW_TEXT, -70)[: H // 2 + 50]


def plain_on_split() -> np.ndarray:
    return _row(_split_background((39, 27, 24), (150, 120, 95), split=0.42), ROW_TEXT, -20)


def shadow_on_split() -> np.ndarray:
    out = _split_background((39, 27, 24), (150, 120, 95), split=0.42)
    out = _over(out, _soft(_mask(ROW_TEXT, 100, 16, 6, 6 - 20), 3.0) * 0.6, (0, 0, 0))
    return _row(out, ROW_TEXT, -20)


def outer_border_one_px_wider() -> np.ndarray:
    out = _split_background((39, 27, 24), (150, 120, 95), split=0.42)
    for stroke, color in ((ROW[0][0] + 1, ROW[0][1]),) + ROW[1:]:
        out = _over(out, _mask(ROW_TEXT, 100, stroke, 0, -20), color)
    return out


def _analyze(picture: np.ndarray) -> dict:
    return analyze_module.analyze(np.clip(picture, 0, 255).astype(np.uint8), None)


def _row_candidates(picture: np.ndarray, effects_to_try: dict) -> list[dict]:
    from scipy import ndimage as ndi

    from telopscope.layers import decompose_candidates

    picture = np.clip(picture, 0, 255).astype(np.uint8)
    m = fit_module.Model(picture, decompose_candidates(picture, top=1)[0])
    widths = ROW_WIDTHS if m.n_borders == len(ROW_WIDTHS) else m.init_widths()
    m.use(False)
    m.refit_colors(widths, None)
    reach = fit_module._shadow_reach(widths, 30, m.glow_spread_limit, m.glow_blur_limit)
    m.use(True, ndi.binary_dilation(m.dec.labels >= 0, iterations=reach))
    unexplained = m.img - m.render(widths)[0]
    pool = []
    for kind, effect in effects_to_try.items():
        gain = fit_module._local_gain(m, widths, effect, fit_module._effect_region(m, widths, effect))
        shift, contrast, reach = fit_module.effect_evidence(m, widths, effect, unexplained)
        pool.append(_cand(kind, m.loss(widths, effect), gain, len(effect if kind == "shadow" else effect["p"]), shift=shift, contrast=contrast,
                          reach=reach))
    return pool


def test_pattern_below_a_row_passes_the_gain_line_but_is_not_taken_as_an_effect() -> None:
    pool = _row_candidates(busy_below(), {
        "glow": {"kind": "glow", "p": [7.08, 13.54, 1.0, 0.149, 0.103, 0.091]},
        "extrude": {"kind": "extrude", "p": [88.5, 20.6, 0.166, 0.120, 0.106, 0.251, 0.181, 0.152]},
    })
    assert all(c["gain"] >= effects.MIN_GAIN for c in pool), pool
    assert all(c["contrast"] < effects.MIN_CONTRAST for c in pool), pool
    assert effects.choose_effect(pool) is None


NEXT_ROW_EFFECTS = {
    "glow": {"kind": "glow", "p": [19.54, 2.09, 1.0, 0.364, 0.423, 0.477]},
    "extrude": {"kind": "extrude", "p": [83.8, 22.5, 0.318, 0.382, 0.438, 0.453, 0.504, 0.553]},
}


def test_the_next_row_below_passes_the_gain_line_but_is_not_taken_as_an_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fit_module, "neighbor_telop", lambda img, dec: np.zeros(dec.labels.shape, bool))
    pool = _row_candidates(next_row_below(), NEXT_ROW_EFFECTS)
    assert all(c["gain"] >= effects.MIN_GAIN for c in pool), pool
    assert all(c["contrast"] < effects.MIN_CONTRAST for c in pool), pool
    assert effects.choose_effect(pool) is None


def test_the_next_row_below_cut_at_the_edge_gives_no_gain_once_it_is_left_out() -> None:
    pool = _row_candidates(next_row_below(), NEXT_ROW_EFFECTS)
    assert all(c["gain"] < effects.MIN_GAIN for c in pool), pool
    assert effects.choose_effect(pool) is None


def test_a_real_shadow_on_a_two_color_background_is_still_taken() -> None:
    pool = _row_candidates(shadow_on_split(), {"shadow": [6.0, 6.0, 3.0, 0.6, 0.0, 0.0, 0.0]})
    assert pool[0]["shift"] >= effects.MIN_SHIFT and pool[0]["contrast"] >= effects.MIN_CONTRAST, pool
    assert pool[0]["reach"] > effects.MIN_REACH, pool
    assert effects.choose_effect(pool)["kind"] == "shadow"


def test_a_one_pixel_rim_the_border_fit_missed_is_not_taken_as_a_shadow() -> None:
    pool = _row_candidates(outer_border_one_px_wider(), {"shadow": [0.3, -1.0, 0.0, 0.44, 1.0, 1.0, 1.0]})
    c = pool[0]
    assert c["gain"] >= effects.MIN_GAIN and c["shift"] >= effects.MIN_SHIFT and c["contrast"] >= effects.MIN_CONTRAST, pool
    assert c["reach"] <= effects.MIN_REACH, pool
    assert effects.choose_effect(pool, min_reach=0.0)["kind"] == "shadow"
    assert effects.choose_effect(pool) is None


@slow
@pytest.mark.parametrize("maker", [busy_below, next_row_below], ids=["busy_below", "next_row_below"])
def test_pattern_below_a_row_gives_no_shadow_glow_or_extrude(maker) -> None:
    result = _analyze(maker())
    assert result["shadow"] is None and result["glow"] is None and result["extrude"] is None, result


@slow
def test_shadow_on_a_two_color_background_is_read_and_a_row_without_one_has_none() -> None:
    result = _analyze(shadow_on_split())
    shadow = result["shadow"]
    assert shadow is not None, result
    assert abs(shadow["dx"] - 6) <= 1.5 and abs(shadow["dy"] - 6) <= 1.5, shadow
    assert result["glow"] is None and result["extrude"] is None, result
    plain = _analyze(plain_on_split())
    assert plain["shadow"] is None and plain["glow"] is None and plain["extrude"] is None, plain


def _glow_reach(result: dict) -> float:
    return result["glow"]["spread"] + result["glow"]["blur"]


@slow
@pytest.mark.parametrize("maker, made", [(glow_neighbors, 3 + 6), (glow_diag, 4 + 7)], ids=["glow_neighbors", "glow_diag"])
def test_glow_on_a_busy_background_is_not_read_as_a_shadow(maker, made: float) -> None:
    result = _analyze(maker())
    assert result["glow"] is not None, result
    assert made * 0.6 <= _glow_reach(result) <= made * 1.4 or result["rmse"] > RMSE_LOW, (result["glow"], result["rmse"])
    assert result["shadow"] is None and result["extrude"] is None, result


@slow
def test_the_reported_error_of_a_glow_result_is_measured_with_the_glow_drawn() -> None:
    result = _analyze(glow_neighbors())
    assert result["glow"] is not None, result
    assert result["rmse"] < result["rmse_no_shadow"], (result["rmse"], result["rmse_no_shadow"])


@slow
@pytest.mark.parametrize("maker, made", [(glow_split, 4 + 7), (glow_same_as_fill, 3 + 6)], ids=["glow_split", "glow_same_as_fill"])
def test_glow_stays_a_glow_where_the_background_changes_or_matches_the_fill(maker, made: float) -> None:
    result = _analyze(maker())
    assert result["glow"] is not None, result
    assert made * 0.6 <= _glow_reach(result) <= made * 1.4, result["glow"]
    assert result["shadow"] is None and result["extrude"] is None, result


@slow
def test_three_layers_on_a_striped_background_have_no_effect() -> None:
    result = _analyze(three_layers_stripe())
    widths = [b["width"] for b in result["borders"]]
    assert len(widths) == 3 and all(abs(w - 7.5) <= 1.5 for w in widths), widths
    assert result["shadow"] is None and result["extrude"] is None and result["glow"] is None, result


@slow
def test_thin_border_and_a_same_color_hard_shadow_are_read_as_a_border_and_a_shadow() -> None:
    from telopscope.layers import to_lab

    result = _analyze(outline_hard_shadow())
    assert len(result["borders"]) == 1, result
    color = np.array([int(result["borders"][0]["color"][i:i + 2], 16) for i in (1, 3, 5)], np.uint8).reshape(1, 1, 3)
    assert float(to_lab(color)[0, 0, 0]) < 25, result["borders"]
    assert abs(result["borders"][0]["width"] - 2) <= 1, result["borders"]
    shadow = result["shadow"]
    assert shadow is not None, result
    assert abs(shadow["dx"] - 5) <= 1.5 and abs(shadow["dy"] - 5) <= 1.5 and shadow["blur"] <= 2, shadow
    assert result["glow"] is None and result["extrude"] is None, result


def hard_shadow_on_wood() -> np.ndarray:
    yy, xx = np.indices((H, W))
    grain = 0.5 + 0.5 * np.sin((xx * 0.9 + yy * 2.4) / 9.0 + 2.0 * np.sin(xx / 57.0))
    out = np.stack([110 + 40 * grain, 78 + 30 * grain, 52 + 20 * grain], -1).astype(np.float32)
    out = np.clip(out + np.random.default_rng(7).normal(0, 4, out.shape), 0, 255)
    out = _over(out, _mask("マジでいらない", 100, 15, 0, 9) * 0.65, (0, 0, 0))
    out = _over(out, _mask("マジでいらない", 100, 15), (110, 185, 250))
    out = _over(out, _mask("マジでいらない", 100, 8), (250, 252, 254))
    return _over(out, _mask("マジでいらない", 100, 0), (26, 25, 25))


@slow
def test_a_hard_shadow_straight_below_on_wood_grain_is_read_as_a_shadow_not_a_glow() -> None:
    result = _analyze(hard_shadow_on_wood())
    shadow = result["shadow"]
    assert shadow is not None, result
    assert abs(shadow["dx"]) <= 1.5 and abs(shadow["dy"] - 9) <= 1.5 and shadow["blur"] <= 2.5, shadow
    assert result["glow"] is None and result["extrude"] is None, result


def test_shadow_seed_is_the_offset_the_cross_sections_measured_when_there_is_one() -> None:
    scores = [(0.9, 3, 0), (0.8, 2, 1), (0.7, 1, 1), (0.6, 0, 2)]
    assert fit_module.shadow_seeds(scores, None, 30) == [(3, 0), (2, 1), (1, 1)]
    assert fit_module.shadow_seeds(scores, (5.94, 4.42), 30) == [(5.94, 4.42)]
    assert fit_module.shadow_seeds(scores, (45.0, -2.0), 30) == [(30.0, -2.0)]


def test_shadow_search_stays_within_the_measurement_tolerance_of_the_measured_offset() -> None:
    assert fit_module.shadow_window(3, 0, False) == [(-1, 7), (-4, 4), (0, 8), (0, 1)]
    window = fit_module.shadow_window(5.94, 4.42, True)
    assert [round(hi - lo, 6) for lo, hi in window[:2]] == [2 * fit_module.ANCHOR_TOL] * 2
    assert window[2] == (0, fit_module.ANCHOR_BLUR)
    assert fit_module._shadow_geometry_bounds(window, True) == [(None, None)] * 3
    assert fit_module._pinned([window[0][0], window[1][1], window[2][1]], fit_module._shadow_geometry_bounds(window, True)) == []


def test_extrude_search_stays_within_the_measurement_tolerance_of_the_measured_direction_and_length() -> None:
    (angle, reach), (angle_window, length_window) = fit_module.extrude_anchor((13.65, 13.62))
    assert abs(angle - 45) < 0.5 and abs(reach - 19.28) < 0.05
    assert abs((angle_window[1] - angle_window[0]) / 2 - 4.45) < 0.1
    assert length_window == (reach - fit_module.EXCESS_TOL, reach + fit_module.EXCESS_TOL)
    assert fit_module.extrude_anchor((1.0, 0.0))[1][1][0] == 1.0


def test_background_is_redrawn_as_far_as_the_one_sided_part_reaches() -> None:
    assert fit_module.bg_margin(None) == 22
    assert fit_module.bg_margin((5.94, 4.42)) == 22
    assert fit_module.bg_margin((13.65, 13.62)) == 24
    assert fit_module.bg_margin((30.0, 0.0)) == 34


def test_model_keeps_the_one_sided_excess_and_widens_the_redrawn_background() -> None:
    from dataclasses import replace

    from telopscope.layers import decompose_candidates

    picture = np.clip(outline_hard_shadow(), 0, 255).astype(np.uint8)
    dec = decompose_candidates(picture, top=1)[0]
    assert dec.rim_excess is not None
    assert fit_module.Model(picture, dec).rim_excess == dec.rim_excess
    assert fit_module.Model(picture, dec).margin == 22
    far = fit_module.Model(picture, replace(dec, rim_excess=(26.0, 0.0)))
    assert far.rim_excess == (26.0, 0.0) and far.margin == 30


def test_total_border_width_is_held_to_the_measured_rim_when_the_rest_continues_one_way() -> None:
    from telopscope.layers import decompose_candidates

    picture = np.clip(outline_hard_shadow(), 0, 255).astype(np.uint8)
    dec = decompose_candidates(picture, top=1)[0]
    assert dec.rim_total is not None
    assert fit_module.Model(picture, dec).max_total_width() <= dec.rim_total + fit_module.ANCHOR_TOL
    from dataclasses import replace

    assert fit_module.Model(picture, replace(dec, rim_total=None)).max_total_width() > dec.rim_total + 1.0


COVER_TOL = 1e-3
LOSS_TOL = 0.02
SHIFTED_TABLES = {
    "shift3": dict(maker="_shift3", mains=[("#000000", 12, None), ("#FFFFFF", 18, (6, 6)), ("#000000", 11, (6, 6))],
                   copy=(0, "#000000", (6, 6)), fill=("#FFA2FC", "#FE68FB"), absent=("glow", "shadow", "extrude")),
    "retort": dict(maker="_retort", mains=[("#FAF800", 7, None), ("#030100", 11, None), ("#F6F4F2", 4, None)],
                   copy=(1, "#030100", (8, 11)), fill=("#BE0020", "#40060F"), absent=("glow",)),
    "host": dict(maker="_host", mains=[("#FFFBF8", 7, None), ("#B5353B", 7, None), ("#FFFBF8", 5, None)],
                 copy=(1, "#7E2527", (5, 6)), fill=("#FD151B", "#D51118"), absent=()),
}


def _sibling(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"_sibling_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shifted_model(maker: str):
    from telopscope.layers import decompose_candidates

    picture, _ = getattr(_sibling("test_strata"), maker)()
    dec = decompose_candidates(picture, top=1)[0]
    assert dec.radii is not None and any(o is not None for o in dec.offsets), (dec.offsets, dec.radii)
    return fit_module.Model(picture, dec), dec


def _measured_widths(dec) -> list[float]:
    radii = [float(r) for r in dec.radii]
    return [radii[k] - (radii[k + 1] if k + 1 < len(radii) else 0.0) for k in range(len(radii))]


def _reaches(widths) -> np.ndarray:
    return np.cumsum(np.asarray(widths, np.float32)[::-1])[::-1]


def _shape_around(m, offset, reach: float) -> np.ndarray:
    ss = fit_module.SS
    hi = cv2.resize(m.alpha_fill, None, fx=ss, fy=ss, interpolation=cv2.INTER_LINEAR) >= 0.5
    if offset is not None:
        hi = np.roll(hi, (int(round(offset[1] * ss)), int(round(offset[0] * ss))), axis=(0, 1))
    dist = ndi.distance_transform_edt(~hi).astype(np.float32) / ss
    cover = np.clip(reach - dist + 0.5 / ss, 0, 1 / ss) * ss
    return cv2.resize(cover, m.alpha_fill.shape[::-1], interpolation=cv2.INTER_AREA)


def _stacked_shapes(m, offsets, widths) -> list[np.ndarray]:
    reach = _reaches(widths)
    out, union = [], np.zeros_like(m.alpha_fill)
    for k in range(len(widths) - 1, -1, -1):
        union = np.maximum(union, _shape_around(m, offsets[k], float(reach[k])))
        out.insert(0, union)
    return out


def _painted_loss(m, covers: list[np.ndarray]) -> float:
    out = m.bg.copy()
    for cover, color in zip(covers, m.colors[:-1]):
        out = out * (1 - cover[..., None]) + color * cover[..., None]
    alpha = m.alpha_fill[..., None]
    out = out * (1 - alpha) + m.colors[-1] * alpha
    return float(((out - m.img)[m.roi] ** 2).mean())


def _plain_loss(m, widths) -> float:
    ss = fit_module.SS
    h, w = m.alpha_fill.shape
    sub = m.dist_hi.reshape(h, ss, w, ss).transpose(0, 2, 1, 3).reshape(h, w, ss * ss)[m.roi]
    low, high = sub.min(axis=1), sub.max(axis=1)
    out = m.bg[m.roi]
    for reach, color in zip(_reaches(widths), m.colors[:-1]):
        cover = (high <= reach - 0.5 / ss).astype(np.float32)
        edge = (low < reach + 0.5 / ss) & (high > reach - 0.5 / ss)
        cover[edge] = np.clip((reach - sub[edge] + 0.5 / ss) * ss, 0, 1).mean(axis=1)
        out = out * (1 - cover[:, None]) + color * cover[:, None]
    alpha = m.alpha_fill[m.roi][:, None]
    out = out * (1 - alpha) + m.colors[-1] * alpha
    return float(((out - m.img[m.roi]) ** 2).mean())


def test_model_keeps_the_offset_and_radius_of_every_layer() -> None:
    m, dec = _shifted_model("_shift3")
    assert m.dec.offsets == dec.offsets, (m.dec.offsets, dec.offsets)
    assert m.dec.radii == dec.radii, (m.dec.radii, dec.radii)


def test_each_layer_is_covered_around_the_fill_moved_by_its_own_offset() -> None:
    m, dec = _shifted_model("_shift3")
    widths = _measured_widths(dec)
    want = _stacked_shapes(m, dec.offsets, widths)
    got = m.covs_for(widths)
    assert len(got) == len(want)
    gaps = [round(float(np.abs(g - w).mean()), 5) for g, w in zip(got, want)]
    assert all(gap < COVER_TOL for gap in gaps), f"層ごとの覆いの差（外→内）{gaps}・offsets {dec.offsets}・radii {dec.radii}"


def test_the_outermost_cover_is_the_union_of_every_layer_shape() -> None:
    m, dec = _shifted_model("_retort")
    widths = _measured_widths(dec)
    reach = _reaches(widths)
    shapes = [_shape_around(m, dec.offsets[k], float(reach[k])) for k in range(len(widths))]
    outer = m.covs_for(widths)[0]
    missing = [round(float(np.clip(shape - outer, 0, None).mean()), 5) for shape in shapes]
    assert all(gap < COVER_TOL for gap in missing), f"一番外の覆いに入っていない層の形（外→内）{missing}・offsets {dec.offsets}"
    assert float(np.abs(outer - np.max(shapes, axis=0)).mean()) < COVER_TOL


def test_the_fast_loss_paints_the_same_moved_layers_as_the_covers() -> None:
    m, dec = _shifted_model("_shift3")
    widths = _measured_widths(dec)
    m.use(False)
    want = _painted_loss(m, _stacked_shapes(m, dec.offsets, widths))
    got = m.loss(widths)
    assert abs(got - want) <= LOSS_TOL * want, (got, want)
    assert abs(_painted_loss(m, m.covs_for(widths)) - want) <= LOSS_TOL * want


def test_widths_start_from_the_measured_radii_and_a_copy_has_no_width() -> None:
    m, dec = _shifted_model("_shift3")
    widths = m.init_widths()
    assert np.allclose(_reaches(widths), dec.radii, atol=0.01), (widths, dec.radii)
    copies = [k for k in range(len(widths) - 1) if dec.offsets[k] is not None and dec.radii[k] == dec.radii[k + 1]]
    assert copies and all(widths[k] == 0 for k in copies), (copies, widths)


@pytest.mark.parametrize("listed", [False, True], ids=["offsets_none", "offsets_all_none"])
def test_layers_without_offsets_are_covered_and_scored_exactly_as_before(listed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    monkeypatch.setenv("TELOPSCOPE_GPU", "0")

    from telopscope.layers import decompose_candidates

    picture = np.clip(three_layers_stripe(), 0, 255).astype(np.uint8)
    dec = decompose_candidates(picture, top=1)[0]
    assert dec.radii is None and not any(o is not None for o in dec.offsets or [])
    m = fit_module.Model(picture, replace(dec, offsets=[None] * (len(dec.modes) - 1) if listed else None, radii=None))
    h, w = m.alpha_fill.shape
    ss = fit_module.SS
    assert m.dist_hi.shape == (h * ss, w * ss)
    widths = m.init_widths()
    plain = [cv2.resize(np.clip(reach - m.dist_hi + 0.5 / ss, 0, 1 / ss) * ss, (w, h), interpolation=cv2.INTER_AREA) for reach in _reaches(widths)]
    got = m.covs_for(widths)
    assert len(got) == len(plain) and all(np.array_equal(g, p) for g, p in zip(got, plain))
    m.use(False)
    assert m.loss(widths) == _plain_loss(m, widths)


def _rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255.0


def _ends(spec) -> list[np.ndarray]:
    return [_rgb(c) for c in spec["gradient"]["colors"]] if isinstance(spec, dict) else [_rgb(spec)]


def _is(spec, color: str, max_de: float = 10.0) -> bool:
    return all(fit_module._de(end, _rgb(color)) < max_de for end in _ends(spec))


def _moved(border: dict, offset, tol: float = 1.5) -> bool:
    got = border.get("offset")
    if offset is None:
        return not got or not any(got)
    return bool(got) and abs(got[0] - offset[0]) <= tol and abs(got[1] - offset[1]) <= tol


def _two_tone(fill, top: str, bottom: str) -> bool:
    if not isinstance(fill, dict):
        return False
    first, last = fill["gradient"]["colors"][0], fill["gradient"]["colors"][-1]
    return (_is(first, top) and _is(last, bottom)) or (_is(first, bottom) and _is(last, top))


@slow
@pytest.mark.parametrize("name", list(SHIFTED_TABLES))
def test_table_of_shifted_layers_carries_each_offset_and_a_zero_width_copy(name: str) -> None:
    case = SHIFTED_TABLES[name]
    picture, _ = getattr(_sibling("test_strata"), case["maker"])()
    result = analyze_module.analyze(picture, None)
    borders = result["borders"]
    mains = [b for b in borders if b["width"] > 0][::-1]
    assert len(mains) == len(case["mains"]), borders
    for border, (color, width, offset) in zip(mains, case["mains"]):
        assert _is(border["color"], color) and abs(border["width"] - width) <= 1.5 and _moved(border, offset), (border, color, width, offset, borders)
    copies = [k for k, b in enumerate(borders) if b["width"] == 0]
    owner, color, offset = case["copy"]
    assert len(copies) == 1 and borders[copies[0] + 1] is mains[owner], borders
    copy = borders[copies[0]]
    assert _is(copy["color"], color) and _moved(copy, offset), (copy, borders)
    assert _two_tone(result["fill"], *case["fill"]), result["fill"]
    assert all(result[key] is None for key in case["absent"]), {key: result[key] for key in case["absent"]}
    stolen = [key for key in ("shadow", "extrude", "glow") if result[key] and _is(result[key]["color"], color)]
    assert not stolen, {key: result[key] for key in stolen}




SKY, SNOW = (110, 185, 250), (250, 252, 254)
RED_ROW = ((15, SKY), (8, SNOW), (0, (235, 40, 40)))
RED_TEXT, NEXT_TEXT = "ちゃんと遊ばない", "こんなのいいよ"
CUT = 235


def _wood(base: tuple = (75, 62, 50)) -> np.ndarray:
    yy, xx = np.indices((H, W))
    grain = 0.5 + 0.5 * np.sin((xx * 0.9 + yy * 2.4) / 9.0 + 2.0 * np.sin(xx / 57.0))
    out = np.stack([base[0] + 25 * grain, base[1] + 22 * grain, base[2] + 20 * grain], -1).astype(np.float32)
    return np.clip(out + np.random.default_rng(8).normal(0, 4, out.shape), 0, 255)


def _red_row(out: np.ndarray, text: str, dy: int, layers: tuple = RED_ROW) -> np.ndarray:
    for stroke, color in layers:
        out = _over(out, _mask(text, 100, stroke, 0, dy), color)
    return out


def shadow_over_cut_next_row() -> np.ndarray:
    out = _over(_wood(), _mask(RED_TEXT, 100, 15, 0, -60 + 9) * 0.5, (0, 0, 0))
    out = _red_row(out, RED_TEXT, -60)
    return _red_row(out, NEXT_TEXT, 70)[:CUT]


@slow
def test_a_black_shadow_straight_below_is_read_as_black_when_the_next_row_is_cut_at_the_edge() -> None:
    from telopscope.layers import to_lab

    result = _analyze(shadow_over_cut_next_row())
    shadow = result["shadow"]
    assert shadow is not None, result
    color = np.array([int(shadow["color"][i:i + 2], 16) for i in (1, 3, 5)], np.uint8).reshape(1, 1, 3)
    assert float(to_lab(color)[0, 0, 0]) < 10, f"次の行の縁の色で背景を描き直すと、影が不透明な灰色になる: {shadow}"
    assert abs(shadow["dx"]) <= 1.5 and abs(shadow["dy"] - 9) <= 1.5 and shadow["blur"] <= 2.5, shadow
    assert shadow["opacity"] <= 0.7, shadow
    assert result["glow"] is None and result["extrude"] is None, result


def edge_things_that_are_not_a_next_row() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = _wood()
    yy, xx = np.indices((H, W))
    sheet = (xx < 140) & (yy > CUT - 70)
    out[sheet] = SKY
    out[(xx < 135) & (yy > CUT - 65)] = (238, 236, 228)
    braid = np.zeros((H, W), bool)
    for i, color in enumerate((SKY, SNOW, SKY, SNOW)):
        right = W - 10 - i * 10
        band = (xx >= right - 6) & (xx < right) & (yy > CUT - 110)
        out[band] = color
        braid |= band
    out = _red_row(out, RED_TEXT, -60)
    return np.clip(out, 0, 255).astype(np.uint8)[:CUT], sheet[:CUT], braid[:CUT]


def test_a_thick_pale_sheet_and_a_braid_at_the_edge_are_not_taken_as_the_next_row() -> None:
    from telopscope.layers import decompose_candidates

    picture, sheet, braid = edge_things_that_are_not_a_next_row()
    dec = decompose_candidates(picture, top=1)[0]
    assert len(dec.modes) == 3, [m.rgb.astype(int).tolist() for m in dec.modes]
    found = fit_module.neighbor_telop(picture, dec)
    assert not (found & sheet).any(), f"縁の色に近い太い面は次の行の縁より太いので次の行でない: {int((found & sheet).sum())} px"
    assert not (found & braid).any(), f"水色と白が入れ子でない帯は次の行の縁でない: {int((found & braid).sum())} px"
    assert not found.any(), int(found.sum())


INK_ROW = ((9, (17, 17, 17)), (0, (254, 254, 254)))
GRAY_ROW = ((15, (169, 185, 192)), (8, (248, 251, 252)), (0, (28, 25, 24)))


def dark_patches_by_a_one_border_row() -> tuple[np.ndarray, np.ndarray]:
    out = _wood()
    yy, xx = np.indices((H, W))
    patches = (xx >= 500) & (xx < 540) & (yy < 8)
    for left in (120, 430, 700):
        patches |= (xx >= left) & (xx < left + 60) & (yy >= CUT - 8)
    out[patches] = (20, 19, 18)
    out = _red_row(out, RED_TEXT, -60, INK_ROW)
    return np.clip(out, 0, 255).astype(np.uint8)[:CUT], patches[:CUT]


def test_dark_patches_at_the_edge_are_not_taken_as_the_next_row_of_a_one_border_row() -> None:
    from telopscope.layers import decompose_candidates

    picture, patches = dark_patches_by_a_one_border_row()
    dec = decompose_candidates(picture, top=1)[0]
    assert len(dec.modes) == 2, [m.rgb.astype(int).tolist() for m in dec.modes]
    found = fit_module.neighbor_telop(picture, dec)
    assert not found.any(), f"縁が 1 色だと、次の行の縁と同じ色の背景を見分けられない: {int((found & patches).sum())} px / {int(found.sum())} px"


def white_thing_with_a_thin_gray_fringe() -> tuple[np.ndarray, np.ndarray]:
    out = _wood()
    yy, xx = np.indices((H, W))
    fringe = (xx >= W - 10) & (yy >= CUT - 22)
    thing = (xx >= W - 8) & (yy >= CUT - 20)
    out[fringe] = GRAY_ROW[0][1]
    out[thing] = (250, 240, 240)
    out = _red_row(out, RED_TEXT, -60, GRAY_ROW)
    return np.clip(out, 0, 255).astype(np.uint8)[:CUT], fringe[:CUT]


def test_a_white_thing_with_a_thin_gray_fringe_at_the_edge_is_not_taken_as_the_next_row() -> None:
    from telopscope.layers import decompose_candidates

    picture, fringe = white_thing_with_a_thin_gray_fringe()
    dec = decompose_candidates(picture, top=1)[0]
    assert len(dec.modes) == 3, [m.rgb.astype(int).tolist() for m in dec.modes]
    found = fit_module.neighbor_telop(picture, dec)
    assert not found.any(), f"にじみのような細い帯は次の行の縁より細いので次の行の縁でない: {int((found & fringe).sum())} px / {int(found.sum())} px"
