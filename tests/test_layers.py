# SPDX-License-Identifier: MIT
"""telopscope の層分解（当てはめの前の段）だけを見る軽い試験。精度の全体は test_truth.py が見る。"""
from __future__ import annotations

import io
import os
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from telopscope.layers import decompose_candidates, to_lab

FONTS = Path(__file__).resolve().parent / "fonts"


def _two_lines_tight(width: int = 900, height: int = 150) -> np.ndarray:
    """白い塗り・黒 9px・橙 9px の 2 行の字幕を、上の行だけ余白なしで切った画（切り抜き動画の札の字と同じ形）。

    上の行の橙の縁は画の上の端に触れ、下の行の橙の縁とつながって下の端まで届く。
    """
    font = ImageFont.truetype(str(FONTS / "NotoSansJP-Bold.otf"), 110)
    full_h = 330
    # 背景はゲームの画のような色のまちまちな四角の並び（縁のすぐ外が 1 色の帯にならない）
    rng = np.random.default_rng(3)
    blocks = rng.integers(40, 200, (full_h // 15 + 1, width // 15 + 1, 3))
    bg = np.repeat(np.repeat(blocks, 15, axis=0), 15, axis=1)[:full_h, :width].astype(np.uint8)
    image = Image.fromarray(bg).convert("RGBA")
    for text, top in (("マジで無茶振り", 22), ("じゃないっすか", 150)):
        for stroke, color in ((18, "#FF6A00"), (9, "#000000"), (0, "#FFFFFF")):
            mask = Image.new("L", (width, full_h), 0)
            ImageDraw.Draw(mask).text((30, top), text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
            layer = Image.new("RGBA", (width, full_h), color)
            layer.putalpha(mask)
            image.alpha_composite(layer)
    rgb = np.asarray(image.convert("RGB"))
    # 上の行の白い塗りの上下ぎりぎりで切る（測る道具に box を渡した時と同じく余白なし）
    white = rgb[:200].min(axis=2) > 240
    rows = np.nonzero(white.any(axis=1))[0]
    top = max(0, int(rows[0]) - 12)
    return np.ascontiguousarray(rgb[top:top + height])


def test_outer_border_touching_the_edge_and_the_next_line_is_kept() -> None:
    rgb = _two_lines_tight()
    hit = rgb[0].astype(int)
    orange_on_top = ((hit[:, 0] > 200) & (hit[:, 1] > 60) & (hit[:, 1] < 150) & (hit[:, 2] < 60)).any()
    assert orange_on_top, "前提: 橙の縁が画の上の端に触れている"
    dec = decompose_candidates(rgb, top=1)[0]
    colors = [m.rgb for m in dec.modes]
    assert len(colors) == 3, f"層は 橙・黒・白 の 3 つのはず: {[c.astype(int).tolist() for c in colors]}"
    outer, inner, fill = colors
    assert fill.min() > 220
    assert inner.max() < 50
    assert outer[0] > 200 and 60 < outer[1] < 150 and outer[2] < 60


def _white_on_similar_light(width: int = 640, size: int = 72) -> np.ndarray:
    """白い字・茶の細い縁(2px)・右下へずらしてぼかした茶の影を、白と色差 約 20 の明るい茶色の背景に置いた画。

    実際の切り抜きによくあるように、字の上下ぎりぎりで切るので外側の影は画の端に触れ、
    字の内側（「カ」「も」などの囲まれた所）に落ちた影のかけらだけが端から離れた茶の塊になる。
    """
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), size)
    text, pos, full_h = "カメラも拭きましょ", (14, 20), 136
    yy = np.linspace(0, 1, full_h)[:, None, None]
    xx = np.linspace(0, 1, width)[None, :, None]
    ramp = 0.6 * xx * yy  # 背景は右下へ少し暗くなる(色の候補が 2 つに割れる)
    bg = np.array([224, 201, 178], np.float32) * (1 - ramp) + np.array([190, 160, 126], np.float32) * ramp
    image = Image.fromarray(np.broadcast_to(bg, (full_h, width, 3)).astype(np.uint8)).convert("RGBA")
    shadow = Image.new("L", (width, full_h), 0)
    ImageDraw.Draw(shadow).text((pos[0] + 5, pos[1] + 6), text, font=font, fill=255, stroke_width=2, stroke_fill=255)
    layer = Image.new("RGBA", (width, full_h), (66, 38, 18, 255))
    layer.putalpha(shadow.filter(ImageFilter.GaussianBlur(2.5)))
    image.alpha_composite(layer)
    for stroke, color in ((2, (66, 38, 18)), (0, (254, 251, 245))):
        mask = Image.new("L", (width, full_h), 0)
        ImageDraw.Draw(mask).text(pos, text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        layer = Image.new("RGBA", (width, full_h), color + (255,))
        layer.putalpha(mask)
        image.alpha_composite(layer)
    rgb = np.asarray(image.convert("RGB"))
    rows = np.nonzero((rgb.min(axis=2) > 240).any(axis=1))[0]
    return np.ascontiguousarray(rgb[max(0, int(rows[0]) - 4):int(rows[-1]) + 6])


def test_white_fill_is_not_taken_as_the_ring_of_its_shadow() -> None:
    """白い字と明るい背景は「似た色」でも、影のかけらを挟んで両側にある別の物。1 つの縁の層にまとめない。

    まとめると、影のかけらを塗りとして、白い字と背景を 1 つの太い縁と数えた候補が 1 位になり、
    白い塗りの候補は当てはめまで行かない。
    """
    rgb = _white_on_similar_light()
    dec = decompose_candidates(rgb, top=1)[0]
    fill = dec.modes[-1].rgb
    assert fill.min() > 230, f"塗りは白のはず: {fill.astype(int).tolist()}"
    borders = [m.rgb for m in dec.modes[:-1]]
    assert borders and all(b.max() < 110 for b in borders), \
        f"縁は茶のはず: {[b.astype(int).tolist() for b in borders]}"


def _gradient_text(width: int = 900, height: int = 170) -> tuple[np.ndarray, np.ndarray]:
    """上が明るい黄緑・下が濃い緑の縦のグラデの塗りに、黒 4px・白 9px の縁の字を、黒い背景に描いた画と、塗りの形。"""
    font = ImageFont.truetype(str(FONTS / "NotoSansJP-Bold.otf"), 120)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    for stroke, color in ((13, "#FFFFFF"), (4, "#000000")):
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).text((30, 15), "簡単にできる", font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(mask)
        image.alpha_composite(layer)
    fill = Image.new("L", (width, height), 0)
    ImageDraw.Draw(fill).text((30, 15), "簡単にできる", font=font, fill=255)
    ramp = np.linspace(0, 1, height)[:, None, None]
    grad = ((1 - ramp) * np.array([180, 252, 118]) + ramp * np.array([18, 253, 6])).astype(np.uint8)
    layer = Image.fromarray(np.dstack([np.broadcast_to(grad, (height, width, 3)), np.asarray(fill)]), "RGBA")
    image.alpha_composite(layer)
    return np.asarray(image.convert("RGB")), np.asarray(fill) >= 128


def test_gradient_fill_is_one_fill_inside_the_borders() -> None:
    # 縦のグラデの塗りは色の山が上下に割れる。割れたまま一番濃い山を塗りにすると、明るい山が縁や背景になり、
    # 白い縁を塗りと取り違える（塗り白・縁黒 1 層）。なめらかにつながる山を 1 つの塗りにまとめる
    rgb, fill = _gradient_text()
    best = decompose_candidates(rgb, top=1)[0]
    got = best.labels == len(best.modes) - 1
    assert len(best.modes) == 3  # 白・黒の縁 2 層と塗り
    assert best.modes[0].rgb.min() > 230 and best.modes[1].rgb.max() < 30
    assert (got & fill).sum() >= 0.9 * fill.sum()


def test_plate_is_found_and_text_on_it_is_measured_inside() -> None:
    from telopscope.plate import find_plate

    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 90)
    rng = np.random.default_rng(5)
    blocks = rng.integers(40, 200, (20, 80, 3))
    bg = np.repeat(np.repeat(blocks, 15, axis=0), 15, axis=1)[:220, :1100].astype(np.uint8)
    image = Image.fromarray(bg)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((40, 30, 1060, 190), radius=30, fill=(255, 255, 255))
    draw.text((80, 60), "白い板に黒い字", font=font, fill=(0, 0, 0))
    plate = find_plate(np.asarray(image))
    assert plate is not None and plate["color"] == "#FFFFFF"
    assert abs(plate["x"] - 40) <= 2 and abs(plate["w"] - 1021) <= 3 and abs(plate["radius"] - 30) <= 4
    x0, y0, x1, y1 = plate["inner"]
    inside = decompose_candidates(np.ascontiguousarray(np.asarray(image)[y0:y1, x0:x1]), top=1)[0]
    assert inside.modes[-1].rgb.max() < 30  # 板の中では黒い字が塗り（板を塗りにしない）
    assert plate["opacity"] == 1.0
    # 板の無い太い縁の字は板にしない
    rgb, _ = _gradient_text()
    assert find_plate(rgb) is None


def _see_through_plate(background: np.ndarray, alpha: float, color: tuple[int, int, int]) -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 80)
    mask = Image.new("L", (background.shape[1], background.shape[0]), 0)
    ImageDraw.Draw(mask).rounded_rectangle((30, 40, 820, 160), radius=20, fill=255)
    m = np.asarray(mask, float)[..., None] / 255 * alpha
    image = Image.fromarray((background * (1 - m) + np.array(color, float) * m).round().astype(np.uint8))
    ImageDraw.Draw(image).text((60, 55), "落ちた人のみ紹介", font=font, fill=(250, 250, 100), stroke_width=5, stroke_fill=(0, 0, 0))
    return np.asarray(image)


def test_see_through_plate_returns_its_opacity_and_own_color() -> None:
    from telopscope.plate import find_plate

    rng = np.random.default_rng(7)
    shade = rng.uniform(0.6, 1.25, (14, 60, 1))
    bg = (np.repeat(np.repeat(shade, 15, axis=0), 15, axis=1)[:200, :860] * np.array([150.0, 130.0, 90.0])).clip(0, 255)
    plate = find_plate(_see_through_plate(bg, 0.55, (52, 69, 93)))
    assert plate is not None
    assert abs(plate["opacity"] - 0.55) <= 0.08
    got = np.array([int(plate["color"][i:i + 2], 16) for i in (1, 3, 5)])
    assert np.abs(got - (52, 69, 93)).max() <= 25
    flat = np.full((200, 860, 3), (150.0, 130.0, 90.0))
    seen = find_plate(_see_through_plate(flat, 0.55, (52, 69, 93)))
    assert seen is not None and seen["opacity"] == 1.0


def _cut_text() -> tuple[np.ndarray, int]:
    """ピンクの塗りに白 7px の縁の字を、まちまちな背景に描き、字の下 3 割を切り抜きの下の端で切った画（字の下が切れた形）と、
    描いた字の大きさ。"""
    size = 120
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), size)
    width, full_h = 1000, 200
    rng = np.random.default_rng(7)
    blocks = rng.integers(40, 200, (full_h // 20 + 1, width // 20 + 1, 3))
    image = Image.fromarray(np.repeat(np.repeat(blocks, 20, axis=0), 20, axis=1)[:full_h, :width].astype(np.uint8)).convert("RGBA")
    for stroke, color in ((7, "#FFFFFF"), (0, "#FF4FA0")):
        mask = Image.new("L", (width, full_h), 0)
        ImageDraw.Draw(mask).text((30, 20), "これでいっか", font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        layer = Image.new("RGBA", (width, full_h), color)
        layer.putalpha(mask)
        image.alpha_composite(layer)
    rgb = np.asarray(image.convert("RGB"))
    ink = np.nonzero((np.abs(rgb.astype(int) - [255, 79, 160]).sum(axis=2) < 30).any(axis=1))[0]
    cut = int(ink[0] + 0.7 * (ink[-1] - ink[0]))
    return np.ascontiguousarray(rgb[:cut]), size


def test_glyphs_cut_by_the_crop_edge_stay_in_the_fill_and_keep_their_size() -> None:
    # 字の下が切り抜きの端で切れると、端に触れた塗りの塊を背景として捨て、字の上だけで大きさを小さく測ってしまう
    from telopscope.fit import fill_alpha
    from telopscope import fontmatch as fm
    from telopscope.render import FontRef

    rgb, size = _cut_text()
    best = decompose_candidates(rgb, top=1)[0]
    fill = best.labels == len(best.modes) - 1
    assert fill[-1].sum() > 50  # 端で切れた字も塗り
    alpha = fill_alpha(rgb, best)
    y0, y1, x0, x1 = fm._ink_box(alpha)
    assert fm.cut_edge(alpha, y0, y1) == "bottom"
    fm._STATE.cut = "bottom"
    try:
        got = fm._fit_one(FontRef(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 0, None), "これでいっか", alpha[y0:y1, x0:x1].astype(np.float32))
    finally:
        fm._STATE.cut = None
    assert abs(got[1] - size) <= 0.1 * size


def test_border_gradient_that_jumps_at_one_end_is_not_a_gradient() -> None:
    # 字が切り抜きの端で切れると、縁の層の端の所に背景が入り、縁が端だけ別の色へ飛ぶグラデとして当たる（例: 黒→水色）
    from telopscope.colorfit import _stray_end

    def h(c: str) -> list[float]:
        return [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]

    assert _stray_end(([h("#0C0000"), h("#0CFFFF"), h("#13B8E3"), h("#13B7E9")], [0.0, 0.15, 0.2, 1.0], 160.0))
    assert not _stray_end(([h("#FFFFFF"), h("#DDEEFF")], [0.0, 1.0], 90.0))  # 2 色のなめらかなグラデはそのまま
    assert not _stray_end(([h("#3FC7F3"), h("#BFEFFF"), h("#3FC7F3")], [0.0, 0.5, 1.0], 90.0))  # 途中の帯（つや）はそのまま


def test_thin_border_is_not_a_gradient_but_a_thick_one_can_be() -> None:
    # 線の中心が取れない 2px の縁は、どの画素も縁の外の背景と混ざる。幅 2px の黒縁が、背景の
    # 明るい所で「薄い黄色→茶→黒」のグラデに当たると、描き直した縁の上半分が薄く、元より細く見える
    from scipy import ndimage as ndi

    from telopscope.colorfit import border_gradient_ok

    glyph = np.zeros((120, 400), bool)
    glyph[30:90, 40:360] = True
    roi = np.ones_like(glyph)
    grad = ([np.array([1.0, 1.0, 0.8]), np.array([0.07, 0.02, 0.0])], [0.0, 1.0], 90.0)

    def ring(width: int) -> np.ndarray:
        return (ndi.binary_dilation(glyph, iterations=width) & ~glyph).astype(np.float32)

    assert not border_gradient_ok(grad, ring(2), roi)
    assert border_gradient_ok(grad, ring(8), roi)  # 太い縁のグラデ（虹色の縁など）はそのまま
    assert not border_gradient_ok(None, ring(8), roi)


def _blocks_bg(width: int, height: int, seed: int, lo: int, hi: int, cell: int = 15) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = rng.integers(lo, hi, (height // cell + 1, width // cell + 1, 3))
    return np.repeat(np.repeat(blocks, cell, axis=0), cell, axis=1)[:height, :width].astype(np.uint8)


def _stroked_text(text: str, size: int, fill: str, border: str, border_px: int, glows: tuple = (), bg_range: tuple = (10, 60),
                  width: int = 900, height: int = 190, seed: int = 11, font_name: str = "ZenKakuGothicNew-Black.ttf") -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / font_name), size)
    image = Image.fromarray(_blocks_bg(width, height, seed, *bg_range)).convert("RGBA")

    def mask_of(stroke: int) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).text((30, 30), text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        return mask

    for color, spread, blur in glows:
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(mask_of(border_px + spread).filter(ImageFilter.GaussianBlur(blur)))
        image.alpha_composite(layer)
    for stroke, color in ((border_px, border), (0, fill)):
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(mask_of(stroke))
        image.alpha_composite(layer)
    return np.asarray(image.convert("RGB"))


def _is_color(rgb: np.ndarray, hex_color: str, max_de: float) -> bool:
    from telopscope.layers import to_lab

    want = np.array([[[int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]]], np.uint8)
    got = np.asarray(rgb).reshape(1, 1, 3).astype(np.uint8)
    return float(np.linalg.norm(to_lab(want)[0, 0] - to_lab(got)[0, 0])) < max_de


def test_light_blue_fill_inside_a_white_border_is_not_taken_as_the_border() -> None:
    rgb = _stroked_text("卵黄を使ったのよ", 100, "#2293E9", "#FFFFFF", 7, glows=(("#2293E9", 16, 8.0), ("#52A3D8", 9, 1.2)))
    dec = decompose_candidates(rgb, top=1)[0]
    fill = np.median(rgb[dec.labels == len(dec.modes) - 1], axis=0)
    assert _is_color(fill, "#2293E9", 10), f"塗りの画素は水色のはず: {fill.astype(int).tolist()}"
    assert any(_is_color(m.rgb, "#FFFFFF", 10) for m in dec.modes[:-1]), "白は縁の層のはず"


def test_white_fill_with_black_border_and_large_holes_stays_white() -> None:
    for text, seed in (("口回口回口", 3), ("日目回口田", 5), ("口の回りの口", 9)):
        rgb = _stroked_text(text, 130, "#FFFFFF", "#000000", 8, bg_range=(30, 120), height=210, seed=seed)
        dec = decompose_candidates(rgb, top=1)[0]
        assert _is_color(dec.modes[-1].rgb, "#FFFFFF", 10), f"{text}: 塗りは白のはず: {dec.modes[-1].rgb.astype(int).tolist()}"


GLOSSY_GOLD_STOPS = ((0.0, "#FFFDA5"), (0.3, "#FEFDE9"), (0.6, "#FEFD6C"), (0.7, "#FECE5C"), (1.0, "#FFEF94"))


def _glossy_gold_text() -> tuple[np.ndarray, np.ndarray]:
    import cv2

    width, height = 1350, 300
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 170)
    glyph_mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(glyph_mask).text((30, 50), "お菓子五銃士", font=font, fill=255)
    glyph = np.asarray(glyph_mask) > 127
    rows = np.nonzero(glyph.any(axis=1))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    positions = [p for p, _ in GLOSSY_GOLD_STOPS]
    colors = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in GLOSSY_GOLD_STOPS], np.float32)
    t = np.clip((np.arange(height) - top) / (bottom - top), 0, 1)
    column = np.stack([np.interp(t, positions, colors[:, k]) for k in range(3)], axis=1)
    image = Image.new("RGBA", (width, height), "#0F0D2F")
    border = Image.new("L", (width, height), 0)
    ImageDraw.Draw(border).text((30, 50), "お菓子五銃士", font=font, fill=255, stroke_width=2, stroke_fill=255)
    layer = Image.new("RGBA", (width, height), "#9C4A12")
    layer.putalpha(border)
    image.alpha_composite(layer)
    paint = np.dstack([np.broadcast_to(column[:, None, :], (height, width, 3)).astype(np.uint8), (glyph * 255).astype(np.uint8)])
    image.alpha_composite(Image.fromarray(paint, "RGBA"))
    rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(cv2.GaussianBlur(rgb, (0, 0), 0.6)), glyph


def test_fill_with_a_highlight_band_and_a_gloss_step_is_a_gradient() -> None:
    from scipy import ndimage as ndi

    from telopscope import colorfit
    from telopscope.fit import fill_alpha

    rgb, glyph = _glossy_gold_text()
    best = decompose_candidates(rgb, top=1)[0]
    fill = best.labels == len(best.modes) - 1
    core = ndi.binary_erosion(glyph, iterations=2)
    assert (fill & core).sum() >= 0.95 * core.sum(), "前提: 塗りの形は字の形を覆っている"
    cov = fill_alpha(rgb, best)
    found = colorfit.detect_gradient(rgb.astype(np.float32) / 255, cov, colorfit.core_mask(cov, np.ones(cov.shape, bool)))
    assert found is not None, "グラデとして当たらない（単色に潰れる）"
    colors, stops, angle = found
    assert len(colors) >= 3 and abs(angle - 90) < 10


def _outline_hard_shadow() -> np.ndarray:
    width, height = 900, 360
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 110)

    def mask(stroke: int, dx: int = 0, dy: int = 0) -> np.ndarray:
        m = Image.new("L", (width, height), 0)
        ImageDraw.Draw(m).text((width // 2 + dx, height // 2 + dy), "俺はみんなと", font=font, fill=255, anchor="mm",
                               stroke_width=stroke, stroke_fill=255)
        return np.asarray(m, np.float32)[..., None] / 255.0

    cut = int(height * 0.62)
    out = np.zeros((height, width, 3), np.float32)
    out[:cut] = (56, 51, 49)
    out[cut:] = (27, 28, 28)
    out = np.clip(out + np.random.default_rng(3).normal(0, 3, out.shape), 0, 255)
    for alpha, color in ((mask(2, 5, 5), (25, 25, 26)), (mask(2), (12, 12, 13)), (mask(0), (255, 255, 255))):
        out = out * (1 - alpha) + np.asarray(color, np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def test_thin_border_that_continues_one_way_as_a_same_color_shadow_is_kept_with_its_excess() -> None:
    from scipy import ndimage as ndi

    rgb = _outline_hard_shadow()
    dec = decompose_candidates(rgb, top=1)[0]
    assert dec.modes[-1].rgb.min() > 230, "前提: 塗りは白"
    assert len(dec.modes) == 2, f"縁は 1 層のはず: {[m.rgb.astype(int).tolist() for m in dec.modes]}"
    border = dec.modes[0].rgb
    assert float(to_lab(np.asarray(border, np.uint8).reshape(1, 1, 3))[0, 0, 0]) < 25, f"縁は暗いはず: {border.astype(int).tolist()}"
    fill = dec.labels == len(dec.modes) - 1
    total = float(ndi.distance_transform_edt(~fill)[~dec.outside].max()) - 1.5
    assert 1.0 <= total <= 3.2, f"縁の太さは 2px 前後のはず: {total}"
    assert dec.rim_excess is not None
    dx, dy = dec.rim_excess
    assert abs(dx - 5) <= 1.5 and abs(dy - 5) <= 1.5, dec.rim_excess


def _bar_coverage(shape: tuple[int, int], x0: float, x1: float, y0: int, y1: int) -> np.ndarray:
    cols = np.clip(np.minimum(np.arange(shape[1]) + 1, x1) - np.maximum(np.arange(shape[1]), x0), 0, 1)
    rows = ((np.arange(shape[0]) >= y0) & (np.arange(shape[0]) < y1)).astype(np.float64)
    return rows[:, None] * cols[None, :]


def _text_with_thin_straight_bars() -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    rgb = _stroked_text("森もり", 120, "#FFFFFF", "#000000", 9, bg_range=(10, 60), width=900, height=240, seed=7,
                        font_name="BIZUDPGothic-Bold.ttf")
    out = rgb.astype(np.float64)
    out[170:230, 760:860] = (127, 127, 127)
    bars = [(500.5, 506.5, 40, 200), (640.5, 646.5, 20, 120)]
    boxes = []
    for x0, x1, y0, y1 in bars:
        for grow, color in ((9, (0, 0, 0)), (0, (255, 255, 255))):
            cover = _bar_coverage(out.shape[:2], x0 - grow, x1 + grow, y0 - grow, y1 + grow)[..., None]
            out = out * (1 - cover) + np.asarray(color, np.float64) * cover
        boxes.append((int(x0) + 1, int(x1) - 1, y0, y1))
    return np.clip(out, 0, 255).astype(np.uint8), boxes


def test_thin_straight_white_bars_stay_in_the_fill_beside_the_letters() -> None:
    rgb, boxes = _text_with_thin_straight_bars()
    dec = decompose_candidates(rgb, top=1)[0]
    fill = dec.labels == len(dec.modes) - 1
    assert _is_color(dec.modes[-1].rgb, "#FFFFFF", 10), dec.modes[-1].rgb
    for x0, x1, y0, y1 in boxes:
        inside = fill[y0 + 2:y1 - 2, x0:x1 + 1]
        assert inside.mean() >= 0.9, f"細い縦棒が塗りに入らない: {inside.mean():.2f}"


def _shaded_ring_map(monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from telopscope import layers as layers_module

    similar = np.eye(8, dtype=bool)
    for a, b in ((1, 2), (2, 3), (1, 6), (6, 7)):
        similar[a, b] = similar[b, a] = True
    monkeypatch.setattr(layers_module._STATE, "similar", similar)
    lbl = np.full((120, 1500), 5, np.int32)
    letters = np.zeros(lbl.shape, bool)
    shaded = np.zeros(lbl.shape, bool)
    blob = np.zeros(lbl.shape, bool)
    for index, ring in enumerate((2, 2, 2, 2, 2, 3, 3, 3, 6, 6, 7, 4)):
        x = 40 + index * 120
        lbl[37:100, x - 3:x + 63] = ring
        lbl[40:97, x:x + 60] = 0
        letters[40:97, x:x + 60] = True
        if ring == 3:
            shaded[40:97, x:x + 60] = True
        if ring in (4, 7):
            blob[40:97, x:x + 60] = True
    return letters, shaded, blob, lbl


def test_letters_ringed_by_a_neighbouring_shade_of_the_majority_ring_stay_in_the_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    fill, shaded, blob, lbl = _shaded_ring_map(monkeypatch)
    kept = layers_module._consistent_components(fill, lbl, np.full(lbl.shape, 20.0, np.float32))
    assert kept[fill & ~shaded & ~blob].all(), "前提: 多数の色で囲まれた字は残る"
    assert kept[shaded].all(), "多数の字の周りの色に似た色で囲まれた字が塗りから落ちた"
    assert not kept[blob].any(), "多数の字の周りの色に似ていない色で囲まれた塊まで塗りに入った"


def _mixture_ring_map(monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    from telopscope import layers as layers_module

    colors = [(245, 31, 156), (233, 88, 147), (253, 249, 253), (243, 168, 200), (249, 140, 205), (120, 60, 160)]
    labs = [to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0] for c in colors]
    modes = [layers_module.Mode(lab=lab, rgb=np.asarray(c, np.float32), count=100) for lab, c in zip(labs, colors)]
    centers = np.stack(labs)
    monkeypatch.setattr(layers_module._STATE, "similar", np.linalg.norm(centers[:, None] - centers[None], axis=2) < 25)
    lbl = np.full((120, 1200), 5, np.int32)
    fill = np.zeros(lbl.shape, bool)
    bar = np.zeros(lbl.shape, bool)
    blob = np.zeros(lbl.shape, bool)
    for index, kind in enumerate(("letter",) * 6 + ("bar", "blob")):
        x = 40 + index * 120
        lbl[37:100, x - 3:x + 63] = 2
        lbl[40:97, x:x + 60] = 1 if kind == "blob" else 0
        fill[40:97, x:x + 60] = True
        if kind == "bar":
            lbl[37:100, x + 60:x + 63] = 4
            lbl[97:100, x:x + 20] = 4
            bar[40:97, x:x + 60] = True
        if kind == "blob":
            lbl[37:100, x + 60:x + 63] = 5
            lbl[97:100, x:x + 20] = 3
            blob[40:97, x:x + 60] = True
    return fill, bar, blob, lbl, modes


def test_edge_mixture_is_left_out_only_around_components_of_the_main_fill_color(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    fill, bar, blob, lbl, modes = _mixture_ring_map(monkeypatch)
    kept = layers_module._consistent_components(fill, lbl, np.full(lbl.shape, 20.0, np.float32), modes=modes)
    assert kept[fill & ~bar & ~blob].all(), "前提: 縁で囲まれた字は残る"
    assert kept[bar].all(), "塗りの色の細い線（周りの 3 割が輪郭のにじみ）が塗りから落ちた"
    assert not kept[blob].any(), "塗りに似た別の色の塊（周りの 1/4 が背景）が、にじみを数えない直しで塗りに入った"


def _sibling(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"_sibling_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offsets(dec) -> list:
    return list(getattr(dec, "offsets", None) or [None] * (len(dec.modes) - 1))


def _mains_and_copies(dec) -> tuple[list, list]:
    radii = getattr(dec, "radii", None)
    offsets = _offsets(dec)
    mains, copies = [], []
    for k in range(len(dec.modes) - 2, -1, -1):
        copied = radii is not None and k + 1 < len(radii) and offsets[k] is not None and radii[k] == radii[k + 1]
        (copies if copied else mains).append(dict(rgb=dec.modes[k].rgb, offset=offsets[k], radius=None if radii is None else radii[k], label=k))
    return mains, copies


def _offset_near(offset, dx: float, dy: float, tol: float = 1.5) -> bool:
    return offset is not None and abs(offset[0] - dx) <= tol and abs(offset[1] - dy) <= tol


def _label_share(rgb: np.ndarray, dec, label: int, hex_color: str, max_de: float = 15.0) -> float:
    want = to_lab(np.array([[[int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]]], np.uint8))[0, 0]
    picked = to_lab(rgb)[dec.labels == label]
    return float((np.linalg.norm(picked - want, axis=1) < max_de).mean()) if len(picked) else 0.0


def test_layers_behind_a_front_glyph_drawn_at_a_moved_position_are_all_read_with_their_offset() -> None:
    rgb, _ = _sibling("test_strata")._shift3()
    dec = decompose_candidates(rgb, top=1)[0]
    fill = dec.modes[-1].rgb
    assert fill[0] > 230 and fill[2] > 230 and 90 < fill[1] < 180, f"塗りは桃のはず: {fill.astype(int).tolist()}"
    mains, copies = _mains_and_copies(dec)
    assert len(mains) == 3, f"主の層は 黒・白・黒 の 3 つのはず: {[m['rgb'].astype(int).tolist() for m in mains]}"
    inner, white, outer = mains
    assert _is_color(inner["rgb"], "#000000", 15) and _is_color(white["rgb"], "#FFFFFF", 15) and _is_color(outer["rgb"], "#000000", 15), mains
    assert inner["offset"] is None, inner
    assert _offset_near(white["offset"], 6, 6) and _offset_near(outer["offset"], 6, 6), (white["offset"], outer["offset"])
    assert len(copies) == 1 and _is_color(copies[0]["rgb"], "#000000", 15) and _offset_near(copies[0]["offset"], 6, 6), copies
    assert copies[0]["radius"] == inner["radius"] and abs(inner["radius"] - 12) <= 1.5, (copies, inner)
    assert abs(white["radius"] - inner["radius"] - 18) <= 1.5 and abs(outer["radius"] - white["radius"] - 11) <= 1.5, mains
    assert _label_share(rgb, dec, white["label"], "#FFFFFF") >= 0.9, "白の層の印が、ずらした位置の白い帯に乗っていない"
    assert dec.rim_excess is None, dec.rim_excess


def test_dragged_black_layer_keeps_its_copy_and_the_thin_white_line_around_it_is_a_layer() -> None:
    rgb, _ = _sibling("test_strata")._retort()
    dec = decompose_candidates(rgb, top=1)[0]
    mains, copies = _mains_and_copies(dec)
    assert len(mains) == 3, f"主の層は 黄・黒・白 の 3 つのはず: {[m['rgb'].astype(int).tolist() for m in mains]}"
    yellow, black, line = mains
    assert _is_color(yellow["rgb"], "#FAF800", 15) and _is_color(black["rgb"], "#030100", 15) and _is_color(line["rgb"], "#F6F4F2", 15), mains
    assert all(m["offset"] is None for m in mains), mains
    assert len(copies) == 1 and _is_color(copies[0]["rgb"], "#030100", 15) and _offset_near(copies[0]["offset"], 8, 11), copies
    assert copies[0]["radius"] == black["radius"], (copies, black)
    assert abs(line["radius"] - black["radius"] - 4) <= 1.5, (line, black)
    assert dec.rim_excess is not None and _offset_near(dec.rim_excess, 8, 11), dec.rim_excess


def test_darker_copy_squeezed_between_two_layers_is_kept_with_its_colour_and_offset() -> None:
    rgb, _ = _sibling("test_strata")._host()
    dec = decompose_candidates(rgb, top=1)[0]
    mains, copies = _mains_and_copies(dec)
    assert len(mains) == 3, f"主の層は 白・暗い赤・白 の 3 つのはず: {[m['rgb'].astype(int).tolist() for m in mains]}"
    white, red, outer = mains
    assert _is_color(white["rgb"], "#FFFBF8", 15) and _is_color(red["rgb"], "#B5353B", 15) and _is_color(outer["rgb"], "#FFFBF8", 15), mains
    assert all(m["offset"] is None for m in mains), mains
    assert len(copies) == 1 and _is_color(copies[0]["rgb"], "#7E2527", 15) and _offset_near(copies[0]["offset"], 5, 6), copies
    assert copies[0]["radius"] == red["radius"], (copies, red)
    assert _label_share(rgb, dec, copies[0]["label"], "#7E2527") >= 0.8, "写しの印が、もっと暗い赤の帯に乗っていない"
    assert dec.rim_excess is not None and _offset_near(dec.rim_excess, 5, 6), dec.rim_excess


def _white_with_soft_drop_shadow() -> np.ndarray:
    width, height = 900, 240
    font = ImageFont.truetype(str(FONTS / "NotoSansJP-Bold.otf"), 140)
    image = Image.fromarray(_blocks_bg(width, height, 13, 90, 200)).convert("RGBA")
    shadow = Image.new("L", (width, height), 0)
    ImageDraw.Draw(shadow).text((34, 34), "それでいい", font=font, fill=255)
    layer = Image.new("RGBA", (width, height), (10, 10, 12, 255))
    layer.putalpha(shadow.filter(ImageFilter.GaussianBlur(3)))
    image.alpha_composite(layer)
    glyph = Image.new("L", (width, height), 0)
    ImageDraw.Draw(glyph).text((30, 30), "それでいい", font=font, fill=255)
    layer = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    layer.putalpha(glyph)
    image.alpha_composite(layer)
    return np.asarray(image.convert("RGB"))


def _soft_glow_pushed_one_way() -> np.ndarray:
    width, height = 900, 240
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 110)
    image = Image.fromarray(_blocks_bg(width, height, 17, 60, 110)).convert("RGBA")

    def mask_of(stroke: int, dx: int = 0, dy: int = 0) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).text((40 + dx, 40 + dy), "卵黄を使う", font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        return mask

    for color, stroke in (("#2D4E79", 22), ("#3478BA", 15)):
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(mask_of(stroke, 3, 5).filter(ImageFilter.GaussianBlur(3.5)))
        image.alpha_composite(layer)
    for stroke, color in ((7, "#F8FDFE"), (0, "#2293EB")):
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(mask_of(stroke))
        image.alpha_composite(layer)
    return np.asarray(image.convert("RGB"))


def test_readings_without_a_shifted_inner_layer_stay_as_they_were() -> None:
    hard = decompose_candidates(_outline_hard_shadow(), top=1)[0]
    assert len(hard.modes) == 2 and hard.rim_excess is not None, [m.rgb.astype(int).tolist() for m in hard.modes]
    assert all(o is None for o in _offsets(hard)), _offsets(hard)
    stripe = _sibling("test_effects").three_layers_stripe()
    three = decompose_candidates(np.clip(stripe, 0, 255).astype(np.uint8), top=1)[0]
    assert len(three.modes) == 4, [m.rgb.astype(int).tolist() for m in three.modes]
    assert all(o is None for o in _offsets(three)) and three.rim_excess is None, (_offsets(three), three.rim_excess)
    soft = decompose_candidates(_white_with_soft_drop_shadow(), top=1)[0]
    assert soft.modes[-1].rgb.min() > 230, soft.modes[-1].rgb
    assert len(soft.modes) == 1, [m.rgb.astype(int).tolist() for m in soft.modes]
    assert all(o is None for o in _offsets(soft)), _offsets(soft)
    glow = decompose_candidates(_soft_glow_pushed_one_way(), top=1)[0]
    assert len(glow.modes) == 2 and _is_color(glow.modes[0].rgb, "#F8FDFE", 10), [m.rgb.astype(int).tolist() for m in glow.modes]
    assert all(o is None for o in _offsets(glow)), _offsets(glow)
    assert all(getattr(dec, "radii", None) is None for dec in (hard, three, soft, glow)), "ずれた層の無い字が、向きごとの読みの層に替わった"


def _cut_pieces_map(monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from telopscope import layers as layers_module

    monkeypatch.setattr(layers_module._STATE, "similar", np.eye(8, dtype=bool))
    lbl = np.full((140, 900), 5, np.int32)
    fill = np.zeros(lbl.shape, bool)
    cut = np.zeros(lbl.shape, bool)
    blob = np.zeros(lbl.shape, bool)
    for index in range(6):
        x = 200 + index * 80
        lbl[34:106, x - 6:x + 16] = 2
        lbl[40:100, x:x + 10] = 0
        fill[40:100, x:x + 10] = True
    for index in range(2):
        x = 700 + index * 80
        lbl[54:140, x - 6:x + 16] = 2
        lbl[60:140, x:x + 10] = 0
        cut[60:140, x:x + 10] = True
    lbl[24:116, 0:46] = 2
    lbl[30:110, 0:40] = 0
    blob[30:110, 0:40] = True
    edge = np.zeros(lbl.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    return fill, cut, blob, lbl, edge


def test_edge_blob_much_thicker_than_the_strokes_is_not_added_as_a_cut_glyph(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    fill, cut, blob, lbl, edge = _cut_pieces_map(monkeypatch)
    added = layers_module._cut_own_fills(fill, ndi.distance_transform_edt(~fill), lbl, edge, [0], 2)
    assert added[cut].all(), "端で切れた、今の塗りと同じ太さの字の切れ端が塗りに足されない"
    assert not added[blob].any(), f"字の線より太い、端に触れた塊が塗りに足された: {int(added[blob].sum())}px"


def _white_in_dark_halo(stroke: int, blur: float | None) -> np.ndarray:
    width, height = 900, 300
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 150)
    base = 70 + 30 * np.indices((height, width))[1] / width
    noise = np.random.default_rng(4).normal(0, 3, (height, width, 3))
    image = Image.fromarray(np.clip(np.dstack([base, base + 2, base + 5]) + noise, 0, 255).astype(np.uint8)).convert("RGBA")

    def mask_of(grow: int) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).text((width // 2, height // 2), "なんだ", font=font, fill=255, anchor="mm", stroke_width=grow, stroke_fill=255)
        return mask

    halo = mask_of(stroke)
    for alpha, color in ((halo if blur is None else halo.filter(ImageFilter.GaussianBlur(blur)), "#000000"), (mask_of(0), "#FFFFFF")):
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(alpha)
        image.alpha_composite(layer)
    return np.asarray(image.convert("RGB"))


def test_dark_halo_whose_outer_edge_fades_is_a_glow_and_not_a_border() -> None:
    soft = decompose_candidates(_white_in_dark_halo(28, 3.0), top=1)[0]
    assert soft.modes[-1].rgb.min() > 230, soft.modes[-1].rgb
    assert len(soft.modes) == 1 and soft.rim_total is None, (
        f"外の端がぼけて消える黒い広がりを縁に読んだ: {[m.rgb.astype(int).tolist() for m in soft.modes]} 幅 {soft.rim_total}")
    hard = decompose_candidates(_white_in_dark_halo(28, None), top=1)[0]
    assert len(hard.modes) == 2 and hard.modes[0].rgb.max() < 30, [m.rgb.astype(int).tolist() for m in hard.modes]


def _two_borders_in_a_white_glow() -> np.ndarray:
    width, height = 900, 260
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 130)
    image = Image.fromarray(_blocks_bg(width, height, 21, 90, 150, cell=40)).convert("RGBA")

    def mask_of(grow: int) -> Image.Image:
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).text((width // 2, height // 2), "一緒やん", font=font, fill=255, anchor="mm", stroke_width=grow, stroke_fill=255)
        return mask

    for alpha, color in ((mask_of(20).filter(ImageFilter.GaussianBlur(3.5)), "#D8D4D2"), (mask_of(14), "#030000"),
                         (mask_of(8), "#F3E13C"), (mask_of(0), "#F01410")):
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(alpha)
        image.alpha_composite(layer)
    return np.asarray(image.convert("RGB"))


def test_white_glow_outside_two_sharp_borders_is_not_read_as_more_borders() -> None:
    dec = decompose_candidates(_two_borders_in_a_white_glow(), top=1)[0]
    got = [m.rgb.astype(int).tolist() for m in dec.modes]
    assert _is_color(dec.modes[-1].rgb, "#F01410", 15), got
    assert len(dec.modes) == 3 and _is_color(dec.modes[0].rgb, "#030000", 15) and _is_color(dec.modes[1].rgb, "#F3E13C", 15), (
        f"外へぼけて消える白い光を縁の層に足した: {got}")


def _white_glyph_on_light_art(text: str = "いいだろしがよ", on: int = 4, width: int = 900, height: int = 190,
                              halo_alpha: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    font = ImageFont.truetype(str(FONTS / "NotoSansJP-Bold.otf"), 110)
    rng = np.random.default_rng(7)
    blocks = rng.integers(60, 160, (height // 40 + 1, width // 40 + 1, 3))
    bg = np.asarray(Image.fromarray(np.repeat(np.repeat(blocks, 40, axis=0), 40, axis=1)[:height, :width].astype(np.uint8))
                    .filter(ImageFilter.GaussianBlur(6))).astype(np.float32)
    edges = [30 + int(font.getlength(text[:k])) for k in range(len(text) + 1)]
    x0, x1 = edges[on], edges[on + 1]
    bg[:, x0 - 12:x1 + 12] = (172, 170, 180)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((30, 30), text, font=font, fill=255)
    halo = Image.new("L", (width, height), 0)
    ImageDraw.Draw(halo).text((30, 30), text, font=font, fill=255, stroke_width=3, stroke_fill=255)
    alpha = np.asarray(halo.filter(ImageFilter.GaussianBlur(2.0))).astype(np.float32)[..., None] / 255.0 * halo_alpha
    halos = [(20, 12, 60), (70, 10, 30), (10, 50, 30), (60, 50, 10), None, (10, 40, 70), (50, 10, 60)]
    for k, color in enumerate(halos[:len(text)]):
        if color is None:
            continue
        lo = (edges[k] + edges[k - 1]) // 2 if k else 0
        hi = (edges[k + 1] + edges[k + 2]) // 2 if k + 2 < len(edges) else width
        bg[:, lo:hi] = bg[:, lo:hi] * (1 - alpha[:, lo:hi]) + np.asarray(color, np.float32) * alpha[:, lo:hi]
    ink = np.asarray(mask).astype(np.float32)[..., None] / 255.0
    rgb = np.clip(bg * (1 - ink) + 255.0 * ink, 0, 255).astype(np.uint8)
    target = np.zeros(rgb.shape[:2], bool)
    target[:, x0:x1] = np.asarray(mask)[:, x0:x1] >= 128
    return rgb, target


def test_white_glyph_on_flat_light_art_stays_in_the_fill() -> None:
    rgb, target = _white_glyph_on_light_art()
    dec = decompose_candidates(rgb, top=1)[0]
    assert _is_color(dec.modes[-1].rgb, "#FFFFFF", 10), f"前提: 塗りは白: {dec.modes[-1].rgb.astype(int).tolist()}"
    fill = dec.labels == len(dec.modes) - 1
    covered = float((fill & target).sum() / target.sum())
    assert covered >= 0.9, f"淡い灰色の平らな絵の上の白い字が塗りから外れた（字の画素の {covered:.0%} だけ塗り）"


def _dakuten_cut_by_the_top_edge(text: str = "つづくつづくよ", lift: int = 8, cut: int = 6, width: int = 900,
                                 height: int = 240) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 110)
    rng = np.random.default_rng(7)
    blocks = rng.integers(60, 160, (height // 40 + 1, width // 40 + 1, 3))
    bg = np.asarray(Image.fromarray(np.repeat(np.repeat(blocks, 40, axis=0), 40, axis=1)[:height, :width].astype(np.uint8))
                    .filter(ImageFilter.GaussianBlur(6))).astype(np.float32)
    edges = [30 + int(font.getlength(text[:k])) for k in range(len(text) + 1)]
    full = Image.new("L", (width, height), 0)
    bare = Image.new("L", (width, height), 0)
    for k, char in enumerate(text):
        base = unicodedata.normalize("NFD", char)[0]
        y = 50 - (lift if base != char else 0)
        ImageDraw.Draw(full).text((edges[k], y), char, font=font, fill=255)
        ImageDraw.Draw(bare).text((edges[k], y), base, font=font, fill=255)
    ink_u8 = np.asarray(full)
    marks_all = (ink_u8.astype(int) - np.asarray(bare).astype(int)) >= 128
    halo = np.asarray(full.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2.0)))
    halo = halo.astype(np.float32)[..., None] / 255.0 * 0.6
    colors = [(20, 12, 60), (70, 10, 30), (10, 50, 30), (60, 50, 10), (40, 20, 20), (10, 40, 70), (50, 10, 60)]
    for k, color in enumerate(colors[:len(text)]):
        lo = edges[k] if k else 0
        hi = edges[k + 1] if k + 1 < len(text) else width
        bg[:, lo:hi] = bg[:, lo:hi] * (1 - halo[:, lo:hi]) + np.asarray(color, np.float32) * halo[:, lo:hi]
    ink = ink_u8.astype(np.float32)[..., None] / 255.0
    rgb = np.clip(bg * (1 - ink) + 255.0 * ink, 0, 255).astype(np.uint8)
    top = int(np.nonzero(marks_all.any(axis=1))[0][0]) + cut
    body = (ink_u8 >= 128) & ~marks_all
    return np.ascontiguousarray(rgb[top:]), marks_all[top:], body[top:]


def test_dakuten_cut_by_the_top_edge_stays_in_the_fill() -> None:
    rgb, marks, body = _dakuten_cut_by_the_top_edge()
    assert marks[0].any() and not body[:3].any(), "前提: 切り抜きの上の端で切れるのは濁点だけ"
    dec = decompose_candidates(rgb, top=1)[0]
    assert _is_color(dec.modes[-1].rgb, "#FFFFFF", 10), f"前提: 塗りは白: {dec.modes[-1].rgb.astype(int).tolist()}"
    fill = dec.labels == len(dec.modes) - 1
    assert float((fill & body).sum() / body.sum()) >= 0.9, "前提: 濁点の無い字の形は塗り"
    covered = float((fill & marks).sum() / marks.sum())
    assert covered >= 0.8, f"切り抜きの上の端で切れた濁点が塗りから外れた（濁点の画素の {covered:.0%} だけ塗り）"


def test_cut_white_pieces_of_the_art_are_not_added_as_dakuten(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    monkeypatch.setattr(layers_module._STATE, "similar", np.eye(4, dtype=bool))
    lbl = np.full((160, 900), 1, np.int32)
    fill = np.zeros(lbl.shape, bool)
    for index in range(6):
        x = 100 + index * 110
        fill[20:140, x:x + 14] = True
        fill[20:34, x:x + 80] = True
    grad = np.zeros(lbl.shape, np.float32)
    grad[_dilated(fill) & ~fill] = 25.0
    pieces = {}
    for name, (y0, y1, x0, x1, sharp) in {"dakuten": (0, 12, 160, 172, 25.0), "blurry": (148, 160, 236, 248, 4.0),
                                          "far": (0, 12, 860, 872, 25.0)}.items():
        piece = np.zeros(lbl.shape, bool)
        piece[y0:y1, x0:x1] = True
        lbl[piece] = 0
        grad[_dilated(piece) & ~piece & ~fill] = sharp
        pieces[name] = piece
    lbl[fill] = 0
    edge = np.zeros(lbl.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    added = layers_module._rescue_cut_pieces(fill, lbl, [0], edge, grad)
    assert added[pieces["dakuten"]].all(), "端で切れた、字のすぐ上の鋭い小片が塗りに足されない"
    assert not added[pieces["blurry"]].any(), "端で切れた、輪郭のぼけた絵の白が塗りに足された"
    assert not added[pieces["far"]].any(), "端で切れた、字から離れた白い物が塗りに足された"


def _dilated(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    return ndi.binary_dilation(mask)


def test_mixed_fill_still_gives_way_to_the_pure_fill_inside_after_its_faded_border_is_cut() -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    colors = [(254, 254, 254), (216, 198, 196), (17, 5, 33)]
    modes = [layers_module.Mode(lab=to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0], rgb=np.asarray(c, np.float32), count=100)
             for c in colors]
    mixed = np.zeros((40, 80), bool)
    mixed[5:35, 5:75] = True
    pure = np.zeros_like(mixed)
    pure[8:32, 8:72] = True
    dist = ndi.distance_transform_edt(~mixed)

    def entry(i, fill, faded):
        return ((1.0, 1.0), i, fill, dist, None, [], None, [], None, fill, faded)

    cut = layers_module._prefer_pure_fill([entry(1, mixed, [[2, 1, 3]]), entry(0, pure, [])], modes)
    assert cut[0][1] == 0, "ぼけた縁を外した混ざりの塗りが、内側の白い塗りより前に残った"
    kept = layers_module._prefer_pure_fill([entry(1, mixed, []), entry(0, pure, [])], modes)
    assert kept[0][1] == 1, "前提: 縁の色が無い時は並びを変えない"


def test_darker_fill_does_not_give_way_to_a_lighter_shade_that_is_not_between_it_and_the_border() -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    colors = [(46, 34, 22), (246, 251, 252), (27, 25, 24)]
    modes = [layers_module.Mode(lab=to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0], rgb=np.asarray(c, np.float32), count=100)
             for c in colors]
    dark = np.zeros((40, 80), bool)
    dark[5:35, 5:75] = True
    brown = np.zeros_like(dark)
    brown[8:32, 8:72] = True
    dist = ndi.distance_transform_edt(~dark)

    def entry(i, fill, runs):
        return ((1.0, 1.0), i, fill, dist, None, runs, None, [], None, fill, [])

    order = layers_module._prefer_pure_fill([entry(2, dark, [[1, 0, 7]]), entry(0, brown, [[1, 0, 7]])], modes)
    assert order[0][1] == 2, "白い縁より遠い側の黒い塗りを、茶色と白の混ざりとみなして茶色に譲った"
    modes[0] = layers_module.Mode(lab=to_lab(np.uint8([[[21, 19, 31]]]))[0, 0], rgb=np.float32([21, 19, 31]), count=100)
    order = layers_module._prefer_pure_fill([entry(2, dark, [[1, 0, 7]]), entry(0, brown, [[1, 0, 7]])], modes)
    assert order[0][1] == 2, "白の縁の側へほとんど寄っていない同じ黒の揺れを、混ざりとみなして譲った"


def _counters_first(every_letter_has_a_counter: bool) -> list:
    from scipy import ndimage as ndi

    from telopscope.layers import _prefer_holed_fill

    letters = np.zeros((120, 700), bool)
    counters = np.zeros_like(letters)
    for k in range(5):
        x = 30 + k * 130
        letters[20:100, x:x + 80] = True
        if k < 2 or every_letter_has_a_counter:
            letters[45:75, x + 25:x + 55] = False
            counters[50:70, x + 30:x + 50] = True
    read_as_border = ((10.0, 1.0), 0, counters, ndi.distance_transform_edt(~counters), None, [[1, 1, 26]])
    read_as_fill = ((5.0, 1.0), 1, letters, ndi.distance_transform_edt(~letters), None, [])
    return _prefer_holed_fill([read_as_border, read_as_fill])


def test_counters_read_as_the_fill_give_way_to_the_letters_around_them() -> None:
    got = _counters_first(every_letter_has_a_counter=False)
    assert got[0][1] == 1, "字の穴を塗り、穴の無い字の線まで縁と読んだ候補が 1 位に残った"


def test_fill_ringed_by_every_component_of_its_border_stays_first() -> None:
    got = _counters_first(every_letter_has_a_counter=True)
    assert got[0][1] == 0, "縁のどの成分も塗りを囲む時は並びを変えない"


def test_dark_strokes_keep_the_fill_when_white_rings_inside_their_counters_hold_no_stroke() -> None:
    from scipy import ndimage as ndi

    from telopscope.layers import _prefer_holed_fill

    strokes = np.zeros((140, 560), bool)
    for k in range(4):
        x = 30 + k * 130
        strokes[20:120, x:x + 100] = True
        for cy in (28, 74):
            for cx in (x + 8, x + 54):
                strokes[cy:cy + 38, cx:cx + 38] = False
    dist = ndi.distance_transform_edt(~strokes)
    white = (dist > 0) & (dist <= 6)
    dark = ((10.0, 1.0), 0, strokes, dist, None, [[1, 0, 6], [2, 7, 15]])
    as_white = ((5.0, 1.0), 1, white, ndi.distance_transform_edt(~white), None, [])
    assert _prefer_holed_fill([dark, as_white])[0][1] == 0, "黒い線の縁の白い輪を、穴に線を持たないからと塗りに選び直した"


def test_letters_whose_outline_ring_is_taken_for_the_fill_are_not_its_border() -> None:
    from scipy import ndimage as ndi

    from telopscope.layers import _explained
    lbl = np.full((80, 80), 2, np.int32)
    lbl[14:66, 14:66] = 3
    fill = np.zeros(lbl.shape, bool)
    fill[20:60, 20:60] = True
    fill[26:54, 26:54] = False
    lbl[fill] = 0
    lbl[27:53, 27:53] = 1
    dist = ndi.distance_transform_edt(~fill)
    enclosed = ndi.binary_fill_holes(fill) & ~fill
    assert _explained([3, 0, 6], dist, lbl, lbl == 3, enclosed) >= 0.6, "前提: 輪の外の縁は帯に収まる"
    assert _explained([1, 0, 14], dist, lbl, lbl == 1, enclosed) == 0.0, "縁取りの輪を塗りとした時、輪の中の字が縁として残った"


def test_thin_strokes_with_blended_gaps_between_them_stay_in_the_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    monkeypatch.setattr(layers_module._STATE, "similar", np.eye(5, dtype=bool))
    lbl = np.zeros((120, 1500), np.int32)
    letters = np.zeros(lbl.shape, bool)
    for index in range(10):
        x = 40 + index * 120
        letters[40:97, x:x + 60] = True
    strokes = np.zeros(lbl.shape, bool)
    for index in range(4):
        y = 30 + index * 7
        strokes[y:y + 4, 1300:1340] = True
        if index:
            lbl[y - 3:y, 1300:1340] = 4
    fill = letters | strokes
    lbl[fill] = 1
    kept = layers_module._consistent_components(fill, lbl, np.full(lbl.shape, 20.0, np.float32))
    assert kept[letters].all(), "前提: 白で囲まれた字は残る"
    assert kept[strokes].all(), "細い線の間のすき間(白と字の色の中間色)を周りの色に数え、「言」の横線が塗りから落ちた"


def test_tiny_specks_do_not_outvote_the_letters_ringed_by_the_same_border(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    monkeypatch.setattr(layers_module._STATE, "similar", np.eye(6, dtype=bool))
    lbl = np.full((120, 1000), 5, np.int32)
    letters = np.zeros(lbl.shape, bool)
    for index in range(5):
        x = 40 + index * 120
        lbl[37:100, x - 3:x + 63] = 2
        lbl[40:97, x:x + 60] = 0
        letters[40:97, x:x + 60] = True
    specks = np.zeros(lbl.shape, bool)
    for index in range(10):
        x = 20 + index * 40
        lbl[4:16, x - 4:x + 2] = 3
        lbl[4:16, x + 2:x + 8] = 4
        specks[8:12, x:x + 4] = True
    fill = letters | specks
    lbl[specks] = 0
    kept = layers_module._consistent_components(fill, lbl, np.full(lbl.shape, 20.0, np.float32))
    assert kept[letters].all(), "前提: 縁で囲まれた字は残る"
    assert not kept[specks].any(), "背景の小さな粒が数で字の多数決を崩し、塗りに残った"


def test_fill_pieces_outside_the_inner_border_are_dropped_when_there_are_two_borders() -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    letters = np.zeros((80, 240), bool)
    for x in (20, 60, 100):
        letters[30:50, x:x + 20] = True
    d = ndi.distance_transform_edt(~letters)
    lbl = np.full(letters.shape, 3, np.int32)
    lbl[(d > 0) & (d <= 4)] = 1
    lbl[(d > 4) & (d <= 10)] = 2
    pocket = np.zeros(letters.shape, bool)
    pocket[38:42, 48:52] = True
    stray = np.zeros(letters.shape, bool)
    stray[38:42, 200:204] = True
    fill = letters | pocket | stray
    lbl[fill] = 0
    kept = layers_module._drop_pockets(fill, [[1, 0, 4], [2, 4, 10]], lbl)
    assert kept[letters].all(), "前提: 内側の縁に囲まれ、その外に外側の縁が続く字は残る"
    assert not kept[pocket].any(), "内側の縁を挟まず外側の縁にじかに囲まれた、行の間の背景のすき間が塗りに残った"
    assert not kept[stray].any(), "縁の無い所の暗い粒が塗りに残った"
    assert layers_module._drop_pockets(fill, [[1, 0, 2], [2, 2, 10]], lbl) is fill, "内側の縁が細すぎる時は外さない"


def test_letter_strokes_merged_behind_a_thin_rim_around_their_holes_are_not_a_border(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    monkeypatch.setattr(layers_module, "_STATE", type("S", (), {"similar": np.eye(3, dtype=bool)})())
    lbl = np.full((60, 200), 1, np.int32)
    hole = np.zeros(lbl.shape, bool)
    hole[25:35, 20:30] = True
    rim = ndi.binary_dilation(hole, iterations=2) & ~hole
    lbl[hole] = 0
    lbl[rim] = 2
    dist = ndi.distance_transform_edt(~hole)
    modes = [type("M", (), {"lab": np.array(v, float)})() for v in ((95.0, 0.0, 10.0), (55.0, 70.0, 50.0), (50.0, 65.0, 45.0))]
    wide = {}
    merged = layers_module._merge_runs([[2, 0, 2], [1, 2, 12]], modes, 0, wide=wide)
    assert merged == [[2, 0, 12, 2]], "前提: 2px の暗い赤と赤い字の線は 1 つの縁にまとまる"
    assert layers_module._explained(merged[0], dist, lbl, lbl > 0) >= 0.6, "前提: 暗い赤だけなら帯に収まって見える"
    share = layers_module._explained_merged(merged[0], wide, dist, lbl, lbl > 0)
    assert share < 0.6, "字の穴を塗りとした候補で、帯の外まで続く赤い字の線を縁として残した"


def _black_text_with_ringed_pockets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = _stroked_text("自由じゃなくて", 110, "#121212", "#FBFBFB", 9, bg_range=(70, 170), width=1000, height=260).copy()
    yy, xx = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    pockets = np.zeros(rgb.shape[:2], bool)
    for cx in (300, 600):
        r = np.hypot(yy - 218, xx - cx)
        rgb[r <= 38] = (251, 251, 251)
        rgb[r <= 29] = (110, 50, 10)
        pockets |= r <= 29
    letters = np.asarray(_stroked_text("自由じゃなくて", 110, "#FFFFFF", "#000000", 0, bg_range=(0, 1), width=1000, height=260))[..., 0] > 128
    return rgb, letters, pockets


def test_gradient_that_adds_only_pieces_apart_from_the_fill_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    rgb, letters, pockets = _black_text_with_ringed_pockets()
    original = layers_module._gradient_group

    def group(i, fill, links, lbl, cand, flat):
        members, region = original(i, fill, links, lbl, cand, flat)
        extra = sorted(set(np.unique(lbl[pockets]).tolist()) - {-1} - set(members))
        return sorted(set(members) | set(extra)), region | (pockets & cand)

    monkeypatch.setattr(layers_module, "_gradient_group", group)
    dec = decompose_candidates(rgb, top=1)[0]
    fill = dec.labels == len(dec.modes) - 1
    assert _is_color(dec.modes[-1].rgb, "#121212", 15), f"前提: 塗りは黒: {dec.modes[-1].rgb.astype(int).tolist()}"
    assert float((fill & letters).sum() / letters.sum()) >= 0.9, "前提: 黒い字は塗りに入る"
    assert (fill & pockets).sum() < 0.05 * pockets.sum(), (
        "グラデのまとめが字の中に何も足さず、白い縁に囲まれた離れた影のすき間だけを足したのに、その候補を塗りにした")


def test_soft_inner_edge_of_the_fill_gets_its_share_from_the_blend() -> None:
    import cv2
    from scipy import ndimage as ndi

    from telopscope.fit import fill_alpha

    width, height = 900, 200
    font = ImageFont.truetype(str(FONTS / "NotoSerifJP-Black.otf"), 110)
    image = Image.new("RGBA", (width, height), (120, 140, 90, 255))
    truth = None
    for stroke, color in ((10, "#000000"), (0, "#EE140D")):
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).text((30, 30), "機嫌悪く", font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        layer = Image.new("RGBA", (width, height), color)
        layer.putalpha(mask)
        image.alpha_composite(layer)
        truth = np.asarray(mask, np.float32) / 255
    # 動画のコマのように少しぼける（塗りと縁の境目の画素が混ざりの色になり、塗りの層にも入る）
    rgb = np.ascontiguousarray(cv2.GaussianBlur(np.asarray(image.convert("RGB")), (0, 0), 0.6))
    truth = cv2.GaussianBlur(truth, (0, 0), 0.6)
    best = decompose_candidates(rgb, top=1)[0]
    alpha = fill_alpha(rgb, best)
    edge = ndi.binary_dilation(truth > 0.5) & ~ndi.binary_erosion(truth > 0.5)
    err = float(np.abs(alpha - truth)[edge].mean())
    assert err < 0.01, f"塗りの層に入った境目の混ざりの画素を塗り 1 としていた（輪郭が外へ太る）: {err:.4f}"


def test_merged_run_is_judged_faded_by_the_color_of_its_wide_member(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from telopscope import layers as layers_module

    modes = [SimpleNamespace(lab=np.array([v, 0.0, 0.0], np.float32)) for v in (10.0, 80.0, 97.0, 70.0)]
    monkeypatch.setattr(layers_module, "_fades_out", lambda lab, fill, color_lab, end, max_dist, ends=None: float(color_lab[0]) == 80.0)
    runs = [[1, 1, 8, 2], [3, 8, 17]]
    assert layers_module._cut_faded_runs(runs, None, None, modes, 30) == [], "前提: 1px の中間色の色で見ると薄れて見える"
    kept = layers_module._cut_faded_runs(runs, None, None, modes, 30, {(1, 1): 2})
    assert kept == runs, "1px の中間色に幅のある白い縁をまとめた区間を、中間色の色で薄れたと見て縁ごと捨てた"


def test_inner_edge_next_to_a_thin_blend_ring_stays_solid_fill() -> None:
    from telopscope.fit import fill_alpha
    from telopscope.layers import LayerDecomposition, Mode

    yy, xx = np.mgrid[:60, :60]
    r = np.hypot(yy - 30, xx - 30)
    fill = r < 15
    inner = fill & (r >= 14)
    rgb = np.full((60, 60, 3), 250, np.uint8)
    rgb[fill] = (20, 107, 226)
    rgb[inner] = (40, 120, 228)

    def decomposition(ring, ring_rgb):
        rgb[ring] = ring_rgb
        labels = np.full(fill.shape, -1, np.int32)
        labels[ring] = 0
        labels[fill] = 1
        modes = [Mode(lab=to_lab(np.array([[c]], np.uint8))[0, 0], rgb=np.array(c, float), count=1) for c in (ring_rgb, (20, 107, 226))]
        return LayerDecomposition(modes=modes, labels=labels, outside=labels < 0, rejected=[])

    thin = fill_alpha(rgb, decomposition((r >= 15) & (r < 16), (94, 143, 205)))
    assert float(thin[inner].min()) == 1.0, "塗りと背景の中間色の細い輪(縁でない)を相手に、塗りの内側の輪郭の割合を下げた"
    wide = fill_alpha(rgb, decomposition((r >= 15) & (r < 22), (250, 250, 250)))
    assert float(wide[inner].mean()) < 0.95, "前提: 幅のある縁の隣では、内側の輪郭も混ざりから割合を出す"


def test_fill_split_into_two_shades_by_compression_gives_way_to_the_one_color_between_them() -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    colors = [(20, 104, 241), (30, 107, 201), (22, 106, 225), (251, 251, 251)]
    modes = [layers_module.Mode(lab=to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0], rgb=np.asarray(c, np.float32), count=100)
             for c in colors]
    whole = np.zeros((40, 80), bool)
    whole[5:35, 5:75] = True
    core = ndi.binary_erosion(whole, iterations=2)
    dist = ndi.distance_transform_edt(~core)

    def entry(i, fill, runs, group=None):
        return ((1.0, 1.0), i, fill, dist, None, runs, group, [], None, fill, [])

    order = layers_module._prefer_unsplit_fill([entry(0, core, [[1, 0, 2]]), entry(2, whole, [])], modes)
    assert order[0][1] == 2, "JPEG で 2 つの青に割れた塗りを、塗りと 2px の縁と読んだまま残した"
    order = layers_module._prefer_unsplit_fill([entry(0, core, [[3, 0, 2]]), entry(2, whole, [])], modes)
    assert order[0][1] == 0, "前提: 縁が白で、候補の色が塗りと縁の間に無い時は並びを変えない"
    order = layers_module._prefer_unsplit_fill([entry(0, core, [[1, 0, 2]]), entry(2, whole, [], group=[0, 1, 2])], modes)
    assert order[0][1] == 0, "前提: グラデをまとめた塗りは、塗りと縁を合わせた物になりうるので比べない"


def test_pure_fill_that_covers_only_part_of_the_fill_does_not_take_its_place() -> None:
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    colors = [(243, 213, 117), (218, 178, 88), (59, 35, 8)]
    modes = [layers_module.Mode(lab=to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0], rgb=np.asarray(c, np.float32), count=100)
             for c in colors]
    whole = np.zeros((40, 200), bool)
    whole[5:35, 5:45] = whole[5:35, 55:95] = whole[5:35, 105:145] = whole[5:35, 155:195] = True
    part = whole.copy()
    part[:, :50] = False
    dist = ndi.distance_transform_edt(~whole)

    def entry(i, fill):
        return ((1.0, 1.0), i, fill, dist, None, [[2, 0, 6]], None, [], None, fill, [])

    order = layers_module._prefer_pure_fill([entry(1, whole), entry(0, part)], modes)
    assert order[0][1] == 1, "金のグラデの中間色を明るい金と縁の混ざりとみなし、字を 1 つ欠いた明るい金の候補に譲った"
    order = layers_module._prefer_pure_fill([entry(1, whole), entry(0, whole.copy())], modes)
    assert order[0][1] == 0, "前提: 塗りの全体を覆う内側の候補には今までどおり譲る"


def test_pure_fill_cover_counts_only_pieces_inside_the_innermost_border() -> None:
    from telopscope import layers as layers_module

    fill = np.zeros((40, 60), bool)
    fill[10:30, 5:25] = True
    fill[12:20, 45:53] = True
    own = np.zeros_like(fill)
    own[7:33, 2:28] = True
    own &= ~fill
    fill_k = np.zeros_like(fill)
    fill_k[15:25, 10:20] = True
    assert layers_module._piece_cover(fill, fill_k) < layers_module.PURE_FILL_COVER, "前提: 縁を見ない時は縁の外の背景のかけらも塗りの面積に数える"
    assert layers_module._piece_cover(fill, fill_k, own) == 1.0, "縁に囲まれていない背景のかけらまで覆いに数え、本当の黒い塗りへ入れ替えなかった(JPEG の画像)"


def test_wide_background_run_just_inside_the_dropped_background_is_dropped_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    similar = np.eye(4, dtype=bool)
    similar[2, 3] = similar[3, 2] = True
    monkeypatch.setattr(layers_module._STATE, "similar", similar)
    dist = np.zeros((10, 10))
    lbl = np.zeros((10, 10), np.int32)
    edge = np.zeros((10, 10), bool)
    runs, _ = layers_module._drop_background_run([[1, 2, 8], [2, 16, 58], [3, 58, 60]], dist, lbl, edge, 60)
    assert runs == [[1, 2, 8]], "縁の外の木目 42px を縁に残した(縁が背景全体に広がった)"
    runs, _ = layers_module._drop_background_run([[1, 2, 8], [2, 16, 26], [3, 26, 60]], dist, lbl, edge, 60)
    assert runs == [[1, 2, 8], [2, 16, 26]], "前提: 測る範囲の半分に届かない区間は今までどおり残す"


def test_thin_outer_ring_of_the_dropped_background_color_is_dropped_with_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    similar = np.eye(5, dtype=bool)
    for a, b in ((0, 2), (0, 4), (2, 4)):
        similar[a, b] = similar[b, a] = True
    monkeypatch.setattr(layers_module._STATE, "similar", similar)
    dist = np.zeros((10, 10))
    lbl = np.zeros((10, 10), np.int32)
    edge = np.zeros((10, 10), bool)
    tail = [[4, 20, 25], [2, 25, 54], [4, 54, 60]]
    runs, _ = layers_module._drop_background_run([[3, 1, 7], [1, 9, 15], [0, 18, 20]] + tail, dist, lbl, edge, 60)
    assert runs == [[3, 1, 7], [1, 9, 15]], "縁の外の背景と同じ色の 2px の輪を縁に残し、文字の枠を広げた(JPEG の画像)"
    runs, _ = layers_module._drop_background_run([[3, 1, 7], [1, 9, 15], [0, 16, 20]] + tail, dist, lbl, edge, 60)
    assert runs == [[3, 1, 7], [1, 9, 15], [0, 16, 20]], "前提: 太さのある外の縁は今までどおり残す"


def test_border_edge_against_a_close_color_is_sharp_enough_for_its_small_step() -> None:
    from telopscope import layers as layers_module

    yy, xx = np.mgrid[0:40, 0:40]
    dist = np.maximum(np.abs(yy - 20), np.abs(xx - 20)).astype(np.float32)
    grad = np.where((dist > 5) & (dist <= 7), 5.0, 1.0).astype(np.float32)
    lab = lambda l: np.asarray([l, 10.0, 20.0], np.float32)
    modes = [layers_module.Mode(lab=lab(l), rgb=np.zeros(3, np.float32), count=0) for l in (80.0, 20.0, 32.0, 70.0, 21.5)]
    runs = [[1, 1, 6]]
    assert layers_module._sharp_runs(runs, dist, grad) == [], "前提: 色差を見ない時は鋭さ 5 の外周を捨てる"
    assert layers_module._sharp_runs(runs, dist, grad, modes=modes, outside=2) == runs, "外の色との差が小さい縁(焦げ茶の縁と木目)を鋭くないとして捨てた"
    assert layers_module._sharp_runs(runs, dist, grad, modes=modes, outside=3) == [], "外の色との差が大きいのにぼけた外周まで残した"
    grad = np.where((dist > 5) & (dist <= 7), 1.3, 1.0).astype(np.float32)
    assert layers_module._sharp_runs(runs, dist, grad, modes=modes, outside=4) == [], "外とほぼ同じ色の区間(暗い背景)を、色差がほぼ 0 なので鋭さもほぼ 0 でよいとして残した"


def test_background_colors_that_alternate_inside_the_dropped_background_are_dropped_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    similar = np.eye(6, dtype=bool)
    similar[0, 2] = similar[2, 0] = True
    monkeypatch.setattr(layers_module._STATE, "similar", similar)
    dist = np.zeros((10, 10))
    lbl = np.zeros((10, 10), np.int32)
    edge = np.zeros((10, 10), bool)
    runs, _ = layers_module._drop_background_run([[5, 1, 6], [2, 6, 21], [0, 21, 30], [2, 30, 40], [0, 40, 60]], dist, lbl, edge, 60)
    assert runs == [[5, 1, 6]], "背景の木目の縞(背景と交互に出る色)の細い区間を縁に残した(縁が木目に吸われた)"
    runs, _ = layers_module._drop_background_run([[5, 1, 6], [0, 40, 60]], dist, lbl, edge, 60)
    assert runs == [[5, 1, 6]], "前提: 背景の外の一番内側の縁は残す"


def test_wide_run_right_outside_the_fill_is_kept_when_no_border_would_remain(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    similar = np.eye(4, dtype=bool)
    similar[0, 1] = similar[1, 0] = True
    monkeypatch.setattr(layers_module._STATE, "similar", similar)
    dist = np.zeros((10, 10))
    lbl = np.zeros((10, 10), np.int32)
    edge = np.zeros((10, 10), bool)
    runs, _ = layers_module._drop_background_run([[3, 1, 2], [0, 2, 33], [1, 33, 60]], dist, lbl, edge, 60)
    assert runs == [[3, 1, 2], [0, 2, 33]], "縁を含む広い区間まで背景として捨て、1px の中間色しか残さなかった(縁が消えた)"


def test_border_left_after_dropping_a_wide_background_is_kept_when_its_color_ends_at_the_band(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    similar = np.eye(4, dtype=bool)
    similar[0, 1] = similar[1, 0] = True
    monkeypatch.setattr(layers_module._STATE, "similar", similar)
    yy, xx = np.mgrid[0:140, 0:140]
    dist = np.maximum(np.abs(yy - 70) - 5, np.abs(xx - 70) - 5).clip(0).astype(np.float32)
    lbl = np.where(dist <= 0, 3, np.where(dist <= 8, 2, np.where(dist <= 54, 1, 0))).astype(np.int32)
    edge = np.zeros(lbl.shape, bool)
    runs, kept = layers_module._drop_background_run([[2, 2, 8], [1, 8, 54], [0, 54, 60]], dist, lbl, edge, 60)
    assert runs == [[2, 2, 8]]
    assert kept == [2, 2, 8, "band"], "背景を捨てた後に残った縁を、帯で色が終わる縁と印を付けなかった(背景に同じ色が混ざり縁が捨てられた)"
    lbl[(dist > 8) & (dist <= 12)] = 2
    _, kept = layers_module._drop_background_run([[2, 2, 8], [1, 8, 54], [0, 54, 60]], dist, lbl, edge, 60)
    assert kept is None, "帯のすぐ外まで同じ色が続くのに、帯で終わる縁と印を付けた"


def test_short_mixture_run_is_merged_into_the_border_when_its_color_recurs_in_the_dropped_background() -> None:
    from telopscope import layers as layers_module

    rgb = [(241, 203, 92), (71, 37, 13), (48, 19, 4)]
    modes = [layers_module.Mode(lab=layers_module.to_lab(np.asarray([[c]], np.uint8))[0, 0], rgb=np.asarray(c, np.float32), count=0) for c in rgb]
    dist = np.zeros((10, 10), np.float32)
    grad = np.zeros((10, 10), np.float32)
    runs = [[1, 1, 2], [2, 2, 8]]
    assert layers_module._merge_runs(runs, modes, 0, grad=grad)[0][0] == 1, "前提: 外の区間を見ない時は 1px の中間色を代表にする"
    merged = layers_module._merge_runs(runs, modes, 0, grad=grad, beyond=[[1, 8, 54], [0, 54, 60]])
    assert merged[0][0] == 2, "捨てた背景に同じ色が出る 1px の中間色を縁の代表にした(縁が説明率 0.34 で捨てられた)"


def test_soft_reach_after_dropping_wide_background_runs_reaches_as_far_as_they_did() -> None:
    from telopscope import layers as layers_module

    before = [[3, 1, 6], [1, 8, 16], [0, 18, 20], [2, 20, 57], [4, 57, 58], [2, 58, 59]]
    assert layers_module._dropped_wide_end(before, before[:3]) == 58.0, "背景に似た広い区間を捨てた後、ぼけの届く範囲を残した縁の端(20px)に縮め、影を探せなくした"
    assert layers_module._dropped_wide_end(before, before[:-1]) is None, "前提: 端の背景だけを捨てた時は今までどおり"


def _glass_gloss_text() -> tuple[np.ndarray, np.ndarray, int, int]:
    import cv2

    width, height = 760, 260
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 140)
    glyph_mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(glyph_mask).text((30, 40), "ぷるぷる", font=font, fill=255)
    glyph = np.asarray(glyph_mask) > 127
    rows = np.nonzero(glyph.any(axis=1))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    t = np.clip((np.arange(height) - top) / (bottom - top), 0, 1)[:, None]
    column = (1 - t) * np.array([0x1E, 0x78, 0xE6]) + t * np.array([0x0B, 0x3F, 0xA8])
    column = np.where(t < 0.48, 0.45 * column + 0.55 * 255, column)
    image = Image.new("RGBA", (width, height), "#46240C")
    border = Image.new("L", (width, height), 0)
    ImageDraw.Draw(border).text((30, 40), "ぷるぷる", font=font, fill=255, stroke_width=9, stroke_fill=255)
    layer = Image.new("RGBA", (width, height), "#FEFEFE")
    layer.putalpha(border)
    image.alpha_composite(layer)
    paint = np.dstack([np.broadcast_to(column[:, None, :], (height, width, 3)).astype(np.uint8), (glyph * 255).astype(np.uint8)])
    image.alpha_composite(Image.fromarray(paint, "RGBA"))
    rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(cv2.GaussianBlur(rgb, (0, 0), 0.8)), glyph, top, bottom


def test_glass_gloss_on_the_upper_half_of_the_fill_is_part_of_the_fill() -> None:
    from scipy import ndimage as ndi

    rgb, glyph, top, bottom = _glass_gloss_text()
    best = decompose_candidates(rgb, top=1)[0]
    fill = best.labels == len(best.modes) - 1
    core = ndi.binary_erosion(glyph, iterations=2)
    upper = core.copy()
    upper[int(top + 0.4 * (bottom - top)):] = False
    assert len(best.modes) == 2, "白い縁 1 層の字"
    assert (fill & upper).sum() >= 0.95 * upper.sum(), "上半分のつやを縁の内の別の色として塗りから外し、字の下半分だけで書体と大きさを測った"


def test_fill_alpha_on_the_rim_of_a_gloss_reads_the_nearby_fill_color() -> None:
    from telopscope.fit import fill_alpha

    rgb, glyph, top, bottom = _glass_gloss_text()
    best = decompose_candidates(rgb, top=1)[0]
    cut = int(top + 0.4 * (bottom - top))
    fill = best.labels == len(best.modes) - 1
    assert (fill[:cut] & glyph[:cut]).sum() >= 0.8 * glyph[:cut].sum(), "前提: つやは塗り"
    alpha = fill_alpha(rgb, best)
    assert abs(alpha[:cut].sum() / glyph[:cut].sum() - 1) <= 0.03, "つやの輪郭の色を、塗りの代表(下の濃い青)と白い縁の中間色とみなし、字の上が細く透けた"


def test_inner_step_of_an_outer_run_is_not_its_sharp_outer_edge() -> None:
    from telopscope import layers as layers_module

    yy, xx = np.mgrid[0:80, 0:80]
    dist = np.maximum(np.abs(yy - 40), np.abs(xx - 40)).astype(np.float32)
    grad = np.where((dist > 7) & (dist <= 11), 30.0, 1.0).astype(np.float32)
    runs = [[1, 0, 8], [0, 9, 26, 10]]
    assert layers_module._sharp_runs(runs, dist, grad) == [[1, 0, 8]], "白い縁の外周(鋭い)を、外の背景の区間にまとめた 1px の中間色の境目として背景の外周と数え、背景を縁にした"
    first = [[0, 0, 17, 1]]
    assert layers_module._sharp_runs(first, dist, np.where(dist <= 2, 30.0, 1.0).astype(np.float32)) == first, "前提: 一番内の区間は塗りとの境目の鋭さも数える"
    soft = np.where((dist > 24) & (dist <= 28), 3.0, grad).astype(np.float32)
    assert layers_module._sharp_runs(runs, dist, soft) == runs, "外周のぼけた細い暗い縁(外の背景より境目が立つ)まで、内側の境目を数えずに捨てた(JPEG の画像)"


def test_gloss_pieces_enclosed_by_the_border_join_the_fill_unless_the_fill_lies_beyond_the_border(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    lbl = np.zeros((120, 200), np.int32)
    lbl[20:100, 20:90] = 1
    lbl[29:91, 29:81] = 2
    lbl[29:50, 29:81] = 3
    lbl[50:52, 29:81] = -1
    lbl[60:80, 45:65] = 1
    lbl[66:74, 51:59] = 3
    lbl[30:60, 120:160] = 1
    lbl[39:51, 129:151] = 3
    fill = lbl == 2
    cand = lbl > 0
    monkeypatch.setattr(layers_module._STATE, "similar", np.eye(4, dtype=bool))
    members, region = layers_module._gloss_group(2, fill, lbl, cand)
    assert 3 in members and region[29:50, 29:81].all() and region[50:52, 29:81].all(), "前提: 塗りと縁に挟まれたつやと、間の色の付かない帯は塗り"
    assert region[39:51, 129:151].all(), "縁だけに囲まれた離れたつや(ぷの半濁点)を塗りから外した"
    assert not region[66:74, 51:59].any(), "縁の向こうが塗りの、字の穴の背景をつやとして塗りにした"


def test_lost_rim_without_width_is_not_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope import layers as layers_module

    got = {"width": 0.0, "share": 0.62, "persist": 0.62, "excess": None, "bare": [(0, 11.0)]}
    monkeypatch.setattr(layers_module.rim, "sector_ends", lambda *a, **k: None)
    monkeypatch.setattr(layers_module.rim, "ring_split", lambda *a, **k: dict(got))
    monkeypatch.setattr(layers_module.rim, "end_sharpness", lambda *a, **k: 24.7)
    monkeypatch.setattr(layers_module, "_fades_out", lambda *a, **k: False)
    modes = [layers_module.Mode(lab=np.zeros(3, np.float32), rgb=np.zeros(3, np.float32), count=0)]
    assert layers_module._rim_run([0, 11, 18], None, None, modes, None, 60, outer=True) == (None, None), "幅 0 の背景の色を 1px の縁として戻した(茶色の外の層)"
    assert layers_module._rim_run([0, 11, 18], None, None, modes, None, 60)[0] == [0, 11, 12], "残った縁の無い所の幅 0 の縁(JPEG の画像の赤い縁)まで戻さなかった"
    got["width"] = 2.0
    assert layers_module._rim_run([0, 11, 18], None, None, modes, None, 60, outer=True)[0] == [0, 11, 13], "前提: 幅のある細い縁は戻す"


def test_background_is_repainted_out_to_a_dropped_soft_band_only_when_the_band_is_dark() -> None:
    from telopscope import layers as layers_module

    colors = [(254, 254, 254), (117, 188, 252), (16, 16, 18), (37, 92, 134)]
    modes = [layers_module.Mode(lab=to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0], rgb=np.asarray(c, np.float32), count=100)
             for c in colors]
    dark = [[0, 0, 7], [1, 7, 17], [2, 18, 21]]
    assert layers_module._soft_reach(dark, dark[:2], modes) == 21.0, "外側がぼけて落とした黒い帯の幅まで背景を塗り直さなかった"
    glow = [[0, 0, 5], [3, 6, 8], [2, 13, 17]]
    assert layers_module._soft_reach(glow, glow[:1], modes) is None, "落とした色の付いた光彩の幅まで背景を塗り直し、隣の行の字を消した"
    assert layers_module._soft_reach(dark, dark, modes) is None, "前提: 何も落としていなければ塗り直しは広げない"


def _disc_with_outer_band(extruded: bool):
    from scipy import ndimage as ndi

    from telopscope import layers as layers_module

    yy, xx = np.indices((200, 200))
    fill = np.hypot(yy - 90, xx - 90) <= 40
    dist = ndi.distance_transform_edt(~fill)
    ring = (dist > 0) & (dist <= 6)
    if extruded:
        body = fill | ring
        band = np.zeros_like(fill)
        for k in range(1, 11):
            band |= np.roll(np.roll(body, k, 0), k, 1)
        band &= ~body
    else:
        band = (dist > 6) & (dist <= 16)
    colors = [(240, 200, 90), (58, 34, 8), (90, 58, 14), (120, 120, 120)]
    img = np.zeros((200, 200, 3), np.uint8)
    img[...] = colors[3]
    img[band] = colors[2]
    img[ring] = colors[1]
    img[fill] = colors[0]
    modes = [layers_module.Mode(lab=to_lab(np.asarray(c, np.uint8).reshape(1, 1, 3))[0, 0], rgb=np.asarray(c, np.float32), count=100)
             for c in colors]
    return layers_module, to_lab(img), fill, modes


def test_a_band_that_sticks_out_only_on_one_side_is_cut_off_the_outer_border_as_its_excess() -> None:
    layers_module, lab, fill, modes = _disc_with_outer_band(extruded=True)
    runs, excess = layers_module._one_sided_tail([[1, 0, 6], [2, 6, 16]], [[1, 0, 16]], lab, fill, modes, 60)
    assert runs == [[1, 0, 6]], "片側にだけ伸びる押し出しの色まで縁の幅に入れた（6px の縁を 16px と読んだ）"
    assert excess is not None and excess[0] > 3 and excess[1] > 3, "押し出しの向き（右下）を縁の外へのずれとして渡さなかった"


def test_a_second_band_all_around_stays_in_the_outer_border() -> None:
    layers_module, lab, fill, modes = _disc_with_outer_band(extruded=False)
    runs, excess = layers_module._one_sided_tail([[1, 0, 6], [2, 6, 16]], [[1, 0, 16]], lab, fill, modes, 60)
    assert runs == [[1, 0, 16]] and excess is None, "全周にある 2 色目の帯を縁から外した"


def _framed_plate(frame: bool) -> np.ndarray:
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 90)
    rng = np.random.default_rng(11)
    blocks = rng.integers(60, 200, (20, 80, 3))
    image = Image.fromarray(np.repeat(np.repeat(blocks, 15, axis=0), 15, axis=1)[:240, :1120].astype(np.uint8))
    draw = ImageDraw.Draw(image)
    if frame:
        draw.rectangle((32, 22, 1088, 218), fill=(20, 28, 39))
        draw.rectangle((40, 194, 1080, 200), fill=(240, 50, 40))
    draw.rectangle((40, 30, 1080, 193), fill=(252, 245, 224))
    draw.text((90, 60), "うん遊ばないよ", font=font, fill=(240, 50, 40))
    return np.asarray(image)


def test_frame_around_a_plate_is_measured_and_a_one_side_underline_is_not_the_frame() -> None:
    from telopscope.plate import find_plate

    plate = find_plate(_framed_plate(frame=True))
    assert plate is not None and abs(plate["border_width"] - 8) <= 1, "背景プレートの外の紺の枠を測らなかった（枠の幅が 0）"
    got, want = (to_lab(np.array([[[int(c[i:i + 2], 16) for i in (1, 3, 5)]]], np.uint8))[0, 0] for c in (plate["border_color"], "#141C27"))
    assert np.linalg.norm(got - want) < 8, "下の辺の赤い下線を枠の色と取った"
    assert abs(plate["x"] - 32) <= 2 and abs(plate["w"] - 1057) <= 3, "枠の分だけ板の外形を広げなかった"
    bare = find_plate(_framed_plate(frame=False))
    assert bare is not None and bare["border_width"] == 0, "前提: 枠の無い板の外の模様を枠と取った"

PLATE_CREAM = (252, 245, 224)
WORD_NAVY = (31, 38, 46)
FILL_RED = (252, 51, 39)
ICON_BLUE = (165, 182, 241)

def _two_colour_words_on_a_plate() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 96)
    image = Image.new("RGB", (1000, 160), PLATE_CREAM)
    draw = ImageDraw.Draw(image)
    draw.ellipse((14, 8, 144, 150), outline=ICON_BLUE, width=12)
    x = 170
    for text, color in (("うん", WORD_NAVY), ("遊ばない", FILL_RED), ("よ", WORD_NAVY)):
        draw.text((x, 20), text, font=font, fill=color)
        x += int(draw.textlength(text, font=font)) + 12
    draw.rectangle((170, 134, x - 12, 139), fill=WORD_NAVY)
    rgb = np.asarray(image)
    near = {name: np.linalg.norm(rgb.astype(int) - np.array(color), axis=2) < 20
            for name, color in (("navy", WORD_NAVY), ("red", FILL_RED), ("icon", ICON_BLUE))}
    underline = np.zeros(rgb.shape[:2], bool)
    underline[134:140, 170:x - 12] = True
    return rgb, {"navy": near["navy"] & ~underline, "red": near["red"], "icon": near["icon"], "underline": underline}

def test_words_of_another_colour_on_a_plate_join_the_fill_but_the_icon_and_underline_do_not() -> None:
    from telopscope.pipeline import _plate_ground

    rgb, px = _two_colour_words_on_a_plate()
    ground = _plate_ground(rgb)
    assert ground is not None, "前提: 板の地が一色に読める"
    dec = max(decompose_candidates(rgb, top=3, ground=ground), key=lambda d: (d.labels == len(d.modes) - 1)[px["red"]].mean())
    fill = dec.labels == len(dec.modes) - 1
    colors = [dec.modes[-1].rgb] + [mode.rgb for mode, _ in (dec.words or [])]
    assert len(colors) == 2, f"塗りと語で 赤・紺 の 2 色のはず: {[c.astype(int).tolist() for c in colors]}"
    assert any(np.abs(c - np.array(WORD_NAVY)).max() < 25 for c in colors), "紺の「うん」「よ」を語の色に取っていない"
    assert any(np.abs(c - np.array(FILL_RED)).max() < 25 for c in colors)
    assert fill[px["navy"]].mean() > 0.9, "紺の字が塗りの形から落ちた"
    assert fill[px["red"]].mean() > 0.9
    assert fill[px["icon"]].mean() < 0.05, "行より背の高いアイコンの丸を語に取った"
    assert fill[px["underline"]].mean() < 0.05, "行の外の下線を語に取った"

def test_plate_words_take_colours_added_after_the_ground_was_marked() -> None:
    from telopscope import layers as layers_module
    layers_module._STATE.similar = np.eye(3, dtype=bool)
    lbl = np.zeros((40, 60), np.int32)
    lbl[10:30, 10:50] = 1
    fill = lbl == 1
    assert layers_module._plate_words(1, fill, lbl, fill, np.array([True, False])) == []


GOLD7 = ((0.0, (255, 251, 230)), (0.18, (251, 224, 138)), (0.4, (225, 169, 58)), (0.5, (122, 78, 18)),
         (0.54, (244, 207, 106)), (0.78, (255, 240, 176)), (1.0, (176, 122, 34)))


def _gold_text(ground: np.ndarray, size: int, resample, blur: float = 0.0, jpeg: int | None = None):
    """縁の無い「第一章」を、中ほどに暗い銅色の帯のある金の 7 色の縦のグラデで ground の上に 3 倍で描いて縮めた画と、塗りの形と、暗い帯の形。"""
    height, width = ground.shape[:2]
    font = ImageFont.truetype(str(FONTS / "NotoSerifJP-Black.otf"), size * 3)
    mask = Image.new("L", (width * 3, height * 3), 0)
    ImageDraw.Draw(mask).text((90, 60), "第一章", font=font, fill=255)
    ys = np.nonzero(np.asarray(mask).max(axis=1))[0]
    t = np.clip((np.arange(height * 3) - ys[0]) / (ys[-1] - ys[0]), 0, 1)
    ramp = np.stack([np.interp(t, [p for p, _ in GOLD7], [c[k] for _, c in GOLD7]) for k in range(3)], axis=1)
    layer = Image.fromarray(np.dstack([np.broadcast_to(ramp[:, None, :], (height * 3, width * 3, 3)).astype(np.uint8), np.asarray(mask)]), "RGBA")
    image = Image.fromarray(ground).convert("RGBA").resize((width * 3, height * 3), Image.NEAREST)
    image.alpha_composite(layer)
    out = image.convert("RGB").resize((width, height), resample).filter(ImageFilter.GaussianBlur(blur))
    if jpeg:
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=jpeg)
        out = Image.open(buf).convert("RGB")
    fill = np.asarray(mask.resize((width, height), resample)) >= 128
    rows = np.nonzero(fill.any(axis=1))[0]
    mid = int(rows[0] + 0.5 * (rows[-1] - rows[0]))
    dark = fill.copy()
    dark[:mid - 3] = False
    dark[mid + 4:] = False
    return np.asarray(out), fill, dark


def test_dark_band_of_a_gold_fill_without_a_border_stays_in_the_fill_on_a_plate() -> None:
    # 板の上の縁の無い金のグラデの字は、グラデの色の山をまとめた塗りの候補が縁の無いことで捨てられ、
    # 中ほどの暗い銅色の帯が塗りから落ちた。JPEG のにじみで板より暗い輪ができ、それを縁と取ってもいた
    from telopscope.pipeline import _plate_ground

    rgb, fill, dark = _gold_text(np.full((200, 620, 3), (15, 13, 47), np.uint8), 140, Image.BOX, blur=0.5, jpeg=88)
    ground = _plate_ground(rgb)
    assert ground is not None, "前提: 板の地が一色に読める"
    best = max(decompose_candidates(rgb, top=3, ground=ground), key=lambda d: (d.labels == len(d.modes) - 1)[dark].mean())
    got = best.labels == len(best.modes) - 1
    assert got[dark].mean() > 0.6, "暗い銅色の帯を塗りから落とした"
    assert len(best.modes) == 1, f"板のそばの暗い輪を縁と取った: {[m.rgb.astype(int).tolist() for m in best.modes]}"
    assert (got & ~fill).sum() < 0.01 * fill.sum()


def test_a_gold_fill_without_a_border_does_not_spread_into_a_smooth_ground_of_its_own_colour() -> None:
    xs = np.linspace(0, 1, 620)[None, :, None]
    ground = np.broadcast_to(((1 - xs) * np.array([70, 40, 20]) + xs * np.array([200, 150, 90])).astype(np.uint8), (200, 620, 3)).copy()
    rgb, fill, _ = _gold_text(ground, 130, Image.LANCZOS)
    for dec in decompose_candidates(rgb, top=3):
        got = dec.labels == len(dec.modes) - 1
        assert (got & ~fill).sum() < 0.02 * fill.sum(), "縁の無いグラデの塗りが、同じ色を含むなめらかな背景へ広がった"


def test_a_gradient_without_a_border_does_not_take_a_pale_icon_apart_from_the_text() -> None:
    # コメントのカードでは、青い字の輪郭のにじみと同じ水色のアイコンが字の左にある。グラデの色の山を
    # まとめた塗りが、にじみと一緒に離れたアイコンまで塗りに足した
    from telopscope.pipeline import _plate_ground

    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 180)
    image = Image.new("RGB", (2340, 330), (252, 252, 252))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 24, 276, 270), fill=(163, 182, 241))
    draw.ellipse((111, 66, 195, 150), fill=(252, 252, 252))
    draw.ellipse((66, 168, 240, 330), fill=(252, 252, 252))
    draw.text((330, 45), "今日はいい天気になった", font=font, fill=(21, 106, 226))
    rgb = np.asarray(image.resize((780, 110), Image.BOX))
    for dec in decompose_candidates(rgb, top=3, ground=_plate_ground(rgb)):
        got = dec.labels == len(dec.modes) - 1
        assert not (got[:, 105:].any() and got[:, :100].any()), "字の塗りに離れたアイコンを足した"


GOLD5 = ((0.0, (253, 242, 191)), (0.29, (248, 209, 97)), (0.49, (169, 117, 32)), (0.56, (249, 222, 123)), (1.0, (183, 125, 39)))


def _gold5_text(blob: bool):
    """縁の付いた「黄金の一撃」を縦の金の 5 色のグラデで描き、JPEG にした画と、行の下半分だけにある離れた字の部分(「黄」の「八」)の形。
    blob なら、字の右の上の方に、グラデの中ほどの暗い色の小さな四角を置く。"""
    from scipy import ndimage as ndi

    width, height = 650, 190
    font = ImageFont.truetype(str(FONTS / "NotoSerifJP-Black.otf"), 300)
    mask = Image.new("L", (width * 3, height * 3), 0)
    ImageDraw.Draw(mask).text((90, 60), "黄金の一撃", font=font, fill=255)
    glyph = np.asarray(mask) >= 128
    ys = np.nonzero(glyph.any(axis=1))[0]
    yy = np.mgrid[:height * 3, :width * 3][0]
    t = np.clip((yy - ys[0]) / (ys[-1] - ys[0]), 0, 1)
    ramp = np.stack([np.interp(t, [p for p, _ in GOLD5], [c[k] for _, c in GOLD5]) for k in range(3)], axis=2)
    image = np.zeros((height * 3, width * 3, 3), np.uint8) + np.array([90, 60, 30], np.uint8)
    if blob:
        image[ys[0] + 30:ys[0] + 54, 1770:1800] = BLOB_RGB
    image[ndi.distance_transform_edt(~glyph) <= 24] = (58, 34, 8)
    image[glyph] = ramp[glyph]
    out = Image.fromarray(image).resize((width, height), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=75)
    fill = np.asarray(mask.resize((width, height), Image.BOX)) >= 128
    cc, n = ndi.label(fill)
    low = np.zeros_like(fill)
    for c in range(1, n + 1):
        if np.nonzero((cc == c).any(axis=1))[0].min() > (ys[0] + ys[-1]) / 6:
            low |= cc == c
    return np.asarray(Image.open(buf).convert("RGB")), ndi.binary_erosion(low)


BLOB_RGB = (169, 117, 32)


def test_lower_pieces_of_a_bordered_gold_gradient_stay_in_the_fill() -> None:
    # 縁付きの縦の金のグラデで「黄」の下の「八」は行の下半分の暗い色だけでできていて、明るい種の色とも
    # 塗りとも離れているので塗りから落ちた
    rgb, low = _gold5_text(blob=False)
    for dec in decompose_candidates(rgb, top=3):
        got = dec.labels == len(dec.modes) - 1
        assert (got & low).sum() > 0.85 * low.sum(), "行の下半分だけの離れた字の部分を塗りから落とした"


def test_a_piece_of_a_tilted_gradient_is_matched_against_the_fill_near_it() -> None:
    # 94.5° に傾いた金のグラデで、左の端の「L」の下の部分を行全体の塗りの色と比べると色がずれて、塗りから落ちた
    from telopscope.layers import _row_matched_pieces

    yy, xx = np.mgrid[:100, :700]
    lab = np.dstack([30 + 0.5 * yy + 0.08 * xx, np.zeros((100, 700)), 40 + 0.0 * yy]).astype(np.float64)
    fill = np.zeros((100, 700), bool)
    for x0 in range(90, 700, 70):
        fill[20:80, x0:x0 + 40] = True
    piece = np.zeros_like(fill)
    piece[50:80, 30:70] = True
    lbl = np.where(fill | piece, 0, 1)
    got = _row_matched_pieces(fill, lbl, fill | piece, [0], lab)
    assert got[piece].all(), "傾いたグラデで、近くの塗りと同じ色の離れた字の部分を足さなかった"


def test_a_piece_off_the_colour_of_its_rows_is_not_added_to_a_gold_gradient() -> None:
    rgb, _ = _gold5_text(blob=True)
    blob = to_lab(np.array([[BLOB_RGB]], np.uint8))[0, 0]
    for dec in decompose_candidates(rgb, top=3):
        if np.linalg.norm(dec.modes[-1].lab - blob) < 25:
            continue
        got = dec.labels == len(dec.modes) - 1
        assert not got[:, 580:].any(), "同じ高さの塗りと色の違う離れた物を塗りに足した"


def test_shaded_fill_beside_its_border_that_no_colour_took_stays_in_the_fill() -> None:
    # ベベルの影で暗くなった「者」の縦の線の右の端が、塗りの色にも縁の色にも入らず(lbl -1)、
    # 塗りから欠けて縁の色の切れ込みに描かれた
    from scipy import ndimage as ndi

    from telopscope.layers import _unlabeled_inside

    lbl = np.full((120, 200), 2)
    fill = np.zeros((120, 200), bool)
    fill[30:100, 40:70] = True
    fill[30:100, 76:106] = True
    fill[30:50, 40:106] = True
    lbl[ndi.binary_dilation(fill, iterations=8)] = 1
    lbl[fill] = 0
    pocket = np.zeros_like(fill)
    pocket[40:60, 100:106] = True
    fill &= ~pocket
    lbl[pocket] = -1
    fringe = np.zeros_like(fill)
    fringe[30:100, 37:40] = True
    lbl[fringe] = -1
    gap = np.zeros_like(fill)
    gap[55:95, 70:76] = True
    hole = np.zeros_like(fill)
    hole[40:70, 150:180] = True
    lbl[ndi.binary_dilation(hole, iterations=8)] = 1
    lbl[hole] = -1
    counter = np.zeros_like(fill)
    counter[60:75, 48:62] = True
    fill &= ~counter
    lbl[counter] = -1
    seam = np.zeros_like(fill)
    seam[55:95, 75] = True
    lbl[seam] = -1
    notch = np.zeros_like(fill)
    notch[60:80, 64:70] = True
    fill &= ~notch
    lbl[notch] = -1
    other = np.zeros_like(fill)
    other[80:95, 80:100] = True
    fill &= ~other
    lbl[other] = 3
    lab = np.zeros((120, 200, 3)) + (30.0, 10.0, 20.0)
    lab[lbl == 1] = (16.0, 10.0, 25.0)
    lab[fill] = (95.0, 0.0, 40.0)
    lab[pocket | notch] = (80.0, 2.0, 45.0)
    lab[counter] = (99.0, 0.0, 0.0)
    lab[fringe | seam] = (85.0, 1.0, 42.0)
    lab[other] = (85.0, 5.0, 45.0)
    got = _unlabeled_inside(fill, lbl == 1, lbl, lab)
    assert got[41:59, 100:105].all(), "縁より奥にある、どの色にも入らない塗りの端を塗りに戻さなかった"
    assert got[60:80, 64:70].all(), "縁で埋まった細いすき間に接する、どの色にも入らない塗りの端を塗りに戻さなかった"
    assert not got[gap].any(), "字の間の細いすき間の縁と、そこに付いた塗りに近い色の 1px のにじみを塗りに足した"
    assert not got[fringe].any(), "ぼけたコマの、塗りと縁の間の 3px のにじみを塗りに足した"
    assert not got[hole].any(), "縁に囲まれた、塗りに接しない色の無い所を塗りに足した"
    assert not got[counter].any(), "細い縁の字の穴に見える、塗りと色の違う座布団の色を塗りに足した"
    assert not got[other].any(), "塗りと別の色に分けた所を塗りに足した"


def test_a_fill_without_a_border_does_not_take_the_ground_no_colour_took() -> None:
    # 縁の無い字では、どの色にも入らない細かい模様の背景が塗りに接する。縁より奥かを測れないので塗りに戻さない
    from scipy import ndimage as ndi

    rng = np.random.default_rng(1)
    ground = np.kron(rng.integers(40, 200, (50, 150, 3)).astype(np.uint8), np.ones((4, 4, 1), np.uint8))
    mask = Image.new("L", (600, 200), 0)
    ImageDraw.Draw(mask).text((40, 0), "回国", font=ImageFont.truetype(str(FONTS / "NotoSansJP-Bold.otf"), 150), fill=255)
    letters = np.asarray(mask) >= 128
    rgb = ground.copy()
    rgb[letters] = 250
    dec = decompose_candidates(rgb, top=1)[0]
    got = dec.labels == len(dec.modes) - 1
    assert (got & letters).sum() > 0.99 * letters.sum(), "前提: 白い字は塗りに入る"
    assert (got & ~letters).sum() <= 0.001 * letters.sum(), "縁の無い字で、色の無い背景を塗りに足した"


def _glow_text(text: str):
    """縁の無い字を、上の白から下の濃い黄への縦のグラデで塗り、青い光彩を付けて紫がかった灰の地に 3 倍で描いて縮め、ぼかして JPEG にした画と塗りの形。"""
    width, height = 1700, 260
    font = ImageFont.truetype(str(FONTS / "NotoSerifJP-Black.otf"), 180 * 3)
    mask = Image.new("L", (width * 3, height * 3), 0)
    ImageDraw.Draw(mask).text((60, 60), text, font=font, fill=255)
    m = np.asarray(mask)
    ys = np.nonzero(m.max(axis=1))[0]
    t = np.clip((np.arange(height * 3) - ys[0]) / (ys[-1] - ys[0]), 0, 1)
    stops = ((0.0, (255, 255, 255)), (0.41, (254, 252, 220)), (1.0, (255, 252, 122)))
    ramp = np.stack([np.interp(t, [p for p, _ in stops], [c[k] for _, c in stops]) for k in range(3)], axis=1)
    glow = np.asarray(mask.filter(ImageFilter.MaxFilter(25)).filter(ImageFilter.GaussianBlur(15))).astype(np.float32) / 255
    ground = np.full((height * 3, width * 3, 3), (118, 94, 108), np.float32)
    ground = ground * (1 - glow[..., None]) + np.array([97, 182, 244], np.float32) * glow[..., None]
    a = (m.astype(np.float32) / 255)[..., None]
    big = ground * (1 - a) + ramp[:, None, :] * a
    out = Image.fromarray(np.clip(big, 0, 255).astype(np.uint8)).resize((width, height), Image.BOX).filter(ImageFilter.GaussianBlur(0.6))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=75)
    out = Image.open(buf).convert("RGB")
    return np.asarray(out), np.asarray(mask.resize((width, height), Image.BOX)) >= 128


def test_a_stroke_lying_wholly_in_the_far_end_of_a_gradient_stays_in_the_fill() -> None:
    # cyan_glow の「だ」の下の画は、縦のグラデの濃い黄の端の側だけにあり、似た色だけの塗りと 1 画素もつながらない。
    # それを離れた塊と数えて、グラデの色の山をまとめた塗りの候補ごと捨て、字の下の黄色が塗りから落ちた
    rgb, fill = _glow_text("経験だよ")
    rows = np.nonzero(fill.any(axis=1))[0]
    low = fill.copy()
    low[: int(rows[0] + 0.8 * (rows[-1] - rows[0]))] = False
    dec = decompose_candidates(rgb, top=1)[0]
    got = dec.labels == len(dec.modes) - 1
    assert got[low].mean() > 0.9, f"字の下の黄色い所を塗りから落とした: {got[low].mean():.2f}"
    assert (got & ~fill).sum() < 0.03 * fill.sum()
