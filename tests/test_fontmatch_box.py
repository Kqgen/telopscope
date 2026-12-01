# SPDX-License-Identifier: MIT
"""フォント照合の墨の範囲: 字に付いた光の筋で縦に伸びない・端の離れたかけらを除く・離れて置いた「！」は残す。

外れやすい 2 つの形（光の筋が字に付き、範囲が画の上の端まで伸びて大きさを 2 倍近くに測る。背景の板のかけらが
字の左に離れて残り、幅を広く測る）を、tests/fonts のフォントで描いた字で作る。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from telopscope import fontmatch as fm

FONTS = Path(__file__).resolve().parent / "fonts"
FONT = FONTS / "ZenKakuGothicNew-Bold.ttf"


def _text(text: str, size: int, canvas: tuple[int, int], at: tuple[int, int]) -> np.ndarray:
    img = Image.new("L", canvas, 0)
    ImageDraw.Draw(img).text(at, text, font=ImageFont.truetype(str(FONT), size), fill=255)
    return np.asarray(img, np.float32) / 255.0


def _true_box(a: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(a >= 0.5)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _streak(a: np.ndarray, x_bottom: int, y_bottom: int) -> np.ndarray:
    """字の中から画の上の端へ、斜めに上がる光の筋（下は字の線と同じくらい太く、上ほど細い）。"""
    out = (a * 255).astype(np.uint8)
    for y in range(y_bottom, -1, -1):
        t = 1 - y / max(1, y_bottom)
        x = int(x_bottom + 0.8 * (y_bottom - y))
        cv2.circle(out, (x, y), max(1, int(round(6 * (1 - t) + 2))), 255, -1)
    return out.astype(np.float32) / 255.0


def test_streak_on_the_text_does_not_stretch_the_box() -> None:
    text, size = "素人ですので", 120
    clean = _text(text, size, (900, 260), (60, 110))
    y0, y1, _, _ = _true_box(clean)
    lit = _streak(clean, 520, y0 + 60)
    assert fm._ink_box(lit)[0] < y0 - 40  # 今までの範囲は筋をたどって上へ伸びる
    b = fm._observed_box(lit, text)
    assert abs(b[0] - y0) <= 0.05 * (y1 - y0) and abs(b[1] - y1) <= 2


def test_streak_on_the_text_keeps_the_size_in_matching(tmp_path: Path) -> None:
    text, size = "素人ですので", 120
    clean = _text(text, size, (900, 260), (60, 110))
    y0, _, _, _ = _true_box(clean)
    got = fm.match_fonts(_streak(clean, 520, y0 + 60), text, top=1, font_dirs=[FONTS / "_none_", tmp_path])  # 候補が無い時
    assert got == []
    (tmp_path / FONT.name).write_bytes(FONT.read_bytes())
    best = fm.match_fonts(_streak(clean, 520, y0 + 60), text, top=1, font_dirs=[tmp_path])[0]
    assert abs(best["size"] - size) <= 0.05 * size


def test_small_fragment_left_of_the_text_is_dropped() -> None:
    text, size = "良いサイドチェンジ", 70
    a = _text(text, size, (900, 160), (120, 40))
    y0, y1, x0, x1 = _true_box(a)
    a[y0 + 5:y0 + 15, 20:40] = 1.0  # 背景の板のかけら（字の高さの 1 倍ほど左に離れた、小さな塊）
    assert fm._ink_box(a)[2] <= 20
    cleaned = fm._drop_edge_fragments(a, text)
    assert fm._observed_box(cleaned, text)[2:] == (x0, x1)


def test_exclamation_set_apart_at_the_end_is_kept() -> None:
    # 長い文の最後に、離して置いた小さな「！」
    body, size = "チキンを焼いたので油はねがすごい", 50
    a = _text(body, size, (1100, 120), (20, 30))
    _, _, _, x1 = _true_box(a)
    mark = _text("！", size, (1100, 120), (x1 + 25, 30))
    both = np.maximum(a, mark)
    assert float(fm._drop_edge_fragments(both, body + "！").sum()) == float(both.sum())
    # 同じ塊でも、文の端の字が記号でなければ、背景を拾ったかけらとして消す
    assert float(fm._drop_edge_fragments(both, body + "ね").sum()) < float(both.sum())
