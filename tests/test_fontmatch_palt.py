# SPDX-License-Identifier: MIT
"""フォント照合の palt（かなを詰めた字送り）: 詰めて組んだテロップに、詰めて組んだ同じ書体が 1 位で当たる。

詰めずに組むと字の形が同じでも字の位置がずれ、元から詰めた字送りの書体（P 付きの書体）が 1 位になってしまう。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from telopscope._palt import palt_layout, palt_positions
from telopscope import fontmatch as fm
from telopscope.render import FontRef, TelopStyle, char_positions, text_extent, text_mask

FONTS = Path(__file__).resolve().parent / "fonts"
SERIF = FONTS / "NotoSansJP-Bold.otf"   # palt あり
PMIN = FONTS / "BIZUDPGothic-Bold.ttf"    # 元から詰めた字送りの明朝（palt なし）
TEXT = "フォロワーの方が途中から来てて"


def _draw(path: Path, size: int, palt: bool, tracking: float = 0.0) -> np.ndarray:
    st = TelopStyle(text=TEXT, font=FontRef(str(path)), size=size, fill=(255, 255, 255), tracking=tracking, palt=palt)
    x0, y0, x1, y1 = text_extent(st)
    w, h = int(x1 - x0) + 60, int(y1 - y0) + 60
    return np.asarray(text_mask(st, (w, h), (30 - x0, 30 - y0)), np.float32) / 255.0


def test_palt_layout_packs_kana_and_is_none_without_palt() -> None:
    layout = palt_layout(str(SERIF), 0, None, TEXT)
    assert layout is not None
    xs, width = palt_positions(layout, 100)
    assert width < 100 * len(TEXT) - 50  # 小さいかな・音引きが詰まる
    assert palt_layout(str(PMIN), 0, None, TEXT) is None  # palt の無い書体
    st = TelopStyle(text=TEXT, font=FontRef(str(SERIF)), size=100, fill=(255, 255, 255), palt=True)
    assert char_positions(st) == xs


def test_text_set_with_palt_matches_the_same_font_with_palt(tmp_path: Path) -> None:
    for f in (SERIF, PMIN):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    got = fm.match_fonts(_draw(SERIF, 80, palt=True, tracking=-2.0), TEXT, top=2, font_dirs=[tmp_path])
    assert Path(got[0]["path"]).name == SERIF.name and got[0]["palt"] is True
    assert abs(got[0]["size"] - 80) <= 2 and abs(got[0]["tracking"] + 2.0) <= 1.0
    assert got[0]["iou"] > 0.8


def test_text_set_without_palt_is_not_matched_with_palt(tmp_path: Path) -> None:
    (tmp_path / SERIF.name).write_bytes(SERIF.read_bytes())
    got = fm.match_fonts(_draw(SERIF, 80, palt=False), TEXT, top=1, font_dirs=[tmp_path])
    assert got[0]["palt"] is False and got[0]["iou"] > 0.8
