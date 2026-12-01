# SPDX-License-Identifier: MIT
"""フォント照合の halt（約物だけを半角に詰めた字送り）: かっこ・句読点だけを詰めて組んだ合成の字に、その組み方が出る。

かっこの前後が詰まった字を詰めずに組むと、字の列が目に見えて長い。字間（tracking）を一律に詰めても、かっこの所だけの空きは直らない。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from telopscope import fontmatch as fm
from telopscope._palt import palt_layout
from telopscope.render import FontRef, TelopStyle, text_extent, text_mask

FONTS = Path(__file__).resolve().parent / "fonts"
HALT = FONTS / "NotoSansJP-Bold.otf"      # palt・halt あり
PLAIN = FONTS / "BIZUDPGothic-Bold.ttf"   # palt・halt なし
TEXT = "「小森もり」とか"
SIZE = 100


def _draw(feature: str | None, tracking: float = 0.0) -> np.ndarray:
    st = TelopStyle(text=TEXT, font=FontRef(str(HALT)), size=SIZE, fill=(255, 255, 255), tracking=tracking,
                    palt=feature == "palt", halt=feature == "halt")
    x0, y0, x1, y1 = text_extent(st)
    w, h = int(x1 - x0) + 60, int(y1 - y0) + 60
    return np.asarray(text_mask(st, (w, h), (30 - x0, 30 - y0)), np.float32) / 255.0


def _ink_width(mask: np.ndarray) -> int:
    cols = np.nonzero((mask >= 0.5).any(axis=0))[0]
    return int(cols.max() - cols.min() + 1)


def _match(tmp_path: Path, feature: str | None) -> dict[str, Any]:
    for f in (HALT, PLAIN):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    return fm.match_fonts(_draw(feature), TEXT, top=2, font_dirs=[tmp_path])[0]


def test_halt_layout_halves_only_the_brackets_and_is_none_without_punctuation() -> None:
    layout = palt_layout(str(HALT), 0, None, TEXT, "halt")
    assert layout is not None
    advances = [adv for _, adv in layout]
    assert advances[0] == pytest.approx(0.5, abs=0.01) and advances[5] == pytest.approx(0.5, abs=0.01)
    assert all(advances[i] == pytest.approx(1.0, abs=0.01) for i in (1, 2, 3, 4, 6, 7))
    assert palt_layout(str(HALT), 0, None, "小森もり", "halt") is None
    assert palt_layout(str(PLAIN), 0, None, TEXT, "halt") is None


def test_halt_set_text_is_narrower_than_the_plain_set_text() -> None:
    assert _ink_width(_draw(None)) - _ink_width(_draw("halt")) >= 0.4 * SIZE


def test_text_set_with_halt_is_matched_with_halt(tmp_path: Path) -> None:
    got = _match(tmp_path, "halt")
    assert Path(got["path"]).name == HALT.name and got["halt"] is True and got["palt"] is False
    assert abs(got["size"] - SIZE) <= 2 and abs(got["tracking"]) <= 1.0
    assert got["iou"] > 0.8


def test_text_set_with_palt_is_not_matched_with_halt(tmp_path: Path) -> None:
    got = _match(tmp_path, "palt")
    assert got["palt"] is True and got["halt"] is False and got["iou"] > 0.8


def test_text_set_plain_is_matched_with_neither(tmp_path: Path) -> None:
    got = _match(tmp_path, None)
    assert got["palt"] is False and got["halt"] is False and got["iou"] > 0.8
