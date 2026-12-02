# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np
import pytest


def _stroke_beside_a_fill(open_below: bool) -> tuple[np.ndarray, np.ndarray]:
    lbl = np.zeros((70, 140), np.int64)
    lbl[4:56, 54:96] = 1
    lbl[14:46, 64:86] = 2
    lbl[20:56, 10:56] = 1
    if open_below:
        lbl[46:56, 10:56] = 0
    lbl[30:46, 20:46] = 3
    return lbl, lbl == 2


@pytest.mark.parametrize("open_below, is_word", [(False, True), (True, False)])
def test_a_stroke_the_border_rings_less_fully_than_the_fill_is_not_a_word(monkeypatch, open_below, is_word) -> None:
    from scipy import ndimage as ndi

    from telopscope import layers

    monkeypatch.setattr(layers._STATE, "similar", np.eye(4, dtype=bool), raising=False)
    lbl, fill = _stroke_beside_a_fill(open_below)
    words, _ = layers._word_fills(2, fill, [[1, 0, 10]], lbl, lbl >= 1, ndi.distance_transform_edt(~fill))
    if is_word:
        assert [j for j, _ in words] == [3], "縁の色に塗りと同じだけ囲まれた画は、別の色の語"
    else:
        assert not words, "縁の色に塗りほど囲まれず背景に開いた画（背景の箱の枠など）を、別の色の語と取った"


def test_a_fill_piece_without_the_border_around_it_is_dropped(monkeypatch) -> None:
    from telopscope import layers

    monkeypatch.setattr(layers._STATE, "similar", np.eye(3, dtype=bool), raising=False)
    lbl = np.zeros((60, 200), np.int64)
    lbl[5:55, 5:65] = 1
    lbl[15:45, 15:55] = 2
    lbl[5:55, 75:135] = 1
    lbl[15:45, 85:125] = 2
    lbl[20:40, 160:185] = 2
    fill = lbl == 2
    kept = layers._drop_unbordered(fill, [[1, 0, 10]], lbl)
    assert kept[20:40, 160:185].sum() == 0, "縁に囲まれない塗りの色の塊（背景のアイコンなど）を字として残した"
    assert kept[15:45, 15:55].all() and kept[15:45, 85:125].all(), "縁に囲まれた字の塊は残す"


def test_a_fill_piece_off_the_line_of_letters_is_dropped() -> None:
    from telopscope import layers

    fill = np.zeros((90, 260), bool)
    for x in (10, 70, 130, 190):
        fill[30:80, x:x + 45] = True
    fill[32:40, 180:186] = True
    fill[2:22, 75:105] = True
    kept = layers._drop_off_line(fill)
    assert kept[2:22, 75:105].sum() == 0, "字の並ぶ高さから外れた塗りの色の塊（字の上のアイコンなど）を字として残した"
    assert kept[30:80].sum() == fill[30:80].sum(), "字の並ぶ高さの中の字と点は残す"


def test_vertical_letters_are_not_dropped_as_off_the_line() -> None:
    from telopscope import layers

    fill = np.zeros((260, 90), bool)
    fill[10:55, 30:80] = True
    for y in (70, 130, 190):
        fill[y:y + 45, 30:54] = True
        fill[y:y + 45, 56:80] = True
    kept = layers._drop_off_line(fill)
    assert kept.sum() == fill.sum(), "縦書きの字を、字の並ぶ高さから外れた塊として外した"
