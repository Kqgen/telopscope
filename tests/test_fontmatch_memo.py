# SPDX-License-Identifier: MIT
from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path

import pytest

from telopscope import fontmatch as fm
from telopscope.render import FontRef

FONT = Path(__file__).resolve().parent / "fonts" / "BIZUDPGothic-Bold.ttf"
TEXT = "で パスワードも共有だよねみたいな"
BUDGET = 8 * 2 ** 20
SLACK = 2 * 2 ** 20


@pytest.fixture
def small_memo(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fm, "RENDER_MEMO_BYTES", BUDGET, raising=False)
    getattr(fm, "clear_render_memo", lambda: None)()
    yield
    getattr(fm, "clear_render_memo", lambda: None)()


def _held_after(renders) -> tuple[int, int]:
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        largest = 0
        for args in renders:
            m = fm._render_alpha(FontRef(str(FONT)), TEXT, *args)
            largest = max(largest, 0 if m is None else m.nbytes)
            del m
        gc.collect()
        return tracemalloc.get_traced_memory()[0] - before, largest
    finally:
        tracemalloc.stop()


def test_many_large_renders_stay_within_the_memo_budget(small_memo) -> None:
    renders = [(170, -20.0 + 0.5 * i, 1.0, None) for i in range(40)]
    held, largest = _held_after(renders)
    assert largest > 2 ** 20
    assert held <= BUDGET + SLACK, f"{held / 2 ** 20:.1f} MB held for {len(renders)} renders of up to {largest / 2 ** 20:.2f} MB"


def test_render_larger_than_the_budget_is_returned_but_not_held(small_memo, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fm, "RENDER_MEMO_BYTES", 2 ** 16)
    held, largest = _held_after([(170, 0.0, 1.0, None), (170, 0.0, 1.0, None)])
    assert largest > 2 ** 16
    assert held < largest


def test_recent_render_is_still_reused_within_the_budget(small_memo) -> None:
    ref = FontRef(str(FONT))
    a = fm._render_alpha(ref, TEXT, 60, 0.0, 1.0, None)
    for i in range(5):
        fm._render_alpha(ref, TEXT, 60, 1.0 + i, 1.0, None)
    assert fm._render_alpha(FontRef(str(FONT)), TEXT, 60, 0.0, 1.0, None) is a
