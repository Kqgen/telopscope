# SPDX-License-Identifier: MIT
from __future__ import annotations

import pickle
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from telopscope import fontmatch, layers

_FONT = str(Path(__file__).resolve().parent / "fonts" / "BIZUDPGothic-Bold.ttf")


def _telop(text: str, fill: tuple, border: tuple, bg: tuple, seed: int, width: int = 420, height: int = 110) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.clip(np.array(bg, np.int16) + rng.integers(-12, 13, (height, width, 3)), 0, 255).astype(np.uint8)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(_FONT, 64)
    draw.text((24, 18), text, font=font, fill=fill, stroke_width=6, stroke_fill=border)
    return np.asarray(image)


def _paused_in_thread(monkeypatch: pytest.MonkeyPatch, module, name: str, paused_thread: str):
    reached, go = threading.Event(), threading.Event()
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        if threading.current_thread().name == paused_thread and not reached.is_set():
            reached.set()
            assert go.wait(120)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)
    return reached, go


def test_two_decompositions_at_once_do_not_share_the_color_table(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _telop("あいう", (255, 255, 255), (0, 0, 0), (30, 40, 120), seed=1)
    second = _telop("テスト字幕", (250, 200, 40), (200, 20, 20), (20, 110, 40), seed=2)
    alone_first = pickle.dumps(layers.decompose_candidates(first))
    alone_second = pickle.dumps(layers.decompose_candidates(second))

    reached, go = _paused_in_thread(monkeypatch, layers, "_edge_components", "first")
    out: dict[str, object] = {}
    worker = threading.Thread(target=lambda: out.update(first=layers.decompose_candidates(first)), name="first")
    worker.start()
    assert reached.wait(120)
    together_second = pickle.dumps(layers.decompose_candidates(second))
    go.set()
    worker.join(180)

    assert together_second == alone_second
    assert "first" in out and pickle.dumps(out["first"]) == alone_first


def test_two_font_matches_at_once_keep_their_own_cut_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    edge = {"cut": "bottom", "whole": None}
    seen: dict[str, list] = {"cut": [], "whole": []}
    monkeypatch.setattr(fontmatch, "observed", lambda alpha, text: (alpha, (0, 1, 0, 1), None))
    monkeypatch.setattr(fontmatch, "cut_edge", lambda alpha, y0, y1: edge[threading.current_thread().name])
    reached, go = threading.Event(), threading.Event()

    def fake_match(obs, text, top, font_dirs, cache):
        name = threading.current_thread().name
        seen[name].append(fontmatch._STATE.cut)
        if name == "cut":
            reached.set()
            assert go.wait(120)
            seen[name].append(fontmatch._STATE.cut)
        return []

    monkeypatch.setattr(fontmatch, "_match", fake_match)
    alpha = np.zeros((4, 4), np.float32)
    worker = threading.Thread(target=lambda: fontmatch.match_fonts(alpha, "あ"), name="cut")
    worker.start()
    assert reached.wait(120)
    other = threading.Thread(target=lambda: fontmatch.match_fonts(alpha, "あ"), name="whole")
    other.start()
    other.join(60)
    go.set()
    worker.join(60)

    assert seen == {"cut": ["bottom", "bottom"], "whole": [None]}
    assert fontmatch._STATE.cut is None
