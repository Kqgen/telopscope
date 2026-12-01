# SPDX-License-Identifier: MIT
"""telopscope の向きごとの層の読み（strata.py）の軽い試験。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from telopscope import layers, strata
from telopscope.layers import to_lab

FONT = Path(__file__).resolve().parent / "fonts" / "ZenKakuGothicNew-Bold.ttf"
WIDTH, HEIGHT = 1100, 300
WHITE_RGB, BLACK_RGB, YELLOW_RGB = (255, 251, 248), (3, 1, 0), (250, 248, 0)
DARK_RED_RGB, DARKER_RED_RGB = (181, 53, 59), (126, 37, 39)
SECTORS = 16
MOVED_WHITE = [36, 40, 40, 40, 38, 36, 33, 30, 28, 25, 25, 24, 26, 28, 32, 34]
COPIED_BLACK = [20, 22, 23, 22, 20, 17, 16, 16, 14, 14, 16, 14, 14, 15, 14, 17]
WOBBLE = [0, 1, -1, 0, 1, 0, -1, 1, 0, -1, 1, 0, 0, -1, 1, 0]
FILL, WHITE, DARK_RED, DARKER_RED, SCENE = 0, 1, 2, 3, 4
PUSHED = (15, 0, 1, 2, 3, 4, 5)


def _floats(values: list[int]) -> list[float | None]:
    return [float(v) for v in values]


def _lab_of(rgb: tuple[int, int, int]) -> np.ndarray:
    return to_lab(np.array([[rgb]], np.uint8))[0, 0]


def test_boundary_reads_an_outline_drawn_at_a_moved_position() -> None:
    got = strata.boundary(_floats(MOVED_WHITE), 15.0)
    assert got is not None
    assert got["kind"] == "moved", got
    dx, dy = got["offset"]
    assert abs(dx - 5) <= 1 and abs(dy - 6) <= 1, got
    assert got["share"] >= 0.9, got
    assert abs(got["radius"] - 32) <= 1.5, got


def test_boundary_reads_an_outline_with_a_copy_pushed_one_way() -> None:
    got = strata.boundary(_floats(COPIED_BLACK), 0.0)
    assert got is not None
    assert got["kind"] == "copy", got
    dx, dy = got["offset"]
    assert abs(dx - 5) <= 1.5 and abs(dy - 6) <= 1.5, got
    assert abs(got["radius"] - 14.5) <= 1.5, got


def test_boundary_keeps_an_even_outline_as_a_ring() -> None:
    flat = strata.boundary([20.0] * SECTORS, 0.0)
    assert flat is not None
    assert flat["kind"] == "ring" and flat["offset"] is None, flat
    assert abs(flat["radius"] - 20) <= 0.5 and flat["share"] == 1.0, flat
    uneven = strata.boundary([20.0 + d for d in WOBBLE], 0.0)
    assert uneven is not None
    assert uneven["kind"] == "ring" and uneven["offset"] is None, uneven
    assert abs(uneven["radius"] - 20) <= 1, uneven


def test_boundary_gives_up_when_too_few_sectors_are_measured() -> None:
    assert strata.boundary([20.0] * 5 + [None] * 11, 0.0) is None


def test_consensus_keeps_a_colour_squeezed_into_one_side_as_between() -> None:
    plain = [(WHITE, 2, 8), (DARK_RED, 9, 15), (WHITE, 16, 21)]
    pushed = [(WHITE, 2, 8), (DARK_RED, 9, 15), (DARKER_RED, 16, 21), (WHITE, 22, 27)]
    runs = [pushed if s in PUSHED else plain for s in range(SECTORS)]
    got = strata.consensus(runs, FILL)
    assert [layer["color"] for layer in got] == [WHITE, DARK_RED, WHITE], got
    assert [len(layer["starts"]) for layer in got] == [SECTORS] * 3, got
    assert got[0]["between"] == {} and got[1]["between"] == {}, got
    assert sorted(got[2]["between"]) == sorted(PUSHED), got
    assert all(run[0] == DARKER_RED for run in got[2]["between"].values()), got
    assert got[2]["starts"][0] == 22 and got[2]["starts"][8] == 16, got


def test_consensus_stops_where_the_next_colour_is_on_too_few_sectors() -> None:
    runs = [[(WHITE, 2, 8), (SCENE if s < 5 else 10 + s, 9, 30)] for s in range(SECTORS)]
    got = strata.consensus(runs, FILL)
    assert [layer["color"] for layer in got] == [WHITE], got


def test_consensus_skips_the_leftover_of_the_fill_edge() -> None:
    runs = [[(FILL, 0, 2), (WHITE, 2, 8)] for _ in range(SECTORS)]
    got = strata.consensus(runs, FILL)
    assert [layer["color"] for layer in got] == [WHITE], got
    assert got[0]["between"] == {}, got


def test_thin_end_reads_a_thin_line_and_skips_a_sector_that_runs_into_a_white_scene() -> None:
    black, white, gray = _lab_of((3, 1, 0)), _lab_of((246, 244, 242)), _lab_of((120, 120, 124))
    med = np.empty((SECTORS, 40, 3), np.float32)
    med[:, :20] = black
    med[:, 20:24] = white
    med[:, 24:] = gray
    med[3, 24:] = white
    cnt = np.full((SECTORS, 40), 100, np.int32)
    inner = [20.0] * SECTORS
    line = strata.line_color(med, cnt, inner)
    assert line is not None and np.linalg.norm(line - white) < 2, line
    ends = strata.thin_end(med, cnt, inner, line)
    assert ends == [None if s == 3 else 20.0 + 4 for s in range(SECTORS)], ends


def _mask(text: str, stroke: int, offsets: tuple[tuple[int, int], ...] = ((0, 0),)) -> np.ndarray:
    font = ImageFont.truetype(str(FONT), 130)
    out = np.zeros((HEIGHT, WIDTH), np.float32)
    for dx, dy in offsets:
        sheet = Image.new("L", (WIDTH, HEIGHT), 0)
        ImageDraw.Draw(sheet).text((WIDTH // 2 + dx, HEIGHT // 2 + dy - 10), text, font=font, fill=255, anchor="mm", stroke_width=stroke, stroke_fill=255)
        out = np.maximum(out, np.asarray(sheet, np.float32) / 255.0)
    return out


def _sweep(dx: int, dy: int) -> tuple[tuple[int, int], ...]:
    n = max(abs(dx), abs(dy))
    return tuple(sorted({(round(dx * k / n), round(dy * k / n)) for k in range(n + 1)}))


def _blocks(seed: int, low: int, high: int, cell: int = 15) -> np.ndarray:
    grid = np.random.default_rng(seed).integers(low, high, (HEIGHT // cell + 1, WIDTH // cell + 1, 3))
    return np.repeat(np.repeat(grid, cell, axis=0), cell, axis=1)[:HEIGHT, :WIDTH].astype(np.float32)


def _vgrad(top: tuple[int, int, int], bottom: tuple[int, int, int], alpha: np.ndarray) -> np.ndarray:
    rows = np.nonzero(alpha.any(axis=1))[0]
    t = np.clip((np.arange(HEIGHT) - rows.min()) / max(rows.max() - rows.min(), 1), 0, 1)[:, None, None]
    return np.asarray(top, np.float32) * (1 - t) + np.asarray(bottom, np.float32) * t


def _stack(scene: np.ndarray, coats: list[tuple[np.ndarray, object]]) -> np.ndarray:
    out = scene
    for alpha, color in coats:
        out = out * (1 - alpha[..., None]) + np.asarray(color, np.float32) * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _shift3() -> tuple[np.ndarray, np.ndarray]:
    text, moved = "うおおおお", ((6, 6),)
    fill = _mask(text, 0)
    coats = [(_mask(text, 41, moved), (0, 0, 0)), (_mask(text, 30, moved), (255, 255, 255)), (_mask(text, 12, moved), (0, 0, 0)),
             (_mask(text, 12), (0, 0, 0)), (fill, _vgrad((255, 162, 252), (254, 104, 251), fill))]
    return _stack(_blocks(5, 20, 110), coats), fill >= 0.5


def _retort() -> tuple[np.ndarray, np.ndarray]:
    text, dragged = "お前は口か", _sweep(8, 11)
    fill = _mask(text, 0)
    coats = [(_mask(text, 22, dragged), (246, 244, 242)), (_mask(text, 18, dragged), BLACK_RGB), (_mask(text, 7), YELLOW_RGB),
             (fill, _vgrad((190, 0, 32), (64, 6, 15), fill))]
    return _stack(_blocks(7, 120, 235), coats), fill >= 0.5


def _host() -> tuple[np.ndarray, np.ndarray]:
    text, dragged = "初めまして", _sweep(5, 6)
    fill = _mask(text, 0)
    scene = _blocks(9, 60, 200)
    scene[:, :260] = np.asarray((150, 67, 79), np.float32) + np.random.default_rng(1).normal(0, 4, (HEIGHT, 260, 3))
    coats = [(_mask(text, 19, dragged), WHITE_RGB), (_mask(text, 14, dragged), DARKER_RED_RGB), (_mask(text, 14), DARK_RED_RGB),
             (_mask(text, 7), WHITE_RGB), (fill, _vgrad((253, 21, 27), (213, 17, 24), fill))]
    return _stack(scene, coats), fill >= 0.5


def _read(rgb: np.ndarray, fill: np.ndarray) -> list[dict]:
    lab = to_lab(rgb)
    modes = layers.find_flat_modes(lab)
    centers = np.stack([m.lab for m in modes])
    similar = np.linalg.norm(centers[:, None] - centers[None], axis=2) < 25
    gy, gx = np.gradient(cv2.GaussianBlur(lab, (0, 0), 0.7), axis=(0, 1))
    grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    return strata.read(lab, fill, modes, similar, grad, 60, layers.RIM_MIN_SHARE, layers.RIM_MIN_SHARP)


def _colours(found: list[dict], expected: list[tuple[int, int, int]]) -> bool:
    return len(found) == len(expected) and all(np.linalg.norm(layer["lab"] - _lab_of(rgb)) < 15 for layer, rgb in zip(found, expected))


def _near(offset: tuple[float, float] | None, dx: float, dy: float) -> bool:
    return offset is not None and abs(offset[0] - dx) <= 1.5 and abs(offset[1] - dy) <= 1.5


def test_read_finds_three_layers_behind_a_front_glyph_with_a_moved_copy() -> None:
    found = _read(*_shift3())
    assert _colours(found, [BLACK_RGB, (255, 255, 255), BLACK_RGB]), found
    inner, white, outer = found
    assert inner["kind"] == "copy" and _near(inner["offset"], 6, 6), inner
    assert abs(inner["radius"] - 12) <= 1.5, inner
    assert white["kind"] == "moved" and _near(white["offset"], 6, 6), white
    assert abs(white["width"] - 18) <= 1.5, white
    assert outer["kind"] == "moved" and _near(outer["offset"], 6, 6), outer
    assert abs(outer["width"] - 11) <= 1.5, outer


def test_read_finds_a_dragged_black_layer_and_the_thin_white_line_around_it() -> None:
    found = _read(*_retort())
    assert _colours(found, [YELLOW_RGB, BLACK_RGB, (246, 244, 242)]), found
    yellow, black, line = found
    assert yellow["kind"] == "ring" and yellow["offset"] is None and abs(yellow["width"] - 7) <= 1.5, yellow
    assert black["kind"] == "copy" and _near(black["offset"], 8, 11), black
    assert abs(black["width"] - 11) <= 1.5, black
    assert abs(line["width"] - 4) <= 1.5, line
    assert _near(line["offset"], 8, 11), line


def test_read_reports_the_darker_copy_squeezed_between_two_layers() -> None:
    found = _read(*_host())
    assert _colours(found, [WHITE_RGB, DARK_RED_RGB, WHITE_RGB]), found
    white, red, outer = found
    assert white["kind"] == "ring" and abs(white["width"] - 7) <= 1.5, white
    assert red["kind"] == "copy" and _near(red["offset"], 5, 6), red
    assert abs(red["width"] - 7) <= 1.5, red
    assert red["between"] is not None and np.linalg.norm(red["between"]["lab"] - _lab_of(DARKER_RED_RGB)) < 15, red
    assert white["between"] is None and outer["between"] is None, found
    assert abs(outer["width"] - 5) <= 1.5 and _near(outer["offset"], 5, 6), outer
