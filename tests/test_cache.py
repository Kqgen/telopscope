# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from telopscope import fontmatch as fm
from telopscope.render import FontRef

FONT = Path(__file__).resolve().parent / "fonts" / "ZenKakuGothicNew-Black.ttf"


def test_font_load_returns_the_same_object_for_the_same_key() -> None:
    ref = FontRef(str(FONT))
    assert ref.load(40) is FontRef(str(FONT)).load(40)
    assert ref.load(40) is not ref.load(41)


def test_render_alpha_is_reused_and_read_only() -> None:
    ref = FontRef(str(FONT))
    a = fm._render_alpha(ref, "テロップ", 60, 0.0, 1.0, None)
    b = fm._render_alpha(FontRef(str(FONT)), "テロップ", 60, 0.0, 1.0, None)
    assert a is b
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        a[0, 0] = 1.0


def _font_at(root: Path, mtime_ns: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    f = root / "x.ttf"
    shutil.copy(FONT, f)
    os.utime(f, ns=(mtime_ns, mtime_ns))
    return f


def test_signature_keeps_the_absolute_path(tmp_path: Path) -> None:
    a = _font_at(tmp_path / "a", 1_000_000_000)
    b = _font_at(tmp_path / "b", 1_000_000_000)
    assert fm._signature([a]) != fm._signature([b])


def test_signature_changes_when_a_font_is_modified(tmp_path: Path) -> None:
    f = _font_at(tmp_path / "a", 1_000_000_000)
    before = fm._signature([f])
    os.utime(f, ns=(2_000_000_000, 2_000_000_000))
    assert fm._signature([f]) != before


def test_cache_round_trip_stays_in_the_given_place(tmp_path: Path) -> None:
    f = _font_at(tmp_path / "fonts", 1_000_000_000)
    cache = tmp_path / "cache" / "fonts.npz"
    entries = fm.build_index([f])
    assert entries
    fm._write_cache(cache, fm._signature([f]), entries)
    assert cache.is_file()
    read = fm._read_cache(cache, fm._signature([f]))
    assert [(ref.path, ref.index, ref.variation) for ref, _ in read] == [(ref.path, ref.index, ref.variation) for ref, _ in entries]
    assert fm._read_cache(cache, "other") is None


def test_load_index_writes_the_cache_only_where_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fm, "_INDEX_MEMO", {})
    fonts = tmp_path / "fonts"
    _font_at(fonts, 1_000_000_000)
    cache = tmp_path / "cache" / "fonts.npz"
    first = fm.load_index([fonts], cache)
    assert first and cache.is_file()
    assert sorted(p.name for p in tmp_path.rglob("*.npz")) == ["fonts.npz"]
    monkeypatch.setattr(fm, "_INDEX_MEMO", {})
    monkeypatch.setattr(fm, "build_index", lambda files: pytest.fail("the cache should be read"))
    assert [ref.path for ref, _ in fm.load_index([fonts], cache)] == [ref.path for ref, _ in first]
