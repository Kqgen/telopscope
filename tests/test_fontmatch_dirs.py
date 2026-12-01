# SPDX-License-Identifier: MIT
"""フォント照合の置き場: TELOPSCOPE_FONT_DIRS の足しの置き場のフォントが候補に入り、置き場が無くても落ちない。"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from telopscope import fontmatch as fm

FONTS = Path(__file__).resolve().parent / "fonts"
FONT = FONTS / "ZenKakuGothicNew-Black.ttf"


@pytest.fixture
def only_tmp_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Windows のフォント・利用者のフォントの置き場を空の置き場に替える（足しの置き場だけを見る）。"""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("WINDIR", str(empty))
    monkeypatch.setenv("LOCALAPPDATA", str(empty))
    monkeypatch.delenv(fm.EXTRA_FONT_DIRS_ENV, raising=False)
    return tmp_path


def test_font_in_extra_dir_becomes_a_candidate(only_tmp_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    extra = only_tmp_dirs / "extra" / "nested"
    extra.mkdir(parents=True)
    copied = shutil.copy(FONT, extra / "ExtraRounded.ttf")
    assert fm.candidates("これでいっか") == []  # 足しの置き場が無い間は候補が無い
    monkeypatch.setenv(fm.EXTRA_FONT_DIRS_ENV, f" {os.pathsep} {only_tmp_dirs / 'extra'} {os.pathsep}")
    assert only_tmp_dirs / "extra" in fm.default_font_dirs()
    assert [ref.path for ref in fm.candidates("これでいっか")] == [str(copied)]


def test_missing_extra_dir_does_not_break_matching(only_tmp_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(fm.EXTRA_FONT_DIRS_ENV, f"{only_tmp_dirs / 'no-such-dir'}{os.pathsep}{FONT}{os.pathsep}{FONTS}")  # 無い置き場・ファイルを指した物
    paths = [ref.path for ref in fm.candidates("これでいっか")]
    assert str(FONT) in paths


def test_win32_default_dirs_unchanged(only_tmp_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WINDIR", "C:/Windows")
    monkeypatch.setenv("LOCALAPPDATA", "D:/home/AppData/Local")
    assert fm.default_font_dirs() == [
        Path("C:/Windows") / "Fonts",
        Path("D:/home/AppData/Local") / "Microsoft" / "Windows" / "Fonts",
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Mac の置き場を本物のファイルで作る試験")
def test_darwin_default_dirs(only_tmp_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(only_tmp_dirs))
    assert fm.default_font_dirs() == [
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        only_tmp_dirs / "Library" / "Fonts",
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Mac の置き場を本物のファイルで作る試験")
def test_darwin_user_font_becomes_a_candidate(only_tmp_dirs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    user_fonts = only_tmp_dirs / "Library" / "Fonts"
    user_fonts.mkdir(parents=True)
    copied = shutil.copy(FONT, user_fonts / "UserRounded.ttf")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(only_tmp_dirs))
    monkeypatch.setattr(fm, "_font_files", lambda dirs: [Path(copied)] if user_fonts in dirs else [])
    assert [ref.path for ref in fm.candidates("これでいっか")] == [str(copied)]
