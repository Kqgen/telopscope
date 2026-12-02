# SPDX-License-Identifier: MIT
"""進み具合とエラーの文: 既定は英語、TELOPSCOPE_LANG=ja で日本語。CLI は stdout・stderr を UTF-8 で出す。"""
from __future__ import annotations

import os
import re
import subprocess
import sys

import pytest

from telopscope import messages

JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


def test_every_message_is_english_by_default_and_japanese_on_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TELOPSCOPE_LANG", raising=False)
    values = {"index": 1, "total": 2, "detail": "x", "region": (0, 0, 1, 1)}
    for key in messages._MESSAGES:
        assert not JAPANESE.search(messages.text(key, **values)), key
    monkeypatch.setenv("TELOPSCOPE_LANG", "ja")
    for key in messages._MESSAGES:
        assert JAPANESE.search(messages.text(key, **values)), key


def test_cli_writes_utf8_even_when_the_console_encoding_is_cp932() -> None:
    env = {**os.environ, "PYTHONIOENCODING": "cp932", "TELOPSCOPE_LANG": "ja"}
    done = subprocess.run([sys.executable, "-m", "telopscope", "analyze", "x.png", "--region", "1,2"],
                          env=env, capture_output=True, check=False)
    assert done.returncode == 2
    assert "x0,y0,x1,y1 の 4 つの数" in done.stderr.decode("utf-8")


def test_fit_progress_reports_text_not_message_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from telopscope.fit import _STAGES, _Progress

    monkeypatch.delenv("TELOPSCOPE_LANG", raising=False)
    sent = []
    stages = _Progress(lambda fraction, detail: sent.append(detail))
    for name in _STAGES:
        stages.enter(name)
        for _ in range(10):
            stages.tick()
    assert len(sent) == 2 * len(_STAGES)
    assert not set(sent) & set(messages._MESSAGES), sent
