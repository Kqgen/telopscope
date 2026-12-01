# SPDX-License-Identifier: MIT
"""フォントの palt（かなや約物を字の幅に合わせて詰める、日本語の組みの機能）を効かせた時の字送り。

テロップは、かなを詰めた組み（動画編集ソフトの「プロポーショナル」）で作られることが多い。フォント照合
（telopscope.fontmatch）と字形の描画（telopscope.render）が、この字送りを同じに使う。
字送りは uharfbuzz で字の並びを組んで取る（カーニングと合字は切る。CSS の font-kerning:none に当たる）。
"""
from __future__ import annotations

from fontTools.ttLib import TTCollection, TTFont

_MEMO: dict[tuple, list[tuple[float, float]] | None] = {}
_MEMO_MAX = 20000
_OFF = {"kern": False, "liga": False, "clig": False, "calt": False}


def _variation_coords(path: str, index: int, variation: str) -> dict[str, float] | None:
    tt = TTCollection(path, lazy=True).fonts[index] if path.lower().endswith(".ttc") else TTFont(path, lazy=True)
    if "fvar" not in tt:
        return None
    names = tt["name"]
    for inst in tt["fvar"].instances:
        if str(names.getDebugName(inst.subfamilyNameID)) == variation:
            return dict(inst.coordinates)
    return None


def _shape(path: str, index: int, variation: str | None, text: str, feature: str | None) -> list[tuple[float, float]] | None:
    import uharfbuzz as hb

    face = hb.Face(hb.Blob.from_file_path(path), index)
    font = hb.Font(face)
    if variation:
        coords = _variation_coords(path, index, variation)
        if coords:
            font.set_variations(coords)
    buf = hb.Buffer()
    buf.add_codepoints([ord(c) for c in text])
    buf.guess_segment_properties()
    hb.shape(font, buf, dict(_OFF, **({feature: True} if feature else {})))
    infos, pos = buf.glyph_infos, buf.glyph_positions
    if len(infos) != len(text) or any(info.cluster != i for i, info in enumerate(infos)):
        return None  # 1 字 1 グリフに対応しない並び（合字・結合文字）は扱わない
    upem = float(face.upem)
    return [(p.x_offset / upem, p.x_advance / upem) for p in pos]


def palt_layout(path: str, index: int, variation: str | None, text: str, feature: str = "palt") -> list[tuple[float, float]] | None:
    """feature（palt＝かなと約物を詰める、halt＝約物だけを半角に詰める）を効かせた時の、字ごとの (左へのずらし, 送り)。
    単位は字の大きさ（1 = フォントの大きさ）。フォントに feature が無い・この文字列では詰まらない・読めない時は None。"""
    key = (path, int(index or 0), variation, text, feature)
    if key in _MEMO:
        return _MEMO[key]
    try:
        on = _shape(path, int(index or 0), variation, text, feature)
        off = _shape(path, int(index or 0), variation, text, None) if on else None
        got = on if on and off and any(abs(a[0] - b[0]) > 1e-4 or abs(a[1] - b[1]) > 1e-4 for a, b in zip(on, off)) else None
    except Exception:
        got = None
    if len(_MEMO) >= _MEMO_MAX:
        _MEMO.clear()
    _MEMO[key] = got
    return got


def palt_positions(layout: list[tuple[float, float]], size: float, tracking: float = 0.0) -> tuple[list[float], float]:
    """palt_layout の結果 → (字ごとの左端の x, 字送りの合計の幅)。字間 tracking は字ごとに足す（最後の字の後にも）。"""
    xs, x = [], 0.0
    for off, adv in layout:
        xs.append(x + off * size)
        x += adv * size + tracking
    return xs, x
