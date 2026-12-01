# SPDX-License-Identifier: MIT
"""フォントのファイルから、CSS / SVG で指定する書体名（family）と太さ（weight）を読む。"""
from __future__ import annotations

from functools import lru_cache

from fontTools.ttLib import TTCollection, TTFont


@lru_cache(maxsize=256)
def family_and_weight(path: str, index: int = 0) -> tuple[str | None, int | None]:
    try:
        tt = TTCollection(path, lazy=True).fonts[index] if path.lower().endswith(".ttc") else TTFont(path, lazy=True)
        names = tt["name"]
        family = names.getDebugName(16) or names.getDebugName(1)
        weight = int(tt["OS/2"].usWeightClass) if "OS/2" in tt else None
    except Exception:
        return None, None
    return (str(family) if family else None), weight


def with_names(fonts: list[dict]) -> list[dict]:
    out = []
    for font in fonts:
        family, weight = family_and_weight(str(font.get("path") or ""), int(font.get("index") or 0))
        out.append(dict(font, family=family, weight=weight))
    return out
