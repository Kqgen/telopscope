# SPDX-License-Identifier: MIT
"""解析結果の dict から、JSON にしない作業用の配列（_ で始まる鍵）を外し、numpy の値を Python の値に直す。"""
from __future__ import annotations

import json
from typing import Any

import numpy as np


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def public_style(result: dict) -> dict:
    return _plain(result)


def to_json(style: dict) -> str:
    return json.dumps(public_style(style), ensure_ascii=False, indent=2) + "\n"


def top_font(style: dict) -> dict | None:
    fonts = style.get("fonts") or []
    return fonts[0] if fonts else None


def font_family(font: dict | None) -> str:
    if not font:
        return "sans-serif"
    if font.get("family"):
        return str(font["family"])
    name = str(font.get("font") or font.get("path") or "")
    stem = name.rsplit("/", 1)[-1].split("#", 1)[0].rsplit(".", 1)[0]
    return stem or "sans-serif"


def stroke_layers(style: dict) -> list[tuple[float, Any]]:
    """縁の層を外側→内側に (塗りの外形からの累積の太さ, 色の指定) で返す。"""
    borders = [b for b in style.get("borders") or [] if float(b.get("width") or 0) > 0]
    out, reach = [], sum(float(b["width"]) for b in borders)
    for b in borders:
        out.append((round(reach, 2), b["color"]))
        reach -= float(b["width"])
    return out


def gradient_of(paint: Any) -> dict | None:
    return paint.get("gradient") if isinstance(paint, dict) else None


def gradient_stops(gradient: dict) -> list[tuple[float, str]]:
    colors = list(gradient.get("colors") or [])
    stops = gradient.get("stops") or [i / max(len(colors) - 1, 1) for i in range(len(colors))]
    return [(float(s), str(c)) for s, c in zip(stops, colors)]


def first_color(paint: Any) -> str:
    gradient = gradient_of(paint)
    if gradient:
        colors = gradient.get("colors") or ["#000000"]
        return str(colors[0])
    return str(paint) if paint else "#000000"
