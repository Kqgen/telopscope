# SPDX-License-Identifier: MIT
"""解析結果と文字列から、層を重ねた SVG（<text> を外側の縁から順に、最後に塗り）を作る。

縁の層は、塗りの外形からその層の外端までの累積の太さの 2 倍の stroke（角は丸）で描く。落ち影は一番外の形をずらしてぼかした物、
光彩は一番外の形を spread 広げてぼかした物、背景プレートは角丸の矩形。字形はブラウザ（SVG を表示する側）のフォントで描かれる。
グラデは解析と同じく層の字の外接範囲で 0→1 に掛ける（フォントのファイルが読めない時は <text> の箱）。
"""
from __future__ import annotations

import math
from html import escape

from ..render import FontRef
from .style import font_family, gradient_of, gradient_stops, public_style, stroke_layers, top_font

_JOIN = 'stroke-linejoin="round" stroke-linecap="round"'


def _ink_box(font: dict | None, text: str, size: float, tracking: float, x: float, y: float, centered: bool):
    """塗りの字の外接範囲（SVG の座標）。解析のグラデの位置はこの範囲で 0→1。フォントのファイルが読めない時は None。"""
    if not font or not font.get("path") or not text:
        return None
    try:
        face = FontRef(str(font["path"]), int(font.get("index") or 0), font.get("variation")).load(max(int(round(size)), 1))
    except (OSError, ValueError):
        return None
    mask, (ox, oy) = face.getmask2(text, mode="L", anchor="ls")
    bbox = mask.getbbox()
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox[0] + ox, bbox[1] + oy, bbox[2] + ox, bbox[3] + oy
    if centered:
        ascent, descent = face.getmetrics()
        x -= (face.getlength(text) + tracking * len(text)) / 2
        y += (ascent - descent) / 2
    return x + x0, y + y0, x + x1 + tracking * max(len(text) - 1, 0), y + y1


def _gradient_line(a: float, box, grow: float) -> tuple[float, float, float, float, str]:
    if box is None:
        return 0.5 - math.cos(a) / 2, 0.5 - math.sin(a) / 2, 0.5 + math.cos(a) / 2, 0.5 + math.sin(a) / 2, ""
    left, top, right, bottom = box[0] - grow, box[1] - grow, box[2] + grow, box[3] + grow
    dx, dy = math.cos(a), math.sin(a)
    proj = [x * dx + y * dy for x in (left, right) for y in (top, bottom)]
    cx, cy = (left + right) / 2, (top + bottom) / 2
    mid = cx * dx + cy * dy
    lo, hi = min(proj) - mid, max(proj) - mid
    return cx + dx * lo, cy + dy * lo, cx + dx * hi, cy + dy * hi, ' gradientUnits="userSpaceOnUse"'


def _paint(paint, gid: str, defs: list[str], box=None, grow: float = 0.0) -> str:
    gradient = gradient_of(paint)
    if not gradient:
        return escape(str(paint or "#000000"))
    x1, y1, x2, y2, units = _gradient_line(math.radians(float(gradient.get("angle", 90))), box, grow)
    stops = "".join(f'<stop offset="{round(pos, 4)}" stop-color="{escape(color)}"/>' for pos, color in gradient_stops(gradient))
    defs.append(f'<linearGradient id="{gid}"{units} x1="{x1:.4f}" y1="{y1:.4f}" x2="{x2:.4f}" y2="{y2:.4f}">{stops}</linearGradient>')
    return f"url(#{gid})"


def _text(attrs: str, body: str, fill: str, stroke: str | None = None, width: float = 0.0, extra: str = "") -> str:
    line = f'stroke="{stroke}" stroke-width="{round(2 * width, 2)}" {_JOIN}' if stroke and width > 0 else ""
    return f'<text {attrs} fill="{fill}" {line} {extra}>{body}</text>'


def _blur_filter(fid: str, sigma: float, defs: list[str]) -> str:
    defs.append(f'<filter id="{fid}" x="-50%" y="-50%" width="200%" height="200%">'
                f'<feGaussianBlur stdDeviation="{round(float(sigma), 2)}"/></filter>')
    return f'filter="url(#{fid})"'


def _plate_layout(plate: dict, padding: int) -> tuple[tuple[float, float, float, float], tuple[float, float], str]:
    x, y, w, h = (float(plate[k]) for k in ("x", "y", "w", "h"))
    box = (x - padding / 2, y - padding / 2, w + padding, h + padding)
    return box, (x + w / 2, y + h / 2), ' text-anchor="middle" dominant-baseline="central"'


def to_svg(result: dict, text: str | None = None, padding: int = 40) -> str:
    style = public_style(result)
    text = text if text is not None else style.get("text") or ""
    font = top_font(style)
    size = float(font["size"]) if font else 64.0
    tracking = float(font.get("tracking") or 0) if font else 0.0
    scale_x = float(font.get("scale_x") or 1) if font else 1.0
    layers = stroke_layers(style)
    outer = layers[0][0] if layers else 0.0
    plate = style.get("plate")
    if plate:
        box, (tx, ty), place = _plate_layout(plate, padding)
    else:
        pad = padding + outer
        box = (0.0, 0.0, round(2 * pad + size * max(len(text), 1) * scale_x + tracking * max(len(text) - 1, 0)), round(2 * pad + size * 1.3))
        tx, ty, place = pad, pad + size, ""
    features = [name for name in ("palt", "halt") if font and font.get(name)]
    feature_css = f"font-feature-settings:{','.join(repr(f) for f in features)};" if features else ""
    weight = f' font-weight="{font["weight"]}"' if font and font.get("weight") else ""
    attrs = (f'x="{tx:.2f}" y="{ty:.2f}"{place} font-family="{escape(font_family(font))}" font-size="{size:g}"{weight} '
             f'letter-spacing="{tracking:g}" style="font-kerning:none;{feature_css}"')
    body, defs, parts = escape(text), [], []
    if plate:
        parts.append(f'<rect x="{plate["x"]}" y="{plate["y"]}" width="{plate["w"]}" height="{plate["h"]}" '
                     f'rx="{plate["radius"]}" fill="{escape(plate["color"])}" fill-opacity="{plate.get("opacity", 1)}"/>')
    for i, key in enumerate(("glow_outer", "glow")):
        glow = style.get(key)
        if glow:
            blur = _blur_filter(f"glow{i}", glow["blur"], defs)
            parts.append(_text(attrs, body, escape(glow["color"]), escape(glow["color"]), outer + float(glow["spread"]),
                               f'opacity="{glow["opacity"]}" {blur}'))
    shadow = style.get("shadow")
    if shadow:
        blur = _blur_filter("shadow", shadow["blur"], defs) if float(shadow["blur"]) > 0 else ""
        parts.append(f'<g transform="translate({shadow["dx"]} {shadow["dy"]})" opacity="{shadow["opacity"]}">'
                     + _text(attrs, body, escape(shadow["color"]), escape(shadow["color"]), outer, blur) + "</g>")
    ink = _ink_box(font, text, size, tracking, tx, ty, bool(plate))
    for n, (reach, paint) in enumerate(layers):
        color = _paint(paint, f"stroke{n}", defs, ink, reach)
        parts.append(_text(attrs, body, color, color, reach))
    parts.append(_text(attrs, body, _paint(style.get("fill"), "fill", defs, ink)))
    group = "".join(parts)
    if scale_x != 1.0:
        group = f'<g transform="translate({tx:.2f} 0) scale({scale_x:g} 1) translate({-tx:.2f} 0)">{group}</g>'
    defs_xml = f"<defs>{''.join(defs)}</defs>" if defs else ""
    left, top, width, height = box
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height:g}" viewBox="{left:g} {top:g} {width:g} {height:g}">'
            f"{defs_xml}{group}</svg>\n")
