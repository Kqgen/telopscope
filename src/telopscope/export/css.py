# SPDX-License-Identifier: MIT
"""解析結果を CSS の規則 1 つにする。

1 つの要素で表せる範囲に寄せる: 塗りは color か linear-gradient、縁は一番外の層の外形を -webkit-text-stroke（paint-order で塗りの下）、
落ち影と光彩は text-shadow。縁の全部の層は --telopscope-stroke-<n>-width / -color のカスタムプロパティにも書く（外側が 1）。
"""
from __future__ import annotations

from .style import first_color, font_family, gradient_of, gradient_stops, public_style, stroke_layers, top_font


def _css_angle(image_angle: float) -> float:
    return round((float(image_angle) + 90.0) % 360.0, 1)


def _fill_rules(fill) -> list[str]:
    gradient = gradient_of(fill)
    if not gradient:
        return [f"color: {fill or '#000000'};"]
    stops = ", ".join(f"{color} {round(pos * 100, 1)}%" for pos, color in gradient_stops(gradient))
    return [f"background: linear-gradient({_css_angle(gradient.get('angle', 90))}deg, {stops});",
            "-webkit-background-clip: text;", "background-clip: text;", "color: transparent;"]


def _alpha_hex(color: str, opacity: float) -> str:
    return f"{color}{int(round(max(0.0, min(1.0, float(opacity))) * 255)):02X}"


def _shadows(style: dict) -> list[str]:
    out = []
    for key in ("glow", "glow_outer"):
        glow = style.get(key)
        if glow:
            out.append(f"0 0 {round(2 * float(glow['blur']) + float(glow['spread']), 2)}px {_alpha_hex(glow['color'], glow['opacity'])}")
    shadow = style.get("shadow")
    if shadow:
        out.append(f"{shadow['dx']}px {shadow['dy']}px {round(2 * float(shadow['blur']), 2)}px "
                   f"{_alpha_hex(shadow['color'], shadow['opacity'])}")
    return out


def to_css(result: dict, selector: str = ".telop") -> str:
    style = public_style(result)
    font = top_font(style)
    rules = [f'font-family: "{font_family(font)}";']
    if font:
        if font.get("weight"):
            rules.append(f"font-weight: {font['weight']};")
        rules.append(f"font-size: {font['size']}px;")
        if float(font.get("tracking") or 0):
            rules.append(f"letter-spacing: {font['tracking']}px;")
        features = [f'"{name}"' for name in ("palt", "halt") if font.get(name)]
        if features:
            rules.append(f"font-feature-settings: {', '.join(features)};")
        if float(font.get("scale_x") or 1) != 1.0:
            rules += [f"transform: scaleX({font['scale_x']});", "transform-origin: left center;"]
    rules += _fill_rules(style.get("fill"))
    layers = stroke_layers(style)
    for n, (reach, paint) in enumerate(layers, start=1):
        rules += [f"--telopscope-stroke-{n}-width: {reach}px;", f"--telopscope-stroke-{n}-color: {first_color(paint)};"]
    if layers:
        reach, paint = layers[0]
        rules += [f"-webkit-text-stroke: {round(2 * reach, 2)}px {first_color(paint)};", "paint-order: stroke fill;",
                  "stroke-linejoin: round;"]
    shadows = _shadows(style)
    if shadows:
        rules.append(f"text-shadow: {', '.join(shadows)};")
    plate = style.get("plate")
    if plate:
        rules += [f"background-color: {_alpha_hex(plate['color'], plate.get('opacity', 1))};",
                  f"border-radius: {plate['radius']}px;",
                  f"padding: {plate.get('pad_y', 0)}px {plate.get('pad_x', 0)}px;"]
    body = "\n".join(f"  {rule}" for rule in rules)
    return f"{selector} {{\n{body}\n}}\n"
