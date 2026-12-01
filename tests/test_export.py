# SPDX-License-Identifier: MIT
"""JSON / CSS / SVG の書き出し: 作業用の配列を外し、塗り・縁の層・影・光彩・背景プレート・書体を書く。"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from telopscope import export

FONT = Path(__file__).resolve().parent / "fonts" / "NotoSerifJP-Black.otf"

STYLE = {
    "fill": {"gradient": {"colors": ["#FFFFFF", "#FFE600"], "angle": 90.0}},
    "borders": [{"width": 6.0, "color": "#FFFFFF"}, {"width": 3.0, "color": "#E0005A"}],
    "shadow": {"dx": 4.0, "dy": 5.0, "blur": 2.0, "opacity": 0.6, "color": "#000000"},
    "glow": {"color": "#00D0FF", "spread": 3.0, "blur": 6.0, "opacity": 0.8},
    "plate": {"x": 0, "y": 0, "w": 100, "h": 40, "radius": 8.0, "color": "#0F0D2F", "opacity": 1.0, "pad_x": 12.0, "pad_y": 4.0},
    "text": "サンプル",
    "fonts": [{"font": "X.ttf", "path": "/fonts/X.ttf", "family": "Example Sans", "weight": 700, "size": 64,
               "tracking": -2.0, "scale_x": 1.0, "palt": True, "halt": False, "iou": np.float32(0.95)}],
    "rmse": np.float64(4.5),
    "_alpha_fill": np.zeros((2, 2)),
}


def test_json_drops_work_arrays_and_numpy_values() -> None:
    data = json.loads(export.to_json(STYLE))
    assert "_alpha_fill" not in data
    assert data["rmse"] == 4.5 and isinstance(data["fonts"][0]["iou"], float)


def test_stroke_layers_are_cumulative_from_the_outside() -> None:
    assert export.style.stroke_layers(STYLE) == [(9.0, "#FFFFFF"), (3.0, "#E0005A")]


def test_css_has_font_fill_outer_stroke_and_shadows() -> None:
    css = export.to_css(STYLE, ".caption")
    assert css.startswith(".caption {")
    assert 'font-family: "Example Sans";' in css and "font-weight: 700;" in css and "font-size: 64px;" in css
    assert "letter-spacing: -2.0px;" in css and 'font-feature-settings: "palt";' in css
    assert "linear-gradient(180.0deg, #FFFFFF 0.0%, #FFE600 100.0%)" in css
    assert "-webkit-text-stroke: 18.0px #FFFFFF;" in css and "paint-order: stroke fill;" in css
    assert "--telopscope-stroke-2-width: 3.0px;" in css and "--telopscope-stroke-2-color: #E0005A;" in css
    assert "text-shadow: 0 0 15.0px #00D0FFCC, 4.0px 5.0px 4.0px #00000099;" in css
    assert "border-radius: 8.0px;" in css and "padding: 4.0px 12.0px;" in css


def test_svg_is_well_formed_and_draws_layers_outside_in() -> None:
    svg = export.to_svg(STYLE)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    texts = root.findall(f".//{ns}text")
    assert all(t.text == "サンプル" for t in texts)
    widths = [t.get("stroke-width") for t in texts]
    assert widths[-3:] == ["18.0", "6.0", None]
    assert texts[-1].get("fill") == "url(#fill)"
    assert root.find(f".//{ns}linearGradient").get("y2") == "1.0000"
    assert root.find(f".//{ns}rect").get("fill") == "#0F0D2F"
    assert len(root.findall(f".//{ns}filter")) == 2


def test_svg_and_css_work_without_fonts_or_borders() -> None:
    plain = {"fill": "#FFFFFF", "borders": [], "shadow": None}
    assert "color: #FFFFFF;" in export.to_css(plain)
    root = ET.fromstring(export.to_svg(plain, text="A&B"))
    assert [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")] == ["A&B"]


def test_svg_draws_the_plate_where_and_as_large_as_it_was_found_and_centers_the_text_on_it() -> None:
    plate = {"x": 100, "y": 70, "w": 1081, "h": 221, "radius": 40.0, "color": "#F2EADD", "opacity": 1.0, "pad_x": 208.8, "pad_y": 47.4}
    root = ET.fromstring(export.to_svg(dict(STYLE, plate=plate)))
    ns = "{http://www.w3.org/2000/svg}"
    rect = root.find(f".//{ns}rect")
    assert [float(rect.get(k)) for k in ("x", "y", "width", "height", "rx")] == [100, 70, 1081, 221, 40]
    left, top, width, height = (float(v) for v in root.get("viewBox").split())
    assert left <= 100 and top <= 70 and left + width >= 1181 and top + height >= 291
    texts = root.findall(f".//{ns}text")
    assert all(float(t.get("x")) == 640.5 and float(t.get("y")) == 180.5 for t in texts)
    assert all(t.get("text-anchor") == "middle" and t.get("dominant-baseline") == "central" for t in texts)


def test_svg_gradient_spans_the_ink_of_each_layer_like_the_fit_does() -> None:
    font = dict(STYLE["fonts"][0], path=str(FONT), family="Noto Serif JP", size=120, tracking=0.0, palt=False)
    style = dict(STYLE, fonts=[font], plate=None, glow=None, borders=[{"width": 8.0, "color": {"gradient": {"colors": ["#000000", "#FFFFFF"], "angle": 90.0}}}])
    root = ET.fromstring(export.to_svg(style, text="金賞受賞"))
    ns = "{http://www.w3.org/2000/svg}"
    grads = {g.get("id"): g for g in root.iter(f"{ns}linearGradient")}
    assert all(g.get("gradientUnits") == "userSpaceOnUse" for g in grads.values())
    base = float(root.find(f".//{ns}text").get("y"))
    fill_top, fill_bottom = (float(grads["fill"].get(k)) for k in ("y1", "y2"))
    assert base - 120 < fill_top < base - 80 and base - 5 < fill_bottom < base + 15
    stroke_top, stroke_bottom = (float(grads["stroke0"].get(k)) for k in ("y1", "y2"))
    assert abs(fill_top - stroke_top - 8) < 0.01 and abs(stroke_bottom - fill_bottom - 8) < 0.01
