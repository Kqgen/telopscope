# SPDX-License-Identifier: MIT
from __future__ import annotations

import os

_MESSAGES = {
    "plate": ("Looking for a background plate under the text", "背景プレート（字の下の板）を探す"),
    "layers": ("Splitting fill and stroke layers", "塗りと縁の層を分ける"),
    "fit": ("Fitting stroke widths, colours, shadow and glow (the longest step, 1-3 min)",
            "縁の太さ・色・影・光彩を描き直して当てはめる（いちばん長い。1〜3 分）"),
    "candidate": ("Candidate {index}/{total}: {detail}", "候補 {index}/{total}: {detail}"),
    "fonts": ("Rendering the text with your fonts and overlaying it", "手持ちのフォントで同じ文字列を描いて重ねる"),
    "stage_widths": ("Fitting stroke widths and colours", "縁の太さと色を当てはめる"),
    "stage_shadow": ("Looking for a drop shadow", "落ち影を探す"),
    "stage_effects": ("Trying extrusion and glow", "立体の影・光彩を試す"),
    "stage_finish": ("Refining widths and colours", "太さと色を詰め直す"),
    "need_rgb": ("Pass an RGB image (a height x width x 3 array)", "RGB の画像を渡してください（高さ×幅×3 の配列）"),
    "bad_region": ("region is too small or outside the image: {region}", "region が小さすぎるか画像の外です: {region}"),
    "region_arg": ("--region takes four numbers: x0,y0,x1,y1", "--region は x0,y0,x1,y1 の 4 つの数で渡してください"),
    "no_flat": ("No flat-colour region found", "単色の領域が見つからない"),
    "no_fill": ("No fill found", "塗りが見つからない"),
}


def text(key: str, **values: object) -> str:
    english, japanese = _MESSAGES[key]
    lang = os.environ.get("TELOPSCOPE_LANG", "").lower()
    return (japanese if lang.startswith("ja") else english).format(**values)
