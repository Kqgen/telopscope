# SPDX-License-Identifier: MIT
"""Glyph rasterizer for font matching only.

フォント照合(fontmatch)で、候補のフォントで同じ文字列の単色の形を描く。縁・影・光彩・グラデ・背景プレートは描かない。
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=256)
def _open_font(path: str, size: int, index: int, variation: str | None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, size, index=index)
    if variation:
        f.set_variation_by_name(variation)
    return f


@dataclass
class FontRef:
    path: str
    index: int = 0
    variation: str | None = None  # 可変フォントの名前付きインスタンス

    def load(self, size: int) -> ImageFont.FreeTypeFont:
        return _open_font(self.path, size, self.index, self.variation)

    @property
    def label(self) -> str:
        s = Path(self.path).name
        if self.index:
            s += f"#{self.index}"
        if self.variation:
            s += f"[{self.variation}]"
        return s


@dataclass
class TelopStyle:
    text: str
    font: FontRef
    size: int
    fill: tuple  # 単色 (r,g,b)
    tracking: float = 0.0  # 字間(px)
    scale_x: float = 1.0  # 長体(<1)・平体は縦横の倍率で表す。字形と字送りに掛かり、縁の太さは変わらない
    scale_y: float = 1.0
    skew: float = 0.0  # 斜体の傾き(度。正で上が右へ倒れる)。基準線を軸に字形を傾け、縁は傾けた字形の周りに付ける
    palt: bool = False  # かなを詰めた字送り(フォントの palt)で組む。フォントに palt が無い時は効かない
    halt: bool = False  # 約物(かっこ・句読点)だけを半角に詰めた字送り(フォントの halt)で組む。palt と同時には使わない


def feature_of(palt: bool, halt: bool) -> str | None:
    return "palt" if palt else "halt" if halt else None


def _palt_xs(style: TelopStyle) -> tuple[list, float] | None:
    """palt・halt で組んだ各文字の左端の x と送りの幅。どちらでも組まない・フォントに無い時は None。"""
    feature = feature_of(style.palt, style.halt)
    if not feature:
        return None
    from ._palt import palt_layout, palt_positions
    layout = palt_layout(style.font.path, style.font.index, style.font.variation, style.text, feature)
    return palt_positions(layout, style.size, style.tracking) if layout else None


def char_positions(style: TelopStyle, font=None) -> list:
    """各文字の左端の x(origin からの距離)。字間 0 は文字列全体の字送り(カーニング込み)、字間ありは1文字ずつ。"""
    palt = _palt_xs(style)
    if palt:
        return palt[0]
    font = font or style.font.load(style.size)
    xs, x = [], 0.0
    for i, ch in enumerate(style.text):
        if style.tracking == 0:
            xs.append(font.getlength(style.text[:i]) if i else 0.0)
        else:
            xs.append(x)
            x += font.getlength(ch) + style.tracking
    return xs


def _glyph_mask(style: TelopStyle, canvas: tuple, origin: tuple, stroke: int = 0, only=None) -> Image.Image:
    font = style.font.load(style.size)
    m = Image.new("L", canvas, 0)
    d = ImageDraw.Draw(m)
    x, y = origin
    if only is not None or _palt_xs(style):  # 選んだ文字だけ(部分強調の塗り)・palt の組み。置き方は全体を描く時と同じ
        for i, px in enumerate(char_positions(style, font)):
            if only is None or i in only:
                d.text((x + px, y), style.text[i], font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        return m
    if style.tracking == 0:
        d.text((x, y), style.text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        return m
    for ch in style.text:
        d.text((x, y), ch, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        x += font.getlength(ch) + style.tracking
    return m


def text_mask(style: TelopStyle, canvas: tuple, origin: tuple, stroke: int = 0, only=None) -> Image.Image:
    """文字(+stroke 幅の縁取り)の8bitマスク。tracking があれば1文字ずつ置く。only は描く文字の番号の集合。

    長体・平体(scale_x/scale_y≠1)・斜体(skew≠0)は、字形を origin を中心に伸縮し、基準線を軸に傾けてから、
    均一な太さの縁を付ける(縁は伸縮・傾斜しない。制作ソフトの「文字の縦横比」「斜体」と同じ扱い)。
    """
    if style.scale_x == 1.0 and style.scale_y == 1.0 and style.skew == 0.0:
        return _glyph_mask(style, canvas, origin, stroke, only)
    import cv2
    from scipy import ndimage as ndi
    ss = 4  # 縁の距離計算は4倍の解像度で
    w, h = canvas
    from dataclasses import replace
    big = replace(style, size=style.size * ss, tracking=style.tracking * ss)
    g = np.asarray(_glyph_mask(big, (w * ss, h * ss), (origin[0] * ss, origin[1] * ss), 0, only), np.float32) / 255
    ox, oy = origin[0] * ss, origin[1] * ss
    sx, sy = style.scale_x, style.scale_y
    k = float(np.tan(np.deg2rad(style.skew)))
    yb = oy + sy * big.font.load(big.size).getmetrics()[0]  # 傾ける軸 = 伸縮後の基準線
    # x' = ox + sx(x-ox) + k(yb - y'),  y' = oy + sy(y-oy)
    M = np.float32([[sx, -k * sy, ox * (1 - sx) + k * yb - k * oy * (1 - sy)], [0, sy, oy * (1 - sy)]])
    g = cv2.warpAffine(g, M, (w * ss, h * ss), flags=cv2.INTER_LINEAR)
    if stroke > 0:
        dist = ndi.distance_transform_edt(g < 0.5)
        g = np.clip(stroke * ss - dist + 0.5, 0, 1)
    out = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def text_extent(style: TelopStyle) -> tuple:
    font = style.font.load(style.size)
    x0, y0, x1, y1 = font.getbbox(style.text)
    width = font.getlength(style.text) + style.tracking * (len(style.text) - 1)
    palt = _palt_xs(style)
    if palt:  # 字ごとの墨の範囲を、palt で組んだ位置に置いて合わせる
        boxes = [font.getbbox(ch) for ch in style.text]
        x0 = min(px + b[0] for px, b in zip(palt[0], boxes))
        x1 = max(px + b[2] for px, b in zip(palt[0], boxes))
        width = palt[1] - style.tracking
    sx, sy = style.scale_x, style.scale_y
    k = abs(float(np.tan(np.deg2rad(style.skew))))
    lean = k * (y1 - y0) * sy  # 傾けると上下の端が横にずれる分だけ広く取る
    return x0 * sx - lean, y0 * sy, max(x1, width) * sx + lean, y1 * sy
