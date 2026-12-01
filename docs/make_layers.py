# SPDX-License-Identifier: MIT
"""docs/layers.png（入力・層・JSON）を作る（hero は docs/make_hero.py、docs/demo.gif は docs/make_demo.py）。入力は tests/fonts の OFL フォントで描いた合成のテロップだけを使う。

python docs/make_layers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import telopscope
from telopscope.layers import decompose_candidates

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "tests" / "fonts"
TEXT = "テロップ解析"
PANEL = (640, 360)
BG = (249, 248, 247)
CARD = (255, 255, 255)
LINE = (231, 229, 228)
INK = (33, 30, 26)
SUB = (100, 116, 139)
TILE = (226, 232, 240)
TILE_DARK = (51, 65, 85)


def caption_background(w: int = 760, h: int = 220) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    return np.stack([70 + 60 * xs / w, 110 + 40 * ys / h, 150 + 50 * xs / w], axis=2).astype(np.float32)


def synthetic_caption() -> Image.Image:
    back = caption_background()
    h, w = back.shape[:2]
    font = ImageFont.truetype(str(FONTS / "ZenKakuGothicNew-Black.ttf"), 110)
    origin = (40, 40)

    def mask(stroke: int, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).text((origin[0] + shift[0], origin[1] + shift[1]), TEXT, font=font, fill=255,
                               stroke_width=stroke, stroke_fill=255)
        return m

    shadow = np.asarray(mask(14, (7, 7)).filter(ImageFilter.GaussianBlur(3)), np.float32)[..., None] / 255 * 0.6
    out = back * (1 - shadow)
    for stroke, color in ((14, (255, 255, 255)), (6, (224, 0, 90))):
        a = np.asarray(mask(stroke), np.float32)[..., None] / 255
        out = out * (1 - a) + np.array(color, np.float32) * a
    a = np.asarray(mask(0), np.float32)[..., None] / 255
    ramp = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    fill = (1 - ramp) * np.array([255, 246, 120], np.float32) + ramp * np.array([255, 170, 0], np.float32)
    out = out * (1 - a) + fill * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _fill_colors(fill) -> list[str]:
    return fill["gradient"]["colors"] if isinstance(fill, dict) else [fill]


def layer_tiles(rgb: np.ndarray, style: dict) -> list[tuple[str, np.ndarray, list[str]]]:
    labels = decompose_candidates(rgb, top=1)[0].labels
    borders = style.get("borders") or []
    out = []
    for k, border in enumerate(borders):
        out.append((f"stroke {k + 1}  {border['width']:.1f} px  {border['color']}", labels == k, [border["color"]]))
    colors = _fill_colors(style["fill"])
    out.append(("fill  " + (f"{colors[0]} → {colors[-1]}" if len(colors) > 1 else colors[0]), labels == len(borders), colors))
    shadow = style.get("shadow")
    if shadow:
        outer = (labels >= 0).astype(np.float32)
        moved = cv2.warpAffine(outer, np.float32([[1, 0, shadow["dx"]], [0, 1, shadow["dy"]]]), outer.shape[::-1])
        moved = cv2.GaussianBlur(moved, (0, 0), max(float(shadow["blur"]), 0.1)) * float(shadow["opacity"])
        out.append((f"shadow  dx {shadow['dx']:.1f}  dy {shadow['dy']:.1f}  blur {shadow['blur']:.1f}", moved > 0.15,
                    [shadow["color"]]))
    return out


def _font(size: int, name: str = "ZenKakuGothicNew-Bold.ttf") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def _panel(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", PANEL, CARD)
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), title, font=_font(26), fill=INK)
    return image, draw


def _fit(picture: Image.Image, box: tuple[int, int]) -> Image.Image:
    scale = min(box[0] / picture.width, box[1] / picture.height)
    return picture.resize((int(picture.width * scale), int(picture.height * scale)), Image.LANCZOS)


def _paint(mask: np.ndarray, colors: list[str]) -> Image.Image:
    tile = np.empty(mask.shape + (3,), np.float32)
    tile[:] = TILE_DARK if min(sum(_rgb(c)) for c in colors) > 600 else TILE
    stops = np.array([_rgb(c) for c in colors], np.float32)
    t = np.linspace(0, len(stops) - 1, mask.shape[0])[:, None]
    lo = np.floor(t).astype(int).clip(0, len(stops) - 1)
    hi = np.minimum(lo + 1, len(stops) - 1)
    ramp = stops[lo[:, 0]] + (stops[hi[:, 0]] - stops[lo[:, 0]]) * (t - lo)
    tile[mask] = np.broadcast_to(ramp[:, None, :], tile.shape)[mask]
    return Image.fromarray(tile.astype(np.uint8))


def input_panel(caption: Image.Image) -> Image.Image:
    image, draw = _panel("1. Input")
    shown = _fit(caption, (592, 230))
    image.paste(shown, (24 + (592 - shown.width) // 2, 70 + (230 - shown.height) // 2))
    draw.text((24, 318), "A synthetic caption drawn with an OFL font", font=_font(17, "ZenKakuGothicNew-Regular.ttf"), fill=SUB)
    return image


def layers_panel(tiles: list[tuple[str, np.ndarray, list[str]]]) -> Image.Image:
    image, draw = _panel("2. Layers")
    cell = (288, 96)
    label = _font(15, "ZenKakuGothicNew-Bold.ttf")
    for i, (name, mask, colors) in enumerate(tiles[:4]):
        x, y = 24 + (i % 2) * (cell[0] + 16), 70 + (i // 2) * (cell[1] + 44)
        shown = _fit(_paint(mask, colors), cell)
        image.paste(shown, (x, y))
        draw.rectangle((x, y, x + shown.width - 1, y + shown.height - 1), outline=LINE)
        draw.text((x, y + shown.height + 6), name, font=label, fill=INK)
    return image


def _json_lines(style: dict) -> list[str]:
    colors = _fill_colors(style["fill"])
    fill = (json.dumps({"gradient": {"colors": [colors[0], "…", colors[-1]], "angle": style["fill"]["gradient"]["angle"]}}, ensure_ascii=False)
            if len(colors) > 1 else json.dumps(colors[0]))
    lines = ["{", f'  "fill": {fill},', '  "borders": [']
    borders = style.get("borders") or []
    lines += [f'    {json.dumps({"width": b["width"], "color": b["color"]})}{"," if k < len(borders) - 1 else ""}'
              for k, b in enumerate(borders)]
    lines.append("  ],")
    shadow = style.get("shadow")
    if shadow:
        lines.append(f'  "shadow": {json.dumps({k: shadow[k] for k in ("dx", "dy", "blur", "opacity")})},')
    if style.get("fonts"):
        top = style["fonts"][0]
        lines.append(f'  "fonts": [{json.dumps({k: top[k] for k in ("family", "weight", "size")}, ensure_ascii=False)}, …],')
    lines += [f'  "rmse": {style["rmse"]}', "}"]
    return lines


def json_panel(style: dict) -> Image.Image:
    image, draw = _panel("3. JSON")
    font = _font(14, "ZenKakuGothicNew-Regular.ttf")
    for i, line in enumerate(_json_lines(style)):
        draw.text((24, 70 + i * 22), line, font=font, fill=INK)
    draw.text((24, 318), "Measured style values only. Drawing the caption is up to your renderer.",
              font=_font(17, "ZenKakuGothicNew-Regular.ttf"), fill=SUB)
    return image


def main() -> None:
    caption = synthetic_caption()
    result = telopscope.analyze(caption, text=TEXT, font_dirs=[FONTS])
    style = result.to_dict()
    panels = [input_panel(caption), layers_panel(layer_tiles(np.asarray(caption), style)), json_panel(style)]
    sheet = Image.new("RGB", (PANEL[0] * 3 + 32, PANEL[1] + 16), BG)
    for i, p in enumerate(panels):
        sheet.paste(p, (8 + i * (PANEL[0] + 8), 8))
    sheet.save(ROOT / "docs" / "layers.png")


if __name__ == "__main__":
    main()
