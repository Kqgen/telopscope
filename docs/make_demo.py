# SPDX-License-Identifier: MIT
"""docs/demo.gif を作る: 入力 → 層 → 書き出した SVG をブラウザで表示 → SVG の文字を書き換えて表示。

pip install playwright && playwright install chromium
python docs/make_demo.py
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import telopscope
from make_layers import FONTS, ROOT, SUB, TEXT, _fit, _font, _panel, caption_background, input_panel, layer_tiles, layers_panel, synthetic_caption

EDITED = "自由に変更！"
FACES = (("Zen Kaku Gothic New", "ZenKakuGothicNew-Black.ttf", "900"), ("Zen Kaku Gothic New", "ZenKakuGothicNew-Bold.ttf", "700"),
         ("Zen Kaku Gothic New", "ZenKakuGothicNew-Regular.ttf", "400"))


def browser_shots(svgs: list[str], background: Image.Image, shift: tuple[float, float] = (0, 0)) -> list[Image.Image]:
    w, h = background.size
    faces = "".join(f'@font-face{{font-family:"{fam}";src:url("{(FONTS / fn).as_uri()}");font-weight:{wt};}}' for fam, fn, wt in FACES)
    shots = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        back = Path(tmp) / "back.png"
        background.save(back)
        browser = p.chromium.launch()
        for i, svg in enumerate(svgs):
            sw, sh = (float(v) for v in re.search(r'width="([\d.]+)" height="([\d.]+)"', svg).groups())
            page = browser.new_page(viewport={"width": w, "height": h})
            html = Path(tmp) / f"{i}.html"
            html.write_text(f'<!doctype html><meta charset="utf-8"><style>{faces}html,body{{margin:0;width:{w}px;height:{h}px;overflow:hidden}}'
                            f'body{{background:url("{back.as_uri()}")}}svg{{position:absolute;left:{(w - sw) / 2 + shift[0]}px;top:{(h - sh) / 2 + shift[1]}px}}</style>{svg}',
                            encoding="utf-8")
            page.goto(html.as_uri())
            page.evaluate("document.fonts.ready")
            page.wait_for_timeout(300)
            shot = Path(tmp) / f"{i}.png"
            page.screenshot(path=str(shot))
            shots.append(Image.open(shot).convert("RGB"))
            page.close()
        browser.close()
    return shots


def text_center(picture: Image.Image, background: Image.Image) -> np.ndarray:
    diff = np.abs(np.asarray(picture, np.float32) - np.asarray(background, np.float32)).sum(axis=2)
    ys, xs = np.nonzero(diff > 60)
    return np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])


def svg_panel(title: str, shot: Image.Image, note: str) -> Image.Image:
    image, draw = _panel(title)
    shown = _fit(shot, (592, 230))
    image.paste(shown, (24 + (592 - shown.width) // 2, 70 + (230 - shown.height) // 2))
    draw.text((24, 318), note, font=_font(17, "ZenKakuGothicNew-Regular.ttf"), fill=SUB)
    return image


def main() -> None:
    caption = synthetic_caption()
    result = telopscope.analyze(caption, text=TEXT, font_dirs=[FONTS])
    style = result.to_dict()
    svg = result.to_svg()
    background = Image.fromarray(np.clip(caption_background(caption.width, caption.height), 0, 255).astype(np.uint8))
    first, = browser_shots([svg], background)
    shift = tuple(text_center(caption, background) - text_center(first, background))
    exported, edited = browser_shots([svg, svg.replace(f">{TEXT}<", f">{EDITED}<")], background, shift)
    frames = [input_panel(caption), layers_panel(layer_tiles(np.asarray(caption), style)),
              svg_panel("3. Exported SVG", exported, "The exported SVG shown in a browser, placed over the same background"),
              svg_panel("4. Edit the SVG", edited, f"Only the text in the SVG changed: {TEXT} → {EDITED}")]
    frames[0].save(ROOT / "docs" / "demo.gif", save_all=True, append_images=frames[1:], duration=[1600, 2400, 2400, 2800], loop=0)


if __name__ == "__main__":
    main()
