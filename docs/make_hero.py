# SPDX-License-Identifier: MIT
"""docs/hero.png を作る: 行ごとに「入力の合成テロップ｜telopscope の値から書き出した SVG をブラウザで表示した物」を並べる。

入力は tests/fonts の OFL フォントで描いた合成のテロップだけを使う。層と JSON は docs/make_layers.py（docs/layers.png）。

pip install playwright scipy && playwright install chromium
python docs/make_hero.py [作業フォルダ]
"""
from __future__ import annotations

import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from playwright.sync_api import sync_playwright
from scipy import ndimage as ndi

import telopscope

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "tests" / "fonts"
W, H = 900, 220
PAD, HEAD, ROW_FOOT = 32, 156, 144
BG, INK, SUB = "#F9F8F7", "#211E1A", "#64748B"
FACES = (("BIZ UDPGothic", "BIZUDPGothic-Bold.ttf", "bold"), ("BIZ UDPGothic", "BIZUDPGothic-Bold.ttf", "normal"),
         ("Noto Sans JP", "NotoSansJP-Bold.otf", "bold"), ("Noto Sans JP", "NotoSansJP-Bold.otf", "normal"),
         ("Noto Serif JP", "NotoSerifJP-Black.otf", "900"), ("Noto Serif JP", "NotoSerifJP-Black.otf", "normal"),
         ("Zen Kaku Gothic New", "ZenKakuGothicNew-Black.ttf", "900"), ("Zen Kaku Gothic New", "ZenKakuGothicNew-Bold.ttf", "bold"),
         ("Zen Kaku Gothic New", "ZenKakuGothicNew-Bold.ttf", "normal"))


def background(c1, c2, seed: int) -> np.ndarray:
    ys, xs = np.mgrid[0:H, 0:W]
    t = (xs / W * 0.6 + ys / H * 0.4)[..., None]
    out = np.array(c1, np.float32) * (1 - t) + np.array(c2, np.float32) * t
    return np.clip(out + np.random.default_rng(seed).normal(0, 3, out.shape), 0, 255)


def mask(text: str, font: str, size: int, stroke: float = 0, dx: int = 0, dy: int = 0) -> np.ndarray:
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((W // 2 + dx, H // 2 + dy), text, font=ImageFont.truetype(str(FONTS / font), size), fill=255, anchor="mm")
    a = np.asarray(im, np.float32) / 255.0
    if stroke <= 0:
        return a
    return np.maximum(a, np.clip(stroke + 0.5 - ndi.distance_transform_edt(a < 0.5), 0, 1))


def blur(a: np.ndarray, sigma: float, gain: float = 1.0) -> np.ndarray:
    im = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    return np.clip(np.asarray(im, np.float32) / 255.0 * gain, 0, 1)


def over(out: np.ndarray, a: np.ndarray, color) -> np.ndarray:
    a = a[..., None]
    return out * (1 - a) + np.asarray(color, np.float32) * a


def vertical(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    ys = np.linspace(0, 1, H)
    return np.stack([np.interp(ys, [p for p, _ in stops], [c[k] for _, c in stops]) for k in range(3)], axis=1)[:, None, :]


def gold(text: str, back: np.ndarray) -> np.ndarray:
    font, size = "NotoSerifJP-Black.otf", 120
    out = over(back, blur(mask(text, font, size, 8, 6, 6), 3) * 0.7, (0, 0, 0))
    out = over(out, mask(text, font, size, 8), (70, 35, 5))
    fill = vertical([(0.25, (255, 246, 196)), (0.48, (240, 190, 60)), (0.52, (190, 120, 20)), (0.75, (250, 215, 110))])
    a = mask(text, font, size)[..., None]
    return out * (1 - a) + fill * a


def double_stroke(text: str, back: np.ndarray) -> np.ndarray:
    font, size = "ZenKakuGothicNew-Black.ttf", 120
    out = over(back, blur(mask(text, font, size, 18, 6, 6), 3) * 0.6, (0, 0, 0))
    for stroke, color in ((18, (255, 255, 255)), (7, (225, 0, 95)), (0, (255, 224, 0))):
        out = over(out, mask(text, font, size, stroke), color)
    return out


def neon(text: str, back: np.ndarray) -> np.ndarray:
    font, size = "BIZUDPGothic-Bold.ttf", 110
    out = over(back, blur(mask(text, font, size, 6), 7, 1.5), (40, 220, 255))
    out = over(out, mask(text, font, size, 4), (40, 220, 255))
    return over(out, mask(text, font, size), (235, 252, 255))


def plate(text: str, back: np.ndarray) -> np.ndarray:
    font, size = "NotoSansJP-Bold.otf", 100
    im = Image.fromarray(back.astype(np.uint8)).convert("RGBA")
    band = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(band).rounded_rectangle((90, 40, W - 90, H - 40), radius=24, fill=(20, 32, 70, 230))
    im.alpha_composite(band)
    out = np.asarray(im.convert("RGB"), np.float32)
    out = over(out, mask(text, font, size, 4), (255, 200, 0))
    return over(out, mask(text, font, size), (255, 255, 255))


CASES = (
    dict(name="Gold gradient fill + dark outline + shadow", text="金賞受賞", draw=gold, back=((40, 60, 120), (15, 20, 50))),
    dict(name="Double outline + shadow", text="テロップ解析", draw=double_stroke, back=((70, 130, 200), (30, 40, 90))),
    dict(name="Neon glow", note="The thin cyan outline is read as part of the glow (see Limits)", text="ライブ配信中", draw=neon, back=((20, 24, 40), (50, 40, 70))),
    dict(name="Background plate", text="本日のまとめ", draw=plate, back=((200, 150, 90), (90, 60, 140))),
)


def make_input(n: int, case: dict, work: Path) -> None:
    back = background(*case["back"], seed=n)
    Image.fromarray(np.clip(back, 0, 255).astype(np.uint8)).save(work / f"bg{n}.png")
    Image.fromarray(np.clip(case["draw"](case["text"], back), 0, 255).astype(np.uint8)).save(work / f"in{n}.png")


def analyze(n: int, case: dict, work: Path) -> dict:
    result = telopscope.analyze(work / f"in{n}.png", text=case["text"], font_dirs=[FONTS], font_cache=work / f"fonts{n}.npz")
    result.to_json(work / f"out{n}.json")
    result.to_svg(work / f"out{n}.svg")
    return result.to_dict()


def page_html(n: int, work: Path, shift: tuple[int, int]) -> Path:
    svg = (work / f"out{n}.svg").read_text(encoding="utf-8")
    m = re.search(r'width="([\d.]+)" height="([\d.]+)" viewBox="([-\d.]+) ([-\d.]+)', svg)
    sw, sh, vx, vy = (float(v) for v in m.groups())
    left, top = (vx, vy) if 'text-anchor="middle"' in svg else ((W - sw) / 2 + shift[0], (H - sh) / 2 + shift[1])
    faces = "".join(f'@font-face{{font-family:"{fam}";src:url("{(FONTS / fn).as_uri()}");font-weight:{wt};}}' for fam, fn, wt in FACES)
    html = work / f"page{n}.html"
    html.write_text(f'<!doctype html><meta charset="utf-8"><style>{faces}html,body{{margin:0;width:{W}px;height:{H}px;overflow:hidden}}'
                    f'*{{-webkit-font-smoothing:antialiased}}body{{background:url("{(work / f"bg{n}.png").as_uri()}")}}svg{{position:absolute;left:{left}px;top:{top}px}}</style>{svg}',
                    encoding="utf-8")
    return html


def text_box(path: Path, n: int, work: Path) -> np.ndarray:
    diff = np.abs(np.asarray(Image.open(path).convert("RGB"), np.float32) - np.asarray(Image.open(work / f"bg{n}.png").convert("RGB"), np.float32))
    ys, xs = np.nonzero(diff.sum(axis=2) > 60)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)


def shoot(browser, n: int, work: Path, shift: tuple[int, int] = (0, 0)) -> Path:
    page = browser.new_page(viewport={"width": W, "height": H})
    page.goto(page_html(n, work, shift).as_uri())
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(500)
    path = work / f"out{n}.png"
    page.screenshot(path=str(path))
    page.close()
    return path


def centre(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def render_outputs(work: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        for n in range(len(CASES)):
            first = shoot(browser, n, work)
            shift = tuple(int(round(v)) for v in centre(text_box(work / f"in{n}.png", n, work)) - centre(text_box(first, n, work)))
            shoot(browser, n, work, shift)
        browser.close()


def label(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / "NotoSansJP-Bold.otf"), size)


def paint_text(paint) -> str:
    gradient = paint.get("gradient") if isinstance(paint, dict) else None
    if not gradient:
        return str(paint)
    colors = gradient["colors"]
    return f"gradient {len(colors)} stops {colors[0]}→{colors[-1]}"


def values_line(style: dict) -> str:
    parts = [f"fill {paint_text(style['fill'])}"]
    if style.get("borders"):
        parts.append("stroke " + " + ".join(f"{b['width']:g}px {paint_text(b['color'])}" for b in style["borders"]))
    if style.get("shadow"):
        sh = style["shadow"]
        parts.append(f"shadow {math.hypot(sh['dx'], sh['dy']):.1f}px blur {sh['blur']:.1f}")
    if style.get("glow"):
        parts.append(f"glow {style['glow']['spread']:.1f}px blur {style['glow']['blur']:.1f} {style['glow']['color']}")
    if style.get("plate"):
        parts.append(f"plate {style['plate']['color']} radius {style['plate']['radius']:g}")
    return " / ".join(parts)


def wrapped(text: str, width: int, font: ImageFont.FreeTypeFont) -> list[str]:
    lines = [""]
    for part in text.split(" / "):
        joined = f"{lines[-1]} / {part}" if lines[-1] else part
        if lines[-1] and font.getlength(joined) > width:
            lines.append(part)
        else:
            lines[-1] = joined
    return lines


def compose(styles: list[dict], work: Path) -> Image.Image:
    row = H + ROW_FOOT
    sheet = Image.new("RGB", (2 * W + 3 * PAD, HEAD + len(CASES) * row + 92), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((PAD, 14), "Input", font=label(42), fill=INK)
    draw.text((PAD, 74), "A synthetic caption drawn with an OFL font", font=label(28), fill=SUB)
    draw.text((2 * PAD + W, 14), "Output: redrawn from the values", font=label(42), fill=INK)
    draw.text((2 * PAD + W, 74), "analyze() → to_svg(), rendered in a browser", font=label(28), fill=SUB)
    draw.text((2 * PAD + W, 112), "over the input's background (the SVG has none)", font=label(28), fill=SUB)
    for n, (case, style) in enumerate(zip(CASES, styles)):
        y = HEAD + n * row
        sheet.paste(Image.open(work / f"in{n}.png").convert("RGB"), (PAD, y))
        sheet.paste(Image.open(work / f"out{n}.png").convert("RGB"), (2 * PAD + W, y))
        draw.text((PAD, y + H + 10), case["name"], font=label(30), fill=INK)
        if case.get("note"):
            draw.text((PAD, y + H + 50), case["note"], font=label(28), fill=SUB)
        draw.text((2 * PAD + W, y + H + 10), f"rmse {style['rmse']:.1f}", font=label(30), fill=SUB)
        for k, line in enumerate(wrapped(values_line(style), W, label(28))):
            draw.text((2 * PAD + W, y + H + 50 + 34 * k), line, font=label(28), fill=SUB)
    foot = HEAD + len(CASES) * row + 4
    draw.text((PAD, foot), "rmse is telopscope's own fit error (0–255; above ~21 is unreliable). The grey text under each output is the analyze() result.",
              font=label(28), fill=SUB)
    draw.text((PAD, foot + 42), "Rows without a plate have no position in the SVG, so they are centred on the input caption.", font=label(28), fill=SUB)
    return sheet


def main() -> None:
    work = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    styles = []
    for n, case in enumerate(CASES):
        make_input(n, case, work)
        styles.append(analyze(n, case, work))
        print(n, case["name"], "rmse", styles[-1]["rmse"], flush=True)
    render_outputs(work)
    compose(styles, work).save(ROOT / "docs" / "hero.png")


if __name__ == "__main__":
    main()
