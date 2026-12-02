# telopscope

Estimate the style of a caption (telop) in an image and export it as JSON, CSS, and SVG.

![telopscope: four synthetic captions (left) and the same captions redrawn from the estimated values with to_svg() in a browser (right)](docs/hero.png)

Left: synthetic captions drawn with OFL fonts. Right: the SVG that telopscope exports from its estimate, rendered in a browser over the same background. The grey text under each output lists the main values from `analyze()`. `rmse` is telopscope's own fit error (0–255).

## Features

Estimates, from a region you specify:

- Fill color and gradient
- Multiple stroke (outline) layers, traced up to `max_dist = 60` px from the fill (`telopscope.layers.decompose_candidates`)
- Glow
- Drop shadow
- Background plate
- The closest typeface among the fonts you provide

Exports to JSON, CSS, and SVG.

The estimate is made by drawing candidate styles and comparing them with the image. `rmse` (0–255) in the result tells how well the estimate explains the image; values above about 21 mean the estimate is not reliable.

## Install

```bash
pip install "telopscope @ git+https://github.com/Kqgen/telopscope"
```

Python 3.10 or later. GPU acceleration (CUDA) is optional:

```bash
pip install "telopscope[gpu] @ git+https://github.com/Kqgen/telopscope"
```

Without `torch`, or with `TELOPSCOPE_GPU=0`, telopscope runs on the CPU.

## Python

```python
from telopscope import analyze

result = analyze(
    "frame.png",
    region=(120, 860, 1800, 1010),  # x0, y0, x1, y1
    text="サンプル",
    font_dirs=["./fonts"],
)

result.to_json("style.json")
result.to_css("style.css")
result.to_svg("style.svg", text="サンプル")
```

`region` is a box around the caption with a small margin. Typeface matching runs only when `text` is given. Without `font_dirs`, the fonts installed in the OS and the folders in `TELOPSCOPE_FONT_DIRS` (separated by `os.pathsep`) are used.

## CLI

```bash
telopscope analyze frame.png --region 120,860,1800,1010 --text サンプル --font-dir ./fonts --out style.json --css style.css --svg style.svg
```

Progress goes to stderr in English (`--quiet` turns it off). Set `TELOPSCOPE_LANG=ja` for Japanese. Output is UTF-8.

## Output

| Format | Contents |
|---|---|
| JSON | `fill`, `borders` (outside to inside, `width` in px and `color`), `shadow`, `glow`, `glow_outer`, `extrude`, `bevel`, `inner_shadow`, `gloss`, `plate`, `fonts` (ranked), `rmse` |
| CSS | One rule: font, fill (`color` or `linear-gradient`), the outermost stroke as `-webkit-text-stroke` with `paint-order`, glow and shadow as `text-shadow`, plate as background. Every stroke layer is also written as `--telopscope-stroke-<n>-width` / `-color` |
| SVG | `<text>` elements stacked from the outermost stroke to the fill, with glow, shadow, and plate. Glyphs are drawn by the font of the program that displays the SVG |

![telopscope: input, layer masks, exported JSON](docs/layers.png)

## Limits

- telopscope does not read the text in the image (no OCR). Pass `text` for typeface matching.
- One caption line per call works best.
- Each call takes from a few seconds to a few minutes on the CPU, depending on the size and the effects.
- A thin solid outline under a strong glow is read as part of the glow, so no outline is returned (the neon row above: the input has a thin cyan outline inside its glow, and the result has none). A glow whose brightest part is saturated also comes out narrower than the input, with a thicker bright core. The glow is modelled as a widened, blurred outline at most fully opaque.
- In CSS, `linear-gradient` covers the element's line box, not the glyphs, so the bright ends of a vertical gradient partly fall outside the letters. The SVG maps the gradient onto the glyphs when the font file named in the result can be read.

## About

telopscope was extracted from Lumivid, a desktop app that learns the editing style of a reference video, reproduces it on your own footage, and lets you fine-tune the result in a panel. https://lumivid.jp

Built by an independent developer.

## License

MIT. The fonts in `tests/fonts/` are used only by the tests, are not included in the package, and are licensed under the SIL Open Font License (see the `*-OFL.txt` files next to them).
