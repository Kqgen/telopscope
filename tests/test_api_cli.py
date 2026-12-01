# SPDX-License-Identifier: MIT
"""公開の入口と CLI: 合成の画から、範囲の切り出し・書体の照合・JSON / CSS / SVG の書き出しまで通す。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import telopscope
from telopscope import api, cli, fit_gpu

FONTS = Path(__file__).resolve().parent / "fonts"
TEXT = "サンプル"
REGION = (90, 80, 500, 210)


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> Path:
    font = ImageFont.truetype(str(FONTS / "BIZUDPGothic-Bold.ttf"), 64)
    image = Image.new("RGB", (800, 300), (40, 90, 160))
    ImageDraw.Draw(image).text((120, 110), TEXT, font=font, fill=(255, 230, 0), stroke_width=6, stroke_fill=(20, 20, 20))
    path = tmp_path_factory.mktemp("frame") / "frame.png"
    image.save(path)
    return path


def test_crop_clamps_to_the_image_and_rejects_tiny_regions() -> None:
    array = np.zeros((50, 60, 3), np.uint8)
    assert api.crop(array, (-5, -5, 100, 100)).shape == (50, 60, 3)
    with pytest.raises(ValueError):
        api.crop(array, (10, 10, 12, 12))


def test_analyze_finds_fill_border_and_font(frame: Path, tmp_path: Path) -> None:
    result = telopscope.analyze(frame, region=REGION, text=TEXT, font_dirs=[FONTS], font_cache=tmp_path / "fonts.npz")
    style = result.to_dict()
    assert style["fill"] == "#FFE600"
    assert len(style["borders"]) == 1 and abs(style["borders"][0]["width"] - 6) <= 1
    top = style["fonts"][0]
    assert top["family"] == "BIZ UDPGothic" and top["weight"] == 700 and abs(top["size"] - 64) <= 2
    assert result.masks["alpha_fill"].shape == (REGION[3] - REGION[1], REGION[2] - REGION[0])
    assert (tmp_path / "fonts.npz").is_file()


def test_cli_writes_json_css_and_svg(frame: Path, tmp_path: Path) -> None:
    out, css, svg = tmp_path / "style.json", tmp_path / "style.css", tmp_path / "style.svg"
    code = cli.main(["analyze", str(frame), "--region", ",".join(map(str, REGION)), "--text", TEXT,
                     "--font-dir", str(FONTS), "--out", str(out), "--css", str(css), "--svg", str(svg), "--quiet"])
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["fill"] == "#FFE600"
    assert "-webkit-text-stroke" in css.read_text(encoding="utf-8")
    assert TEXT in svg.read_text(encoding="utf-8")


def test_pick_device_uses_cuda_only() -> None:
    class Cuda:
        def __init__(self, ok: bool) -> None:
            self.ok = ok

        def is_available(self) -> bool:
            return self.ok

    class Torch:
        def __init__(self, ok: bool) -> None:
            self.cuda = Cuda(ok)

    assert fit_gpu.pick_device(Torch(True)) == "cuda"
    assert fit_gpu.pick_device(Torch(False)) == "cpu"
