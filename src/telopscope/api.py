# SPDX-License-Identifier: MIT
"""公開の入口: 画像（パス・PIL の画像・RGB の配列）と範囲から解析し、JSON / CSS / SVG に書き出せる結果を返す。"""
from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Callable, Union

import numpy as np
from PIL import Image

from . import export
from .fontnames import with_names
from .messages import text as msg
from .pipeline import analyze as _analyze

ImageLike = Union[str, PathLike, Image.Image, np.ndarray]
Region = tuple[int, int, int, int]


def load_rgb(image: ImageLike) -> np.ndarray:
    if isinstance(image, np.ndarray):
        array = image
    else:
        picture = image if isinstance(image, Image.Image) else Image.open(image)
        array = np.asarray(picture.convert("RGB"))
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(msg("need_rgb"))
    return np.ascontiguousarray(array[..., :3], np.uint8)


def crop(array: np.ndarray, region: Region | None) -> np.ndarray:
    if region is None:
        return array
    x0, y0, x1, y1 = (int(v) for v in region)
    h, w = array.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError(msg("bad_region", region=region))
    return np.ascontiguousarray(array[y0:y1, x0:x1])


@dataclass
class Result:
    style: dict
    region: Region | None = None
    masks: dict = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return export.public_style(self.style)

    def to_json(self, path: str | PathLike | None = None) -> str:
        return _written(export.to_json(self.style), path)

    def to_css(self, path: str | PathLike | None = None, selector: str = ".telop") -> str:
        return _written(export.to_css(self.style, selector), path)

    def to_svg(self, path: str | PathLike | None = None, text: str | None = None) -> str:
        return _written(export.to_svg(self.style, text), path)


def _written(content: str, path: str | PathLike | None) -> str:
    if path is not None:
        Path(path).write_text(content, encoding="utf-8")
    return content


def analyze(image: ImageLike, region: Region | None = None, text: str | None = None,
            font_dirs: list[str | PathLike] | None = None, font_cache: str | PathLike | None = None,
            font_top: int = 10, candidates: int = 1, plate_search: bool = True,
            progress: Callable[[int, str], None] | None = None) -> Result:
    """region (x0, y0, x1, y1) はテロップを少し余白を付けて囲む範囲。省くと画像全体。

    text を渡すと、font_dirs（省くと OS のフォントと TELOPSCOPE_FONT_DIRS）のフォントで同じ文字列を描いて近い書体を探す。
    font_cache（.npz）を渡すと、フォントの一覧をそこに保存して次から読む。
    """
    array = crop(load_rgb(image), region)
    dirs = [Path(d) for d in font_dirs] if font_dirs is not None else None
    cache = Path(font_cache) if font_cache is not None else None
    out = _analyze(array, text=text, top=candidates, font_dirs=dirs, font_cache=cache, font_top=font_top,
                   progress=progress, plate_search=plate_search)
    if out.get("fonts"):
        out["fonts"] = with_names(out["fonts"])
    masks = {k[1:]: out[k] for k in ("_alpha_fill", "_telop_mask") if k in out}
    return Result(style=out, region=tuple(int(v) for v in region) if region else None, masks=masks)
