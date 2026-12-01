# SPDX-License-Identifier: MIT
"""テロップ（字幕・キャプション）画像から、塗り・縁取りの層・光彩・影・背景プレートと近い書体を推定し、JSON / CSS / SVG に書き出す。"""
from .api import Result, analyze

__all__ = ["Result", "analyze"]
__version__ = "0.1.0"
