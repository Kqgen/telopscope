# SPDX-License-Identifier: MIT
"""フォント照合の面積での並べ直し: 重なりの 1 位の墨の面積が元から大きく外れる時だけ、並べ直す幅を広げる。

字に付いた光の筋で重なりが全体に下がると、面積が元の 0.7 倍ほどの別の書体が 1 位になることがある。面積の合う書体が
重なりで 0.03 ほど下だと、通常の幅（0.01）では入れ替わらない。
"""
from __future__ import annotations

from pathlib import Path

from telopscope import fontmatch as fm
from telopscope.render import FontRef

FONTS = Path(__file__).resolve().parent / "fonts"
TEXT = "素人ですので"
THIN = FONTS / "ZenKakuGothicNew-Regular.ttf"
BOLD = FONTS / "NotoSansJP-Bold.otf"  # 面積は TRUE の 0.92 倍（近い）
TRUE = FONTS / "ZenKakuGothicNew-Black.ttf"


def _cand(path: Path, iou: float) -> dict:
    return dict(font=path.name, path=str(path), index=0, variation=None, iou=iou, size=120, tracking=0.0, scale_x=1.0, palt=False)


def _area(path: Path) -> float:
    return float(fm._render_alpha(FontRef(str(path)), TEXT, 120, 0.0).sum())


def test_far_area_of_the_top_widens_the_rerank() -> None:
    area = _area(TRUE)
    assert _area(THIN) / area < fm.AREA_FAR_LOW  # 細い書体の面積は大きく外れる
    got = fm.rerank_by_area([_cand(THIN, 0.73), _cand(TRUE, 0.704)], TEXT, area)
    assert Path(got[0]["path"]).name == TRUE.name


def test_near_area_of_the_top_keeps_the_narrow_rerank() -> None:
    area = _area(TRUE)
    ratio = _area(BOLD) / area
    assert fm.AREA_FAR_LOW <= ratio <= fm.AREA_FAR_HIGH
    got = fm.rerank_by_area([_cand(BOLD, 0.73), _cand(TRUE, 0.704)], TEXT, area)
    assert Path(got[0]["path"]).name == BOLD.name  # 1 位の面積が近ければ、今までどおり 0.01 の幅でしか入れ替えない


def test_wide_rerank_does_not_reach_far_below_the_top() -> None:
    area = _area(TRUE)
    got = fm.rerank_by_area([_cand(THIN, 0.73), _cand(TRUE, 0.69)], TEXT, area)
    assert Path(got[0]["path"]).name == THIN.name  # 重なりが 0.04 下の候補までは上げない
