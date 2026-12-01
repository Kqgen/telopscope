# SPDX-License-Identifier: MIT
"""telopscope の精度を、正解の分かっている合成サンプルで確かめる。

合格基準: 縁幅の誤差 ±1px 以内・色差 ΔE<5・層の数が一致・影の有無・手持ちのフォントなら 1 位。
フォントはどの環境でも同じになるよう tests/fonts の OFL フォントだけを使う。

- CASES: 基準を全部満たすべき物。劣化なし 3 件と、その縮小・JPEG の劣化あり 2 件
- HARD: 外れることがある物（細い縁・縁の無い文字）。当たるか、外れたら rmse が RMSE_LOW を超える（信用できない印）
  こと。外れたのに信用できる顔で返すのを赤にする
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from telopscope.pipeline import analyze
from telopscope.fontmatch import default_font_dirs, match_fonts, rerank_by_area

# 1 件に 2〜4 分かかるので、TELOPSCOPE_SLOW_TESTS=1 の時だけ走らせる
slow = pytest.mark.skipif(not os.environ.get("TELOPSCOPE_SLOW_TESTS"),
                          reason="1 件に 2〜4 分かかる。TELOPSCOPE_SLOW_TESTS=1 の時だけ走らせる")
FONTS = Path(__file__).resolve().parent / "fonts"
RMSE_LOW = 21.0  # これを超える rmse は、推定が画像を説明しきれていない印
W, H = 1280, 360
WIDTH_TOL = 1.0
MAX_DE = 5.0

_T01 = dict(text="テロップ解析テスト", font="BIZUDPGothic-Bold.ttf", size=96,
            fill="#FFFFFF", borders=[dict(width=8, color="#000000")], shadow=None)
_T02 = dict(text="ここが重要なのだ！", font="ZenKakuGothicNew-Bold.ttf", size=100,
            fill="#FFE600", borders=[dict(width=18, color="#FFFFFF"), dict(width=8, color="#E0005A")],
            shadow=dict(dx=6, dy=6, blur=4, color="#000000", opacity=0.6))

CASES = [
    dict(_T01, name="t01_single_border"),
    dict(_T02, name="t02_double_border"),
    dict(name="t03_latin", text="BREAKING NEWS", font="ZenKakuGothicNew-Bold.ttf", size=150,
         fill="#FFD400", borders=[dict(width=7, color="#101010")],
         shadow=dict(dx=5, dy=5, blur=3, color="#000000", opacity=0.7)),
    # 劣化あり（縮小のあと JPEG）。縁幅の正解は縮小の倍率をかけた値
    dict(_T01, name="d01_single_border_scaled_jpeg", scale=0.75, jpeg=85),
    dict(_T02, name="d02_double_border_scaled_jpeg", scale=0.75, jpeg=80),
]
HARD = [
    # 1080p の字幕ほどの白文字に 3px の黒縁（塗りを黒と取り違えて縁 0 になりやすい）
    dict(name="h01_thin_border", text="今日の晩ごはんはカレー", font="ZenKakuGothicNew-Bold.ttf", size=56,
         fill="#FFFFFF", borders=[dict(width=3, color="#000000")], shadow=None, jpeg=85),
    # 縁の無い白文字（背景を塗りと取り違えることがある）
    dict(name="h02_no_border", text="縁のない文字", font="BIZUDPGothic-Bold.ttf", size=96,
         fill="#FFFFFF", borders=[], shadow=None, jpeg=90),
]


def _background(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, H)[:, None, None]
    x = np.linspace(0, 1, W)[None, :, None]
    base = 60 + 80 * x * np.array([0.3, 0.9, 0.5]) + 60 * y * np.array([0.8, 0.2, 0.6])
    return np.clip(base + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)


def _glyph_mask(sample: dict, stroke: int) -> Image.Image:
    font = ImageFont.truetype(str(FONTS / sample["font"]), sample["size"])
    mask = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(mask)
    bbox = draw.textbbox((0, 0), sample["text"], font=font)
    pos = ((W - (bbox[2] - bbox[0])) / 2 - bbox[0], (H - (bbox[3] - bbox[1])) / 2 - bbox[1])
    draw.text(pos, sample["text"], font=font, fill=255, stroke_width=stroke, stroke_fill=255)
    return mask


def _degrade(image: np.ndarray, scale: float, jpeg: int | None) -> np.ndarray:
    """劣化: 縮小（INTER_AREA）のあと JPEG。"""
    if scale != 1.0:
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    if jpeg is not None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        assert ok
        image = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image)


def render_truth(sample: dict, seed: int) -> np.ndarray:
    """正解の分かっているテロップ画像。縁は外側の層から、内側の層の太さを含めた累積幅で描く。"""
    image = Image.fromarray(_background(seed)).convert("RGBA")
    cumulative, total = [], 0
    for border in reversed(sample["borders"]):
        total += border["width"]
        cumulative.append((total, border["color"]))
    cumulative.reverse()
    if sample["shadow"]:
        sh = sample["shadow"]
        outer = _glyph_mask(sample, cumulative[0][0] if cumulative else 0)
        alpha = outer.transform(outer.size, Image.AFFINE, (1, 0, -sh["dx"], 0, 1, -sh["dy"]))
        alpha = alpha.filter(ImageFilter.GaussianBlur(sh["blur"])).point(lambda v: int(v * sh["opacity"]))
        layer = Image.new("RGBA", (W, H), sh["color"])
        layer.putalpha(alpha)
        image.alpha_composite(layer)
    for width, color in cumulative:
        layer = Image.new("RGBA", (W, H), color)
        layer.putalpha(_glyph_mask(sample, width))
        image.alpha_composite(layer)
    layer = Image.new("RGBA", (W, H), sample["fill"])
    layer.putalpha(_glyph_mask(sample, 0))
    image.alpha_composite(layer)
    return _degrade(np.asarray(image.convert("RGB")), sample.get("scale", 1.0), sample.get("jpeg"))


def _lab(color: str) -> np.ndarray:
    rgb = np.array([[[int(color[i:i + 2], 16) for i in (1, 3, 5)]]], np.float32) / 255.0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[0, 0]


def delta_e(a: str, b: str) -> float:
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def check(sample: dict, result: dict) -> list[str]:
    """合格基準から外れた所を文で返す（空なら合格）。縁幅の正解は縮小の倍率をかけた値。"""
    problems = []
    scale = sample.get("scale", 1.0)
    borders = result["borders"]
    if len(borders) != len(sample["borders"]):
        problems.append(f"層の数 {len(borders)}（正解 {len(sample['borders'])}）")
    for got, want in zip(borders, sample["borders"]):
        if abs(got["width"] - want["width"] * scale) > WIDTH_TOL:
            problems.append(f"縁幅 {got['width']}（正解 {want['width'] * scale}）")
        if not isinstance(got["color"], str) or delta_e(got["color"], want["color"]) >= MAX_DE:
            problems.append(f"縁の色 {got['color']}（正解 {want['color']}）")
    if not isinstance(result["fill"], str) or delta_e(result["fill"], sample["fill"]) >= MAX_DE:
        problems.append(f"塗りの色 {result['fill']}（正解 {sample['fill']}）")
    if (result["shadow"] is None) != (sample["shadow"] is None):
        problems.append(f"影 {result['shadow']}（正解 {sample['shadow']}）")
    if result.get("glow") and not sample.get("glow"):
        problems.append(f"光彩 {result['glow']}（正解 なし）")
    if sample.get("font"):
        fonts = result.get("fonts") or []
        if not fonts or Path(fonts[0]["path"]).name != sample["font"]:
            problems.append(f"フォント 1 位 {fonts[0]['font'] if fonts else None}（正解 {sample['font']}）")
    return problems


def confidently_wrong(sample: dict, result: dict) -> list[str]:
    """基準から外れたのに rmse が目安以下（confidence が low にならない）なら、その外れ方を返す。"""
    return check(sample, result) if result["rmse"] <= RMSE_LOW else []


@pytest.fixture(scope="module")
def font_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("telopscope") / "fonts.npz"


_RESULTS: dict[str, dict] = {}


def _record(name: str, sample: dict, result: dict, seconds: float) -> None:
    """件ごとの値と rmse を 1 行で出す（pytest -s で記録に残す。confidence の境目を決める材料）。"""
    fonts = result.get("fonts") or []
    top = f"{fonts[0]['font']} {fonts[0]['iou']}" if fonts else None
    print()
    print(f"[telopscope] {name} rmse={result['rmse']} fill={result['fill']} "
          f"borders={[(b['width'], b['color']) for b in result['borders']]} shadow={result['shadow']} glow={result.get('glow')} "
          f"font1={top} problems={check(sample, result)} seconds={seconds:.0f}")


def _result(sample: dict, seed: int, font_cache: Path) -> dict:
    """1 件の解析は重いので、同じ回の試験の中では 1 回だけ流して使い回す（欠陥を入れる試験も同じ結果から作る）。"""
    if sample["name"] not in _RESULTS:
        began = time.monotonic()
        _RESULTS[sample["name"]] = analyze(render_truth(sample, seed), sample["text"], font_dirs=[FONTS], font_cache=font_cache)
        _record(sample["name"], sample, _RESULTS[sample["name"]], time.monotonic() - began)
    return _RESULTS[sample["name"]]


@slow
@pytest.mark.parametrize("index", range(len(CASES)), ids=[s["name"] for s in CASES])
def test_truth_sample_meets_readme_criteria(index: int, font_cache: Path) -> None:
    sample = CASES[index]
    result = _result(sample, index, font_cache)
    assert check(sample, result) == [], f"rmse {result['rmse']}"


@slow
@pytest.mark.parametrize("index", range(len(HARD)), ids=[s["name"] for s in HARD])
def test_hard_sample_is_right_or_marked_low_confidence(index: int, font_cache: Path) -> None:
    sample = HARD[index]
    result = _result(sample, 100 + index, font_cache)
    assert confidently_wrong(sample, result) == [], f"rmse {result['rmse']}"


@slow
@pytest.mark.parametrize("index", [1, 2], ids=["t02_zen_kaku_gothic", "t03_latin"])
def test_bundled_font_is_first_among_all_installed_fonts(index: int, font_cache: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """OS のフォント・利用者が入れたフォントに tests/fonts を足して全部候補にしても、tests/fonts の正解のフォントが 1 位になる。"""
    sample = CASES[index]
    alpha = _result(sample, index, font_cache)["_alpha_fill"]
    cache = tmp_path_factory.getbasetemp() / "all_fonts.npz"
    dirs = default_font_dirs() + [FONTS]
    fonts = rerank_by_area(match_fonts(alpha, sample["text"], top=10, font_dirs=dirs, cache=cache), sample["text"], float(alpha.sum()))
    print()
    print(f"[telopscope] {sample['name']} all-fonts top3={[(f['font'], f['iou']) for f in fonts[:3]]}")
    assert Path(fonts[0]["path"]).name == sample["font"]


_DEFECTS = {
    "縁幅": lambda r: dict(r, borders=[dict(b, width=b["width"] - 2) for b in r["borders"]]),
    "層の数": lambda r: dict(r, borders=r["borders"][1:]),
    "縁の色": lambda r: dict(r, borders=[dict(b, color="#FF0000") for b in r["borders"]]),
    "塗りの色": lambda r: dict(r, fill="#000000"),
    "影": lambda r: dict(r, shadow=dict(dx=4, dy=4, blur=2, opacity=0.6, color="#000000")),
    "光彩": lambda r: dict(r, glow=dict(color="#000000", spread=6, blur=4, opacity=0.6)),
    "フォント 1 位": lambda r: dict(r, fonts=list(reversed(r["fonts"]))),
}


@slow
@pytest.mark.parametrize("kind", list(_DEFECTS))
def test_check_catches_known_defects(kind: str, font_cache: Path) -> None:
    """既知の欠陥（縁を 2px 細く・層を 1 つ落とす・色を変える・影や光彩を足す・フォントの順を逆にする）を入れると赤になる。"""
    sample = CASES[0]
    result = _result(sample, 0, font_cache)
    assert check(sample, result) == []
    assert any(p.startswith(kind) for p in check(sample, _DEFECTS[kind](result)))


@slow
def test_confidently_wrong_catches_a_wrong_result_with_a_small_rmse(font_cache: Path) -> None:
    """塗りを取り違えたのに rmse が小さい結果は、HARD の判定で赤になる（rmse が大きければ low の印があるので通す）。"""
    sample = HARD[0]
    result = _result(sample, 100, font_cache)
    wrong = dict(result, fill="#000000", borders=[], rmse=RMSE_LOW - 5)
    assert confidently_wrong(sample, wrong)
    assert confidently_wrong(sample, dict(wrong, rmse=RMSE_LOW + 5)) == []
