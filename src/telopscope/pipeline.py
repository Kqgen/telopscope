# SPDX-License-Identifier: MIT
"""解析の入口: 層分解の候補を複数作り、描き直しの誤差が最小のものを採る。

背景プレートは色の面から探す（plate.py）。文字列の読み取り（OCR）はしないので、フォント照合には呼び出し側が渡した文字列を使う。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy import ndimage as ndi

from .fit import _de, fill_alpha, fit
from .layers import decompose_candidates, to_lab
from .messages import text as msg

LAYER_PENALTY = 0.3  # 層を1つ増やすのに必要な誤差の改善(0..255 の RMSE)。余計な層を作らないため
# ぼけがこれ以下で濃さがこれ以上の光彩は、縁と同じ形(塗りから距離 D 以内を 1 色で塗る)なので縁として返す。
# 実際の画像の黒縁(縮小・圧縮で外周が 1px ほどにじむ)が、層分解で拾えずに光彩として当たることがある
SHARP_GLOW_BLUR = 1.5
SHARP_GLOW_OPACITY = 0.85
SHARP_GLOW_MIN_SPREAD = 0.6
SAME_COLOR_DE = 10.0  # 縁にした光彩と、すぐ内側の縁の色差がこれ未満なら 1 つの縁にまとめる(fit.merge_same_color と同じ)
# fit.try_extrude_glow が光彩を探す範囲の上端(広がり 15px・ぼけ 12px)。どちらかが端に張り付いた光彩は、実写の背景＋JPEG で
# 背景の推定の誤差を吸った物(色は周りの背景に近い灰色・半透明)で、光彩の無い正解でも出る
GLOW_SPREAD_LIMIT = 15.0
GLOW_BLUR_LIMIT = 12.0
CUT_BAND = 2
CUT_SHARE = 0.05
REACH_GRAD = 3.0
REACH_DE = 30.0


def analyze(img: np.ndarray, text: str | None = None, top: int = 1,
            font_dirs: list[Path] | None = None, font_cache: Path | None = None, font_top: int = 10,
            progress: Callable[[int, str], None] | None = None, plate_search: bool = True,
            on_plate: bool = False) -> dict:
    """テロップの周りを余白付きで切り抜いた RGB 画像から、塗り・縁の層・影と（text があれば）フォントの候補を返す。

    戻り値の _alpha_fill（塗りの形 0..1）と _telop_mask（テロップの範囲）は JSON にしない作業用の配列。
    progress を渡すと (0〜100, 今していること) で段ごとに知らせる。いちばん長いのは縁・影・光彩の当てはめ。
    """
    report = progress or (lambda percent, detail: None)
    report(3, msg("plate"))
    from .plate import find_plate

    plate = find_plate(img) if plate_search else None
    if plate is not None:
        # 板があると層分解は板そのものを塗りと取るので、板の中（角丸を外した所）だけで字を測り、形は元の切り抜きの位置へ戻す
        x0, y0, x1, y1 = plate.pop("inner")
        out = analyze(np.ascontiguousarray(img[y0:y1, x0:x1]), text, top, font_dirs, font_cache, font_top, progress,
                      plate_search=False, on_plate=True)
        for key in ("_alpha_fill", "_telop_mask"):
            whole = np.zeros(img.shape[:2], out[key].dtype)
            whole[y0:y1, x0:x1] = out[key]
            out[key] = whole
        for word in out.get("words") or []:
            word["box"] = [word["box"][0] + x0, word["box"][1] + y0, word["box"][2], word["box"][3]]
        out["plate"] = _plate_pads(plate, out)
        out["cut"] = _cut_edges(out["_telop_mask"])
        return out
    report(5, msg("layers"))
    ground = _plate_ground(img) if on_plate else None
    cands = decompose_candidates(img, top=top, ground=ground)
    # 全候補のテロップ範囲を合わせた共通領域で比べる。片方しか説明していない部分は誤差になる
    region = np.zeros(img.shape[:2], bool)
    for d in cands:
        region |= ndi.binary_dilation(d.labels >= 0, iterations=4)
    trials = []
    report(10, msg("fit"))
    for index, d in enumerate(cands):
        # 当てはめの中の段と回数で 10〜85% を進める（候補が複数なら候補ごとに区切る）
        def inner(fraction: float, detail: str, index: int = index) -> None:
            label = msg("candidate", index=index + 1, total=len(cands), detail=detail) if len(cands) > 1 else detail
            report(int(10 + 75 * (index + fraction) / len(cands)), label)

        tint = None if ground is None else _sandwiched_ink(img, d, ground)
        r = fit(img, d, region=region if len(cands) > 1 else None, progress=inner, tint=tint)
        score = r.rmse + LAYER_PENALTY * _layer_count(r.borders)
        trials.append((score, r, d))
    trials.sort(key=lambda t: t[0])
    _, best, dec = trials[0]
    out = _drop_glow_at_limit(_sharp_glow_to_border(best.to_dict()))
    out["alternatives"] = [dict(score=round(s, 2), fill=r.fill, borders=_layer_count(r.borders)) for s, r, _ in trials]
    alpha = fill_alpha(img, dec)
    if text:
        from .fontmatch import match_fonts, rerank_by_area
        report(85, msg("fonts"))
        out["text"] = text
        shape = alpha
        fonts = match_fonts(shape, text, top=font_top, font_dirs=font_dirs, cache=font_cache)
        taken = dec if ground is None else _take_plate_ink(img, dec, ground)
        if taken is not dec:
            wider = np.maximum(alpha, fill_alpha(img, taken))
            more = match_fonts(wider, text, top=font_top, font_dirs=font_dirs, cache=font_cache)
            if more and (not fonts or more[0]["iou"] > fonts[0]["iou"]):
                shape, fonts = wider, more
        # 墨の面積の一致で、重なりがほぼ同じ候補を並べ直す（Bold と Black などの隣のウェイトの取り違え対策）
        out["fonts"] = rerank_by_area(fonts, text, float(shape.sum()), shape) if fonts else []
    if out.get("words"):
        out["words"] = [dict(word, box=_mask_box(piece)) for word, (_, piece) in zip(out["words"], dec.words)]
    out["_alpha_fill"] = alpha
    out["_telop_mask"] = dec.labels >= 0
    out["cut"] = cut_sides(img, dec.labels)
    return out


PLATE_EDGE_SPREAD = 6.0
PLATE_INK_DE = 25.0


def _plate_ground(img: np.ndarray):
    lab = to_lab(img).reshape(img.shape[0], img.shape[1], 3)
    edge = np.concatenate([lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3), lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)])
    mid = np.median(edge, axis=0)
    return mid if np.percentile(np.linalg.norm(edge - mid, axis=1), 90) < PLATE_EDGE_SPREAD else None


def _sandwiched_ink(img: np.ndarray, dec, ground):
    fill = dec.labels == len(dec.modes) - 1
    lab = to_lab(img).reshape(img.shape[0], img.shape[1], 3)
    ink = (dec.labels == -1) & (np.linalg.norm(lab - ground, axis=2) >= PLATE_INK_DE)
    ink = ndi.binary_opening(ink, iterations=1)
    cc, n = ndi.label(ink)
    if n == 0:
        return None
    near = np.unique(cc[ndi.binary_dilation(fill, iterations=2) & ink])
    keep = np.isin(cc, near[near > 0])
    return keep if keep.any() else None


def _take_plate_ink(img: np.ndarray, dec, ground):
    import dataclasses

    fill_i = len(dec.modes) - 1
    lab = to_lab(img).reshape(img.shape[0], img.shape[1], 3)
    ink = (dec.labels == -1) & (np.linalg.norm(lab - ground, axis=2) >= PLATE_INK_DE)
    ink = ndi.binary_erosion(ndi.binary_opening(ink, iterations=1), iterations=1)
    if not ink.any() or not (dec.labels >= 0).any():
        return dec
    _, (iy, ix) = ndi.distance_transform_edt(dec.labels < 0, return_indices=True)
    take = ink & (dec.labels[iy, ix] == fill_i)
    if not take.any():
        return dec
    labels = dec.labels.copy()
    labels[take] = fill_i
    return dataclasses.replace(dec, labels=labels, outside=dec.outside & ~take)


def _mask_box(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def _layer_count(borders: list[dict]) -> int:
    return sum(1 for b in borders if b["width"] > 0)


def _fill_reach(img: np.ndarray, labels: np.ndarray) -> np.ndarray:
    lab = to_lab(img)
    smooth = cv2.GaussianBlur(lab, (0, 0), 0.7)
    gy, gx = np.gradient(smooth, axis=(0, 1))
    pieces, _ = ndi.label(np.sqrt((gx * gx + gy * gy).sum(axis=2)) < REACH_GRAD)
    fill = labels == labels.max()
    ids = np.unique(pieces[fill & (pieces > 0)])
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros(labels.shape, bool)
    middle = np.stack([ndi.median(lab[..., k], pieces, ids) for k in range(3)], axis=1)
    near = np.linalg.norm(middle - np.median(lab[fill], axis=0), axis=1) < REACH_DE
    return np.isin(pieces, ids[near])


def cut_sides(img: np.ndarray, labels: np.ndarray) -> list[str]:
    return _cut_edges((labels >= 0) | _fill_reach(img, labels))


def _cut_edges(mask: np.ndarray) -> list[str]:
    """字の層が切り抜きの端 CUT_BAND px に、その辺の長さの CUT_SHARE 以上触れている辺（字が切り抜きで切れている印）。"""
    h, w = mask.shape
    bands = (("top", mask[:CUT_BAND].any(axis=0), w), ("bottom", mask[-CUT_BAND:].any(axis=0), w),
             ("left", mask[:, :CUT_BAND].any(axis=1), h), ("right", mask[:, -CUT_BAND:].any(axis=1), h))
    return [name for name, touched, length in bands if touched.sum() >= CUT_SHARE * length]


def probe_cut(img: np.ndarray) -> list[str]:
    from .plate import find_plate

    if find_plate(img) is not None:
        return []
    try:
        return cut_sides(img, decompose_candidates(img, top=1)[0].labels)
    except ValueError:
        return []


def plate_cut_sides(around: np.ndarray, inner: tuple[int, int, int, int]) -> list[str]:
    from .plate import find_plate

    plate = find_plate(around)
    if plate is None:
        return []
    x0, y0, x1, y1 = plate["x"], plate["y"], plate["x"] + plate["w"], plate["y"] + plate["h"]
    reach = ((x0 <= inner[0] + CUT_BAND, "left"), (y0 <= inner[1] + CUT_BAND, "top"),
             (x1 >= inner[2] - CUT_BAND, "right"), (y1 >= inner[3] - CUT_BAND, "bottom"))
    return [name for hit, name in reach if hit]


def _plate_pads(plate: dict, out: dict) -> dict:
    """板の位置を、字の墨（塗りの形）の外接矩形からの余白に読み替えて足す（板を字の周りの余白で表す形）。
    余白は左右・上下の平均から、一番外の縁までの太さを引いた物（余白は縁の外から取る）。"""
    ys, xs = np.nonzero(out["_alpha_fill"] >= 0.5)
    if not len(ys):
        return plate
    outer = sum(float(b["width"]) for b in out.get("borders") or [])
    pad_x = ((xs.min() - plate["x"]) + (plate["x"] + plate["w"] - xs.max() - 1)) / 2 - outer
    pad_y = ((ys.min() - plate["y"]) + (plate["y"] + plate["h"] - ys.max() - 1)) / 2 - outer
    return dict(plate, pad_x=round(max(0.0, float(pad_x)), 1), pad_y=round(max(0.0, float(pad_y)), 1))


def _hex_rgb(color) -> np.ndarray | None:
    if isinstance(color, str) and color.startswith("#") and len(color) == 7:
        return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255.0
    return None


def _sharp_glow_to_border(out: dict) -> dict:
    """ぼけのほぼ無い濃い光彩を、一番外側の縁に直す。

    光彩の描き方は「外側の縁から spread 広げた形をぼかして重ねる」(fit.Model.effect)なので、ぼけが 1px 前後で
    不透明なら、描き直しは「塗りから距離 D 以内を 1 色で塗る」縁の描き方とほぼ同じになる。
    描き直しは変えず返し方だけを変えるので rmse はそのまま。すぐ内側の縁と同じ色なら 1 つにまとめる。
    元の光彩の値は glow_as_border に残す。
    """
    glow = out.get("glow")
    if (not glow or glow["blur"] > SHARP_GLOW_BLUR or glow["opacity"] < SHARP_GLOW_OPACITY
            or glow["spread"] < SHARP_GLOW_MIN_SPREAD):
        return out
    borders = [dict(b) for b in out["borders"]]
    outer = _hex_rgb(borders[0]["color"]) if borders else None
    new = _hex_rgb(glow["color"])
    if outer is not None and new is not None and _de(outer, new) < SAME_COLOR_DE:
        borders[0]["width"] = round(borders[0]["width"] + glow["spread"], 2)
    else:
        borders.insert(0, dict(width=glow["spread"], color=glow["color"]))
    return dict(out, borders=borders, glow=None, glow_as_border=glow)


def _drop_glow_at_limit(out: dict) -> dict:
    """探す範囲の上端に広がりかぼけのどちらかが張り付いた光彩を glow から外し、値は glow_at_limit に残す(rmse はそのまま)。"""
    glow = out.get("glow")
    spread_limit = out.get("glow_spread_limit", GLOW_SPREAD_LIMIT)
    blur_limit = out.get("glow_blur_limit", GLOW_BLUR_LIMIT)
    if not glow or (glow["spread"] < spread_limit - 0.1 and glow["blur"] < blur_limit - 0.1):
        return out
    return dict(out, glow=None, glow_at_limit=glow)
