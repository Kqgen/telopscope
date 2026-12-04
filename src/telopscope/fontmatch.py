# SPDX-License-Identifier: MIT
"""フォント照合: 取り出した塗りの形と、手持ちの全フォントで描いた同じ文字列の形を重ねて比べる。

大きさは墨の高さ、字間は墨の幅から決め、墨の左上を合わせて柔らかい IoU で採点する。
上位候補だけ大きさ・字間・位置を細かく振って詰める。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import unicodedata
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import ImageFont

from ._palt import palt_layout
from .render import FontRef, TelopStyle, text_extent, text_mask

_FONT_SUFFIXES = (".ttf", ".otf", ".ttc")
# 読み込んだフォントの一覧（フォントの置き場と中身の印ごと）。同じ処理の中で何度も作り直さない
_INDEX_MEMO: dict[str, list] = {}


# 足しのフォントの置き場（os.pathsep 区切り）。OS に入れていない手持ちのフォント集を照合の候補に足す
EXTRA_FONT_DIRS_ENV = "TELOPSCOPE_FONT_DIRS"


def extra_font_dirs() -> list[Path]:
    """環境変数 TELOPSCOPE_FONT_DIRS の置き場。空の項目は飛ばす。無い置き場は _font_files が飛ばす。"""
    raw = os.environ.get(EXTRA_FONT_DIRS_ENV, "")
    dirs = []
    for item in raw.split(os.pathsep):
        item = item.strip().strip('"')
        if item:
            dirs.append(Path(os.path.expandvars(os.path.expanduser(item))))
    return dirs


def _win_font_dirs() -> list[Path]:
    dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    return dirs


def _mac_font_dirs() -> list[Path]:
    system = [Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts")]
    return system + [Path.home() / "Library" / "Fonts"]


_PLATFORM_FONT_DIRS = {"darwin": _mac_font_dirs}


def default_font_dirs() -> list[Path]:
    """照合に使うフォントの置き場: OS のフォント・利用者が入れたフォントと、TELOPSCOPE_FONT_DIRS の足しの置き場。"""
    return _PLATFORM_FONT_DIRS.get(sys.platform, _win_font_dirs)() + extra_font_dirs()


def _font_files(dirs: list[Path]) -> list[Path]:
    files = []
    for d in dirs:
        if d.is_dir():
            files += [p for p in sorted(d.rglob("*")) if p.suffix.lower() in _FONT_SUFFIXES]
    return files


def _signature(files: list[Path]) -> str:
    """フォントを足す・消す・入れ替えると変わる印（場所・大きさ・更新時刻）。変われば一覧を作り直す。"""
    h = hashlib.sha256()
    for p in files:
        try:
            st = p.stat()
        except OSError:
            continue
        h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def _faces(path: Path):
    if path.suffix.lower() == ".ttc":
        try:
            return list(enumerate(TTCollection(str(path), lazy=True).fonts))
        except Exception:
            return []
    try:
        return [(0, TTFont(str(path), lazy=True))]
    except Exception:
        return []


def build_index(files: list[Path]):
    """全フォントの面ごとに、BMP の収録文字をビット列で持つ。可変フォントは名前付きインスタンスごとに展開。"""
    entries = []
    for p in files:
        for idx, tt in _faces(p):
            try:
                cmap = tt.getBestCmap() or {}
            except Exception:
                continue
            bits = np.zeros(65536, bool)
            bits[[c for c in cmap if c < 65536]] = True
            if not (bits[0x3042] or all(bits[c] for c in range(0x41, 0x5B))):
                continue  # かなも英大文字も揃っていないフォント(記号・外国語専用)は除く
            packed = np.packbits(bits)
            variations = [None]
            try:
                names = ImageFont.truetype(str(p), 20, index=idx).get_variation_names()
                variations = [n.decode() if isinstance(n, bytes) else n for n in names] or [None]
            except Exception:
                pass
            for v in variations:
                entries.append((FontRef(str(p), idx, v), packed))
    return entries


def _read_cache(cache: Path, signature: str):
    try:
        with np.load(cache, allow_pickle=False) as data:
            if str(data["signature"]) != signature:
                return None
            refs = json.loads(str(data["refs"]))
            packed = data["packed"]
    except (OSError, KeyError, ValueError):
        return None
    if len(refs) != len(packed):
        return None
    return [(FontRef(path, index, variation), row) for (path, index, variation), row in zip(refs, packed)]


def _write_cache(cache: Path, signature: str, entries) -> None:
    refs = [[ref.path, ref.index, ref.variation] for ref, _ in entries]
    packed = np.stack([row for _, row in entries]) if entries else np.zeros((0, 8192), np.uint8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp.npz")
    np.savez(tmp, signature=np.array(signature), refs=np.array(json.dumps(refs, ensure_ascii=False)), packed=packed)
    os.replace(tmp, cache)


def load_index(font_dirs: list[Path] | None = None, cache: Path | None = None):
    """フォントの一覧。cache（.npz）を渡すと、フォントが変わっていない間はそこから読む。"""
    files = _font_files(list(font_dirs) if font_dirs is not None else default_font_dirs())
    signature = _signature(files)
    if signature in _INDEX_MEMO:
        return _INDEX_MEMO[signature]
    entries = _read_cache(cache, signature) if cache is not None and cache.is_file() else None
    if entries is None:
        entries = build_index(files)
        if cache is not None:
            _write_cache(cache, signature, entries)
    _INDEX_MEMO[signature] = entries
    return entries


def candidates(text: str, font_dirs: list[Path] | None = None, cache: Path | None = None):
    cps = [ord(c) for c in set(text) if not c.isspace() and ord(c) < 65536]
    out = []
    for ref, packed in load_index(font_dirs, cache):
        bits = np.unpackbits(packed)
        if all(bits[c] for c in cps):
            out.append(ref)
    return out


def _row_run(rows, share):
    """行ごとの量が最大の share 以上の行の、最も長い連続 (y0, y1)。"""
    on = rows >= max(1, share * rows.max())
    best, cur, start = (0, 0, 0), 0, 0
    for i, v in enumerate(on):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[0]:
                best = (cur, start, i + 1)
        else:
            cur = 0
    return best[1], best[2]


def _ink_box(a, thr=0.5, share=0.05, reach=None):
    """墨の外接矩形 (y0, y1, x0, x1)。縦は、行ごとの量が最大の share(5%) 以上の行の最も長い連続(離れた所の小さな誤検出、
    例えば背景の文字を拾った数画素に引きずられて文字を大きく見積もらないように)。横はその行の範囲の中で取る。
    reach を渡すと、連続の外へ伸ばすのをその行数までにする。"""
    m = a >= thr
    rows = m.sum(axis=1)
    y0, y1 = _row_run(rows, share)
    c0, c1 = y0, y1
    limit = len(rows) if reach is None else reach
    # 連続の端の外にも、量の少ない行(字の端のはらいなど)が隣接していれば含める
    while y0 > 0 and c0 - y0 < limit and rows[y0 - 1] > 0:
        y0 -= 1
    while y1 < len(rows) and y1 - c1 < limit and rows[y1] > 0:
        y1 += 1
    xs = np.nonzero(m[y0:y1].any(axis=0))[0]
    return y0, y1, xs.min(), xs.max() + 1


TALL_BOX = 1.5      # 墨の範囲の高さが、幅と文字列から見込む高さのこの倍を超えたら、字でない物が縦に付いている
TALL_SHARE = 0.15   # その時の連続の行の量の線(最大の 15%)
TALL_REACH = 0.1    # その時に連続の外へ伸ばす行数(連続の高さの 10%)
ASPECT_FONT_HINT = "BIZUDPGothic"  # 高さの見込みに使うフォント(候補にあればこれ、無ければ候補の先頭)
_ASPECT_MEMO: dict[tuple[str, str], float | None] = {}


def _aspect_font(refs: list) -> str | None:
    for ref in refs:
        if ASPECT_FONT_HINT.lower() in Path(ref.path).name.lower():
            return ref.path
    return refs[0].path if refs else None


def _aspect(text: str) -> float | None:
    """文字列を見込みのフォントで描いた時の 高さ/幅。見込みのフォントが決まっていない時は None。"""
    font = _STATE.aspect_font
    if font is None:
        return None
    key = (font, text)
    if key not in _ASPECT_MEMO:
        try:
            x0, y0, x1, y1 = ImageFont.truetype(font, 100).getbbox(text)
            _ASPECT_MEMO[key] = (y1 - y0) / max(1, x1 - x0)
        except OSError:
            _ASPECT_MEMO[key] = None
    return _ASPECT_MEMO[key]


EDGE_GAP = 0.4    # 端のまとまりが、ほかの墨から字の高さのこの倍より離れていたら別の物
EDGE_AREA = 0.03  # そのまとまりの墨が全体のこの割合より少なければ、字ではなく背景を拾ったかけら


def _drop_edge_fragments(a: np.ndarray, text: str, thr=0.5) -> np.ndarray:
    """塗りの左右の端にある、字から離れた小さなかけら(背景の板・光の粒を塗りとして拾った物)を消す。
    文の端の字が記号(！・。など、離れて小さく置かれる字)の側は消さない。間のまとまり(語の間の空き)も消さない。"""
    m = (a >= thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2 or not text:
        return a
    y0, y1 = _row_run(m.sum(axis=1), 0.05)
    gap = EDGE_GAP * max(1, y1 - y0)
    groups, right = [], None
    for i in sorted(range(1, n), key=lambda i: st[i, cv2.CC_STAT_LEFT]):
        left, width = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_WIDTH])
        if groups and left - right <= gap:
            groups[-1].append(i)
            right = max(right, left + width)
        else:
            groups.append([i])
            right = left + width
    if len(groups) < 2:
        return a
    total = float(m.sum())
    drop = []
    for group, ch in ((groups[0], text[0]), (groups[-1], text[-1])):
        if unicodedata.category(ch)[0] in "PS":
            continue
        if sum(int(st[i, cv2.CC_STAT_AREA]) for i in group) < EDGE_AREA * total:
            drop += group
    if not drop:
        return a
    gone = cv2.dilate(np.isin(lab, drop).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(gone, 0, a).astype(a.dtype)


def _observed_box(a: np.ndarray, text: str):
    """取り出した塗りの墨の範囲。高さが、幅と文字列から見込む高さの TALL_BOX 倍を超える時(光の筋などが字に付いて
    縦に伸びた時)は、連続の行の量の線を上げ、連続の外へ伸ばす行数を限って取り直す。"""
    y0, y1, x0, x1 = _ink_box(a)
    aspect = _aspect(text) if text else None
    if aspect and (y1 - y0) > TALL_BOX * aspect * (x1 - x0):
        c0, c1 = _row_run((a >= 0.5).sum(axis=1), TALL_SHARE)
        y0, y1, x0, x1 = _ink_box(a, share=TALL_SHARE, reach=max(1, int(round(TALL_REACH * (c1 - c0)))))
    return y0, y1, x0, x1


LINE_SHARE = 0.05
LINE_PIECE = 0.25
LINE_CUT_WINDOW = 0.35
LINE_CUT_DEPTH = 0.35
LINE_MIN_INK = 0.3
LINE_HOLE = 1.0
LINE_TALL_SHARE = 0.7
LINE_CROSS_SHARE = 0.2
HALF_WIDTH = {"N", "Na", "H"}


def text_lines(text: str) -> list[str]:
    return [line.strip() for line in text.split("\n") if line.strip()]


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _text_width(text: str) -> float:
    return sum(0.5 if unicodedata.east_asian_width(ch) in HALF_WIDTH else 1.0 for ch in text)


def line_bands(a: np.ndarray, k: int, thr=0.5, widths: list[float] | None = None, min_ink=LINE_MIN_INK) -> list[tuple[int, int]] | None:
    rows = (a >= thr).sum(axis=1).astype(np.float32)
    if k < 2 or rows.max() <= 0:
        return None
    on = rows >= max(1.0, LINE_SHARE * rows.max())
    runs = _runs(on)
    tall = max(y1 - y0 for y0, y1 in runs)
    pieces = [r for r in runs if r[1] - r[0] >= LINE_PIECE * tall / k]
    top, bottom = pieces[0][0], pieces[-1][1]
    smooth = np.convolve(rows, np.ones(3, np.float32) / 3, mode="same")
    pitch = (bottom - top) / k
    cuts = [top]
    for i in range(1, k):
        c = top + i * pitch
        lo = max(cuts[-1] + 1, int(c - LINE_CUT_WINDOW * pitch))
        hi = min(bottom - 1, int(c + LINE_CUT_WINDOW * pitch) + 1)
        if hi <= lo:
            return None
        cuts.append(int(min(range(lo, hi), key=lambda y: (smooth[y], abs(y - c)))))
    cuts.append(bottom)
    bands = list(zip(cuts[:-1], cuts[1:]))
    ink = [float(rows[y0:y1].sum()) / (widths[i] if widths else 1.0) for i, (y0, y1) in enumerate(bands)]
    if min(ink) < min_ink * max(ink):
        return None
    body = float(np.median(rows[top:bottom][on[top:bottom]]))
    if any(smooth[c] > LINE_CUT_DEPTH * body for c in cuts[1:-1]):
        return None
    walls = [0] + cuts[1:-1] + [len(rows)]
    return [_tight(rows, on, band, (walls[i], walls[i + 1])) for i, band in enumerate(bands)]


LINE_REACH = 0.1


def _tight(rows: np.ndarray, on: np.ndarray, band: tuple[int, int], walls: tuple[int, int]) -> tuple[int, int]:
    y0, y1 = band
    core = np.nonzero(on[y0:y1])[0]
    if len(core) == 0:
        return band
    t0, t1 = y0 + int(core[0]), y0 + int(core[-1]) + 1
    reach = int(np.ceil(LINE_REACH * (t1 - t0)))
    lo, hi = t0, t1
    while lo > walls[0] and t0 - lo < reach and rows[lo - 1] > 0:
        lo -= 1
    while hi < walls[1] and hi - t1 < reach and rows[hi] > 0:
        hi += 1
    return lo, hi


def _whole_line(a: np.ndarray, band: tuple[int, int], thr=0.5) -> bool:
    y0, y1 = band
    cols = np.nonzero((a[y0:y1] >= thr).any(axis=0))[0]
    if len(cols) < 2:
        return False
    return int(np.diff(cols).max()) - 1 <= LINE_HOLE * (y1 - y0)


def _crossing_pieces(tops: np.ndarray, bottoms: np.ndarray) -> np.ndarray:
    ys = [y for y in range(int(tops.min()) + 1, int(bottoms.max())) if (bottoms <= y).any() and (tops >= y).any()]
    if not ys:
        return np.zeros(0, np.int64)
    y = min(ys, key=lambda y: int(((tops < y) & (bottoms > y)).sum()))
    return np.nonzero((tops < y) & (bottoms > y))[0] + 1


def wrapped_lines(a: np.ndarray, text: str, thr=0.5) -> tuple[list[str], np.ndarray] | None:
    text = text.strip()
    if len(text) < 2:
        return None
    count, lab, stats, _ = cv2.connectedComponentsWithStats((a >= thr).astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    tops = stats[1:, cv2.CC_STAT_TOP]
    cross = _crossing_pieces(tops, tops + stats[1:, cv2.CC_STAT_HEIGHT])
    if len(cross) <= LINE_CROSS_SHARE * (count - 1):
        a = np.where(np.isin(lab, cross), 0, a)
    bands = line_bands(a, 2, thr, min_ink=0.0)
    if bands is None:
        return None
    ink = a >= thr
    mid = (bands[0][1] + bands[1][0]) // 2
    heights, spans = [], []
    for part in (ink[:mid], ink[mid:]):
        ys, xs = np.nonzero(part.any(axis=1))[0], np.nonzero(part.any(axis=0))[0]
        if len(ys) == 0:
            return None
        heights.append(int(ys[-1] + 1 - ys[0]))
        spans.append(float(xs[-1] + 1 - xs[0]))
    if min(heights) < LINE_TALL_SHARE * max(heights):
        return None
    total, share = _text_width(text), spans[0] / sum(spans)
    n = min(range(1, len(text)), key=lambda j: abs(_text_width(text[:j]) / total - share))
    lines = [text[:n].strip(), text[n:].strip()]
    if not all(lines):
        return None
    return lines, a


def focus_line(alpha: np.ndarray, text: str) -> tuple[np.ndarray, str]:
    lines = text_lines(text)
    wrapped = wrapped_lines(alpha, text) if len(lines) == 1 else None
    lines, shape = wrapped or (lines, alpha)
    bands = line_bands(shape, len(lines), widths=[_text_width(line) for line in lines]) if len(lines) > 1 else None
    if bands is None:
        return alpha, text
    whole = [i for i, band in enumerate(bands) if _whole_line(shape, band)] or list(range(len(lines)))
    i = max(whole, key=lambda j: (len(lines[j]), -j))
    y0, y1 = bands[i]
    out = np.zeros_like(shape)
    out[y0:y1] = shape[y0:y1]
    return out, lines[i]


def feature_of(d: dict) -> str | None:
    return "palt" if d.get("palt") else "halt" if d.get("halt") else None


RENDER_MEMO_BYTES = 256 * 2 ** 20
RENDER_MEMO_ITEMS = 2048
_RENDER_MEMO: OrderedDict = OrderedDict()
_RENDER_MEMO_LOCK = threading.Lock()
_RENDER_MEMO_HELD = [0]


def clear_render_memo() -> None:
    with _RENDER_MEMO_LOCK:
        _RENDER_MEMO.clear()
        _RENDER_MEMO_HELD[0] = 0


def render_memo_bytes() -> int:
    return _RENDER_MEMO_HELD[0]


def _held(value) -> int:
    return 0 if value is None else int(value.nbytes)


def _render_alpha(ref, text, size, tracking, sx=1.0, feature=None):
    key = (ref.path, ref.index, ref.variation, text, size, tracking, sx, feature)
    with _RENDER_MEMO_LOCK:
        if key in _RENDER_MEMO:
            _RENDER_MEMO.move_to_end(key)
            return _RENDER_MEMO[key]
    value = _render_alpha_new(*key)
    with _RENDER_MEMO_LOCK:
        if key in _RENDER_MEMO:
            _RENDER_MEMO.move_to_end(key)
            return _RENDER_MEMO[key]
        if _held(value) <= RENDER_MEMO_BYTES:
            _RENDER_MEMO[key] = value
            _RENDER_MEMO_HELD[0] += _held(value)
            while _RENDER_MEMO_HELD[0] > RENDER_MEMO_BYTES or len(_RENDER_MEMO) > RENDER_MEMO_ITEMS:
                _RENDER_MEMO_HELD[0] -= _held(_RENDER_MEMO.popitem(last=False)[1])
    return value


def _render_alpha_new(path, index, variation, text, size, tracking, sx, feature):
    """文字列の塗りの形(墨の範囲に切り詰めたもの)。sx は横の倍率(長体<1)。字送りも一緒に伸縮する。
    feature は、フォントの palt（かなと約物を詰めた字送り）・halt（約物だけを半角に詰めた字送り）で組む。True は palt。"""
    ref = FontRef(path, index, variation)
    st = TelopStyle(text=text, font=ref, size=size, fill=(255, 255, 255), tracking=tracking,
                    palt=feature is True or feature == "palt", halt=feature == "halt")
    x0, y0, x1, y1 = text_extent(st)
    pad = 4
    w, h = int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad
    m = np.asarray(text_mask(st, (max(w, 1), max(h, 1)), (pad - x0, pad - y0)), np.float32) / 255.0
    if m.max() < 0.5:
        return None
    y0, y1, x0, x1 = _ink_box(m)
    m = m[y0:y1, x0:x1]
    if abs(sx - 1.0) > 1e-3:
        m = cv2.resize(m, (max(1, int(round(m.shape[1] * sx))), m.shape[0]), interpolation=cv2.INTER_AREA)
    m.setflags(write=False)
    return m


SCORE_SHIFT = 2    # 位置合わせで探すずれ(px)。取り出した塗りは上下に 1〜2px ずれることがある
SCORE_SIGMA = 1.0  # 比べる前に両方をぼかす量。輪郭の 0.5〜1px の太りに鈍くする
_blur_cache = {}


def _soft(a, sigma):
    if sigma <= 0:
        return a
    key = (id(a), a.shape)
    hit = _blur_cache.get(key)
    if hit is not None and hit[0] is a:
        return hit[1]
    b = cv2.GaussianBlur(a, (0, 0), sigma)
    if len(_blur_cache) > 4:
        _blur_cache.clear()
    _blur_cache[key] = (a, b)
    return b


def _score(obs, cand, dx=0, dy=0):
    """縦は墨の上下の中央、横は左端を合わせ、±SCORE_SHIFT px のずれで最も重なる所の柔らかい IoU(両方をぼかしてから)。
    実画像では塗りの形が上下に 1〜2px ずれ、輪郭が太るので、左上だけ合わせると正しいフォントの重なりが下がる。"""
    o = _soft(obs, SCORE_SIGMA)
    if _STATE.cut == "bottom":  # 字の下が切り抜きの端で切れている: 上をそろえ、候補も同じ高さで切る
        cand = cand[:obs.shape[0]]
    elif _STATE.cut == "top":
        cand = cand[max(0, cand.shape[0] - obs.shape[0]):]
    c = cv2.GaussianBlur(cand, (0, 0), SCORE_SIGMA) if SCORE_SIGMA > 0 else cand
    cy = (obs.shape[0] - cand.shape[0]) // 2
    r = SCORE_SHIFT
    return max(_score_at(o, c, dx + ddx, cy + dy + ddy) for ddy in range(-r, r + 1) for ddx in range(-r, r + 1))


def _score_at(obs, cand, dx=0, dy=0):
    """墨の左上を合わせた柔らかい IoU。"""
    H = max(obs.shape[0], cand.shape[0] + abs(dy)) + 2
    W = max(obs.shape[1], cand.shape[1] + abs(dx)) + 2
    A = np.zeros((H, W), np.float32)
    B = np.zeros((H, W), np.float32)
    A[1:1 + obs.shape[0], 1:1 + obs.shape[1]] = obs
    oy, ox = 1 + dy, 1 + dx
    if oy < 0 or ox < 0:
        return 0.0
    B[oy:oy + cand.shape[0], ox:ox + cand.shape[1]] = cand
    return float(np.minimum(A, B).sum() / max(np.maximum(A, B).sum(), 1e-6))


TRACK_RATIO_LIMIT = 0.15
SX_LIMIT_HIGH, SX_LIMIT_LOW = 1.37, 0.63


def _tracking_penalty(tr, size):
    """字間が文字サイズの15%を超えて開くテロップはまれ。文字列を字間で無理に合わせた形を減点する。"""
    return 0.5 * max(0.0, abs(tr) / max(size, 1) - TRACK_RATIO_LIMIT)


def at_limit(d: dict) -> bool:
    sx, tr, size = d.get("scale_x", 1.0), d.get("tracking", 0.0), d.get("size", 0)
    return sx >= SX_LIMIT_HIGH or sx <= SX_LIMIT_LOW or abs(tr) > TRACK_RATIO_LIMIT * max(size, 1)


def _try(ref, text, obs, size, sx, feature=None):
    """大きさ size・横倍率 sx のとき、幅が合う字間を解いて重なりを測る。feature は palt・halt で組む（_render_alpha）。
    戻り値は (点, 大きさ, 字間, 横倍率, feature)。"""
    n = max(1, len(text) - 1)
    base = _render_alpha(ref, text, size, 0, 1.0, feature)
    if base is None:
        return None
    w0 = base.shape[1]  # 倍率 1 の幅
    tr = (obs.shape[1] / sx - w0) / n if len(text) > 1 else 0.0
    if abs(tr) <= TRACK_SNAP:
        # 字間 0 は文字列全体の字送り(カーニング込み)、字間ありは1文字ずつ置くので、ごく小さい字間は 0 に揃える
        tr = 0.0
    cand = _render_alpha(ref, text, size, tr, sx, feature) if (tr != 0.0 or abs(sx - 1) > 1e-3) else base
    if cand is None:
        return None
    return _score(obs, cand) - _tracking_penalty(tr, size) - SX_PRIOR * abs(sx - 1.0), size, tr, sx, feature


SX_PRIOR = 0.1  # 横倍率が 1 から離れるほど僅かに減点(1.025 などは実際には使われず、大きさの 1 違いを横倍率で埋め合わせた形)
TRACK_SNAP = 0.25  # これ以下の字間は 0 とみなす(px)


SX_COARSE = (0.7, 0.85, 1.0, 1.15, 1.3)
# 字が切り抜きの端で切れた時(字の下が切れると、高さから大きさを小さく測って字間で幅を埋めてしまう)
CUT_MIN_SHARE = 0.05  # 端の行に、墨の幅のこの割合以上の墨があれば切れている
CUT_SIZES = (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8)  # 高さからの大きさに掛けて試す倍率


class _State(threading.local):
    cut = None  # match_fonts の間だけ "bottom" / "top" / None
    aspect_font = None  # 最後の match_fonts で選んだ高さの見込みのフォント


_STATE = _State()


def _fit_one(ref, text, obs):
    probe = _render_alpha(ref, text, 100, 0)
    if probe is None:
        return None
    size = max(6, int(round(100 * obs.shape[0] / probe.shape[0])))
    best = None
    # 高さからの大きさは ±1 ずれやすい(墨の上下が 1px 違うだけで変わる)。長い文字列ではその差で重なりが大きく落ち、
    # 細かく詰める上位に残れないので、横倍率 1 では大きさ ±1 も試す
    tries = [(size, sx) for sx in SX_COARSE] + [(size - 1, 1.0), (size + 1, 1.0)]
    if _STATE.cut:  # 切れた字の高さは本当の高さより低いので、大きい方へも探す
        tries += [(int(round(size * f)), 1.0) for f in CUT_SIZES]
    tries = [(s, sx, None) for s, sx in tries]
    # テロップは、かなを詰めた字送り(palt)で組まれることが多い。詰めずに組むと字の形が同じでも字の位置がずれ、
    # 元から詰めた字送りの書体(P 付きの書体)に負ける。palt のあるフォントは詰めた組みも試す
    for feature in ("palt", "halt"):
        if palt_layout(ref.path, ref.index, ref.variation, text, feature):
            tries += [(size, 1.0, feature), (size - 1, 1.0, feature), (size + 1, 1.0, feature)]
    for s, sx, feature in tries:
        r = _try(ref, text, obs, max(6, s), sx, feature)
        if r and (best is None or r[0] > best[0]):
            best = r
    return best


def match_fonts(alpha_fill: np.ndarray, text: str, top=10, font_dirs: list[Path] | None = None, cache: Path | None = None):
    """戻り値: [{font, path, index, variation, iou, size, tracking, scale_x, palt, halt, same_glyphs?}] を重なりの高い順に。
    palt が真の時は、かなを詰めた字送り(フォントの palt)、halt が真の時は、約物だけを詰めた字送り(フォントの halt)で組んだ形が合った。

    font_dirs を省くと default_font_dirs()。cache はフォントの一覧の置き場（.npz）。"""
    _STATE.aspect_font = _aspect_font(candidates(text.strip(), font_dirs, cache))
    alpha_fill, text = focus_line(alpha_fill, text)
    alpha_fill, (y0, y1, x0, x1), obs = observed(alpha_fill, text)
    _STATE.cut = cut_edge(alpha_fill, y0, y1)
    try:
        return _match(obs, text, top, font_dirs, cache)
    finally:
        _STATE.cut = None


def observed(alpha_fill: np.ndarray, text: str):
    alpha_fill = _drop_edge_fragments(alpha_fill, text.strip())
    box = _observed_box(alpha_fill, text.strip())
    y0, y1, x0, x1 = box
    return alpha_fill, box, alpha_fill[y0:y1, x0:x1].astype(np.float32)


def cut_edge(alpha_fill: np.ndarray, y0: int, y1: int) -> str | None:
    """字の塗りが切り抜きの下（上）の端で切れているか。墨の外接矩形が端に届き、端の行に墨の幅の CUT_MIN_SHARE 以上の
    墨がある時 "bottom"（"top"）。"""
    h = alpha_fill.shape[0]
    ink = alpha_fill >= 0.5
    width = max(int(ink.any(axis=0).sum()), 1)
    if y1 >= h and ink[h - 1].sum() >= CUT_MIN_SHARE * width:
        return "bottom"
    if y0 <= 0 and ink[0].sum() >= CUT_MIN_SHARE * width:
        return "top"
    return None


def _match(obs, text, top, font_dirs, cache):
    text = text.strip()  # 文中の空白は字送りに効くので残す(渡された文字列のまま測る)
    results = []
    for ref in candidates(text, font_dirs, cache):
        try:
            r = _fit_one(ref, text, obs)
        except Exception:
            continue
        if r:
            results.append((r[0], ref, r[1], r[2], r[3], r[4]))
    results.sort(key=lambda t: -t[0])
    # 上位だけ、大きさ・横倍率を細かく、位置のずれも振って詰める
    refined = []
    for sc, ref, s0, tr0, sx0, feature in results[:top * 2]:
        best = (sc, s0, tr0, sx0, feature)
        sizes = (s0 - 1, s0, s0 + 1) if not _STATE.cut else tuple(range(int(s0 * 0.95), int(s0 * 1.05) + 2, max(1, s0 // 50)))
        for s in sizes:
            for sx in np.arange(sx0 - 0.075, sx0 + 0.076, 0.025):
                r = _try(ref, text, obs, s, float(sx), feature)
                if r and r[0] > best[0]:
                    best = r
        _, s, tr, sx, feature = best
        cand = _render_alpha(ref, text, s, tr, sx, feature)
        shift = _score(obs, cand)  # ずれの探索は _score の中で行う
        refined.append(dict(font=ref.label, path=ref.path, index=ref.index, variation=ref.variation,
                            iou=round(shift - _tracking_penalty(tr, s), 4), size=s, tracking=round(tr, 2),
                            scale_x=round(float(sx), 3), palt=feature == "palt", halt=feature == "halt"))
    refined.sort(key=lambda d: -d["iou"])
    # 字形が同じフォント(同じ書体の別名ファイル、TTC 内の同じ字形の面)は1件にまとめる。
    # IoU が完全に一致するもの、または同じファイルの別の面で文字列の字形を描いて同じになるもの
    grouped = []
    for d in refined:
        same = None
        for g in grouped:
            if abs(g["iou"] - d["iou"]) < 1e-4 and g["size"] == d["size"]:
                same = g
                break
            if g["path"] == d["path"] and g["index"] != d["index"] and _same_glyphs(g, d, text):
                same = g
                break
            if font_identity(g["path"], g["index"], g["variation"]) == font_identity(d["path"], d["index"], d["variation"]):
                same = g  # 同じ書体・同じスタイルの別ファイル(静的版と可変版、別フォルダの同じフォントなど)
                break
        if same is not None:
            same.setdefault("same_glyphs", []).append(d["font"])
        else:
            grouped.append(d)
    return grouped[:top]


_IDENT = {}


def font_identity(path: str, index: int, variation: str | None) -> tuple:
    """(ファミリー名, スタイル名) を正規化したもの。可変フォントは名前付きインスタンス名をスタイルにする。"""
    key = (path, index, variation)
    if key not in _IDENT:
        try:
            tt = TTCollection(path, lazy=True).fonts[index] if path.lower().endswith(".ttc") else TTFont(path, lazy=True)
            nm = tt["name"]
            fam = nm.getDebugName(16) or nm.getDebugName(1) or Path(path).stem
            sty = variation or nm.getDebugName(17) or nm.getDebugName(2) or ""
            norm = lambda v: re.sub(r"[\s\-_]", "", str(v)).lower()
            _IDENT[key] = (norm(fam), norm(sty))
        except Exception:
            _IDENT[key] = (Path(path).name.lower(), str(index), str(variation))
    return _IDENT[key]


def _same_glyphs(a: dict, b: dict, text: str) -> bool:
    """2つのフォント(の面)で、文字列の各字の字形が同じか(字送りは問わない)。"""
    from .render import FontRef
    for ch in dict.fromkeys(text):
        ma = _render_alpha(FontRef(a["path"], a["index"], a["variation"]), ch, 48, 0)
        mb = _render_alpha(FontRef(b["path"], b["index"], b["variation"]), ch, 48, 0)
        if ma is None or mb is None or ma.shape != mb.shape or float(np.abs(ma - mb).mean()) > 0.01:
            return False
    return True


AREA_TOL = 0.03  # 面積の比(対数)の許容。塗りの取り出しの誤差は 1〜3%
AREA_W = 1.0     # 許容を超えた分の減点の重み。隣のウェイトは面積が約 10% 違う
AREA_MARGIN = 0.01  # 重なりが最良からこの差以内の候補だけを面積で並べ替える
AREA_FAR_LOW, AREA_FAR_HIGH = 0.85, 1.2  # 重なりの 1 位の面積の比がこの外なら、並べ替える幅を広げる
AREA_MARGIN_WIDE = 0.03


REGION_PENALTY = 0.02  # かな・漢字を含む文字列で、中国語・韓国語向けの地域版(同じ書体の JP 版がある)を僅かに下げる
_REGION_RE = re.compile(r"(Sans|Serif)(SC|TC|HK|KR|CN)(?![A-Za-z])|CJK(sc|tc|hk|kr)(?![A-Za-z])")


def _non_jp_region(path: str) -> bool:
    """Noto Sans SC / Source Han Sans KR / Noto Sans CJK kr などの地域版。かなの字形は日本語版と同じで、漢字だけが少し違う。"""
    return bool(_REGION_RE.search(Path(path).name))


def rerank_by_area(cands: list, text: str, ink_area: float, alpha: np.ndarray | None = None) -> list:
    """候補を、字形の墨の面積と画像から取り出した塗りの面積(色の混ざりから割合を出したもの)の差で減点して並べ直す。

    ぼけ・圧縮は形を太らせて見せるので、重なり(IoU)だけでは1段太いウェイトを選びやすい。
    面積はぼけても保たれるので、同じ書体のウェイトの区別に効く。
    alpha(match_fonts に渡した塗り)を渡すと、塗りが字形より太い(細い)候補は輪郭を e px 動かして当て直し、
    重なりが EMBOLDEN_GAIN 以上上がる時だけ embolden を付け、大きさ・字間・重なりを当て直した値に替える。"""
    from .embolden import refit, shape_of
    if alpha is not None:
        line_alpha, text = focus_line(alpha, text)
        if line_alpha is not alpha:
            alpha, ink_area = line_alpha, float(line_alpha.sum())
    kana = any(0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF for c in text)  # かなか漢字(日本語のテロップ)
    obs = observed(alpha, text)[2] if alpha is not None and ink_area > 0 else None
    out = []
    for d in cands:
        if obs is not None:
            d = refit(d, text, obs) or d
        m = shape_of(d, text)
        if m is None or ink_area <= 0:
            out.append(dict(d, area_ratio=None, score=d["iou"]))
            continue
        r = float(m.sum()) / ink_area
        pen = AREA_W * max(0.0, abs(np.log(r)) - AREA_TOL)
        if kana and _non_jp_region(d["path"]):
            pen += REGION_PENALTY
        out.append(dict(d, area_ratio=round(r, 3), score=round(d["iou"] - pen, 4)))
    # 面積は重なりがほぼ同じ候補の間の決め手にだけ使う(塗りの取り出しが劣化で太ると面積は一律にずれ、
    # 重なりの差がはっきりした候補まで入れ替えてしまうため)
    top = max(out, key=lambda d: d["iou"])
    best = top["iou"]
    margin = AREA_MARGIN
    if top["area_ratio"] is not None and not AREA_FAR_LOW <= top["area_ratio"] <= AREA_FAR_HIGH:
        # 重なりの 1 位の墨の面積が元から大きく外れる時は、1 段細い（太い）書体が、字に付いた背景の混じり物などで
        # 重なりを僅かに上回った見込み（例: 面積 0.7 倍の書体が 1 位で、面積の合う書体が重なり 0.03 下）
        margin = AREA_MARGIN_WIDE
    close = sorted((d for d in out if d["iou"] >= best - margin), key=lambda d: -d["score"])
    rest = sorted((d for d in out if d["iou"] < best - margin), key=lambda d: -d["iou"])
    return close + rest
