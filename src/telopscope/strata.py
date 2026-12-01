# SPDX-License-Identifier: MIT
import numpy as np

from . import rim

EXCESS_MIN_TOLS = getattr(rim, "EXCESS_MIN_TOLS", 2.0)
LINE_NEAR = 1
LINE_FAR = 3


def bands(lab, fill, max_d, sectors=rim.SECTORS):
    dist, sec = rim._sector_map(fill, sectors)
    return rim._band_medians(lab, dist, sec, rim._outside(fill, dist), 0, int(max_d), sectors)


def _same(a, b, similar):
    return a == b or (similar is not None and bool(similar[a][b]))


def band_runs(med, cnt, centers, similar, assign_de):
    out = []
    for s in range(med.shape[0]):
        runs = []
        for j in range(med.shape[1]):
            if cnt[s, j] < rim.MIN_SECTOR_PX:
                break
            de = np.linalg.norm(centers - med[s, j], axis=1)
            k = int(de.argmin())
            if de[k] >= assign_de:
                continue
            if runs and runs[-1][2] >= j - 1 and _same(runs[-1][0], k, similar):
                runs[-1][2] = j + 1
            else:
                runs.append([k, j, j + 1])
        out.append([tuple(r) for r in runs if r[2] - r[1] >= rim.STEP_RUN])
    return out


def sector_runs(lab, fill, modes, similar, max_d, sectors=rim.SECTORS, assign_de=12.0):
    med, cnt = bands(lab, fill, max_d, sectors)
    return band_runs(med, cnt, np.stack([m.lab for m in modes]), similar, assign_de)


def _fill_leftover(runs, fill_color, similar):
    return bool(runs) and fill_color is not None and runs[0][1] <= rim.STEP_RUN and _same(runs[0][0], fill_color, similar)


def consensus(runs_by_sector, fill_color, similar=None):
    pos = [1 if _fill_leftover(runs, fill_color, similar) else 0 for runs in runs_by_sector]
    found = []
    while True:
        heads = {s: runs[pos[s]] for s, runs in enumerate(runs_by_sector) if pos[s] < len(runs)}
        votes = {}
        for run in heads.values():
            rep = next((k for k in votes if _same(k, run[0], similar)), run[0])
            votes[rep] = votes.get(rep, 0) + 1
        if not votes:
            return found
        color = max(votes, key=votes.get)
        starts, ends, between, taken = {}, {}, {}, {}
        for s in heads:
            pair = runs_by_sector[s][pos[s]:pos[s] + 2]
            hit = next((i for i, run in enumerate(pair) if _same(run[0], color, similar)), None)
            if hit is None:
                continue
            starts[s], ends[s], taken[s] = pair[hit][1], pair[hit][2], hit + 1
            if hit:
                between[s] = pair[0]
        if len(starts) < max(rim.MIN_SECTORS, (len(heads) + 1) // 2):
            return found
        for s, n in taken.items():
            pos[s] += n
        found.append(dict(color=color, starts=starts, ends=ends, between=between))


def _units(idx, sectors):
    th = 2 * np.pi * np.asarray(idx) / sectors
    return np.stack([np.cos(th), np.sin(th)], axis=1)


def _shape(kind, radius, offset, pred, vals, idx, tol, unpushed=None):
    res = np.abs(pred - vals)
    inlier = res <= tol
    bare = inlier if unpushed is None or not (inlier & unpushed).any() else inlier & unpushed
    return dict(kind=kind, radius=float(radius), offset=offset, share=float(inlier.mean()), mean=float(res.mean()),
                count=len(idx), fitted=[idx[i] for i in np.flatnonzero(inlier)], bare=[(idx[i], float(vals[i])) for i in np.flatnonzero(bare)])


def _one_sided(offset, units, tol):
    return float(np.hypot(offset[0], offset[1])) >= EXCESS_MIN_TOLS * tol and int((units @ offset > tol).sum()) >= 2


def _ring(vals, idx, tol):
    def score(w):
        res = np.abs(vals - w)
        return int((res <= tol).sum()), -float(res.mean())

    radius = max(np.unique(np.append(vals, np.median(vals))), key=score)
    return _shape("ring", radius, None, np.full(len(vals), radius), vals, idx, tol)


def _copy(ends, start, vals, idx, units, tol, min_sectors):
    got = rim.ring_split(ends, start, tol, min_sectors)
    if got is None or got["excess"] is None:
        return None
    sol = np.array([start + got["width"], got["excess"][0], got["excess"][1]], float)
    for _ in range(len(vals)):
        design = np.column_stack([np.ones(len(vals)), units * (units @ sol[1:] > 0)[:, None]])
        inlier = np.abs(design @ sol - vals) <= tol
        if inlier.sum() < min_sectors:
            break
        better = np.linalg.lstsq(design[inlier], vals[inlier], rcond=None)[0]
        if np.allclose(better, sol, atol=1e-3):
            break
        sol = better
    if not _one_sided(sol[1:], units, tol):
        return None
    push = units @ sol[1:]
    return _shape("copy", sol[0], (float(sol[1]), float(sol[2])), sol[0] + np.clip(push, 0, None), vals, idx, tol, push <= tol)


def _moved(vals, idx, units, tol, min_sectors):
    design = np.column_stack([np.ones(len(vals)), units])
    keep = np.ones(len(vals), bool)
    for _ in range(len(vals)):
        sol = np.linalg.lstsq(design[keep], vals[keep], rcond=None)[0]
        inlier = np.abs(design @ sol - vals) <= tol
        if inlier.sum() < min_sectors or (inlier == keep).all():
            break
        keep = inlier
    if not _one_sided(sol[1:], units, tol):
        return None
    return _shape("moved", sol[0], (float(sol[1]), float(sol[2])), design @ sol, vals, idx, tol)


def boundary(ends, start, tol=rim.FIT_TOL, min_sectors=rim.MIN_SECTORS):
    idx = [i for i, e in enumerate(ends) if e is not None]
    if len(idx) < min_sectors:
        return None
    vals = np.array([ends[i] for i in idx], float)
    units = _units(idx, len(ends))
    shapes = [_ring(vals, idx, tol), _copy(ends, start, vals, idx, units, tol, min_sectors), _moved(vals, idx, units, tol, min_sectors)]
    return max((s for s in shapes if s is not None), key=lambda s: (s["share"], s["kind"] == "ring", -s["mean"]))


def _delta(med, cnt, color):
    de = np.linalg.norm(med - np.asarray(color, np.float32), axis=2)
    de[cnt < rim.MIN_SECTOR_PX] = np.nan
    return de


def _step_end(de, begin, reach):
    near = next((j for j in range(begin, min(reach, len(de))) if de[j] < rim.STEP_DE), None)
    if near is None:
        return None
    far = de >= rim.STEP_DE
    return next((j for j in range(near + 1, len(de) - rim.STEP_RUN + 1) if far[j:j + rim.STEP_RUN].all()), None)


def line_color(med, cnt, inner_end):
    picks = []
    for s, inner in enumerate(inner_end):
        if inner is None:
            continue
        span = slice(int(inner) + LINE_NEAR, int(inner) + LINE_FAR + 1)
        rows = med[s, span][cnt[s, span] >= rim.MIN_SECTOR_PX]
        if len(rows):
            picks.append(np.median(rows, axis=0))
    return None if len(picks) < rim.MIN_SECTORS else np.median(np.array(picks), axis=0)


def thin_end(med, cnt, inner_end, line_lab):
    de = _delta(med, cnt, line_lab)
    ends = []
    for s, inner in enumerate(inner_end):
        hit = None if inner is None else _step_end(de[s], int(inner), int(inner) + LINE_FAR + 1)
        ends.append(None if hit is None else float(hit))
    return ends


def _layer_color(layer, med):
    return np.median(np.array([np.median(med[s, a:layer["ends"][s]], axis=0) for s, a in layer["starts"].items()]), axis=0)


def _outer_ends(layer, nxt, own, sectors):
    vals = [None] * sectors
    for s in layer["starts"]:
        before = None
        if nxt is not None and s in nxt["starts"]:
            before = nxt["between"][s][2] if s in nxt["between"] else layer["ends"][s]
        adjacent = before is not None and nxt["starts"][s] - before <= LINE_FAR
        if adjacent and (own[s] is None or before - own[s] <= rim.MAX_SHIFT):
            vals[s] = (before + nxt["starts"][s]) / 2
        elif own[s] is not None:
            vals[s] = float(own[s])
    return vals


def _between(layer, nxt, own, med, got, sectors):
    if got["kind"] != "copy":
        return None
    pushed = np.flatnonzero(_units(np.arange(sectors), sectors) @ np.array(got["offset"]) > rim.FIT_TOL)
    picks = {}
    for s in (int(v) for v in pushed):
        if s not in layer["starts"]:
            continue
        if nxt is not None and s in nxt["between"]:
            picks[s] = np.median(med[s, nxt["between"][s][1]:nxt["between"][s][2]], axis=0)
        elif own[s] is not None and layer["ends"][s] - own[s] >= rim.STEP_RUN:
            picks[s] = np.median(med[s, own[s]:layer["ends"][s]], axis=0)
    if 2 * len(picks) < len(pushed):
        return None
    return dict(lab=np.median(np.array(list(picks.values())), axis=0), sectors=sorted(picks))


def _accept(got, grad, fill, min_share, min_sharp, sectors):
    if got is None or got["share"] < min_share or 2 * len(got["fitted"]) < sectors:
        return None
    sharp = rim.end_sharpness(grad, fill, got["bare"], sectors)
    return None if sharp < min_sharp else sharp


def _entry(lab, mode, got, sharp, ends, start, between, thin):
    return dict(lab=np.asarray(lab, np.float32), mode=mode, kind=got["kind"], radius=got["radius"], width=got["radius"] - start,
                offset=got["offset"], share=got["share"], mean=got["mean"], count=got["count"], fitted=got["fitted"], sharp=sharp, ends=ends,
                between=between, thin=thin)


def _thin_line(med, cnt, last, grad, fill, min_share, min_sharp, sectors):
    line = line_color(med, cnt, last["ends"])
    if line is None or np.linalg.norm(line - last["lab"]) < rim.STEP_DE:
        return None
    ends = thin_end(med, cnt, last["ends"], line)
    got = boundary(ends, last["radius"])
    sharp = _accept(got, grad, fill, min_share, min_sharp, sectors)
    if sharp is None or got["radius"] <= last["radius"]:
        return None
    return _entry(line, None, got, sharp, ends, last["radius"], None, True)


def read(lab, fill, modes, similar, grad, max_d, min_share, min_sharp, sectors=rim.SECTORS, assign_de=12.0):
    if not fill.any() or not modes:
        return []
    med, cnt = bands(lab, fill, max_d, sectors)
    centers = np.stack([m.lab for m in modes])
    fill_color = int(np.linalg.norm(centers - np.median(lab[fill], axis=0), axis=1).argmin())
    found = consensus(band_runs(med, cnt, centers, similar, assign_de), fill_color, similar)
    out, radius = [], 0.0
    for i, layer in enumerate(found):
        nxt = found[i + 1] if i + 1 < len(found) else None
        color = _layer_color(layer, med)
        de = _delta(med, cnt, color)
        own = {s: _step_end(de[s], a, layer["ends"][s]) for s, a in layer["starts"].items()}
        ends = _outer_ends(layer, nxt, own, sectors)
        got = boundary(ends, radius)
        sharp = _accept(got, grad, fill, min_share, min_sharp, sectors)
        if sharp is None or got["radius"] <= radius:
            break
        out.append(_entry(color, int(layer["color"]), got, sharp, ends, radius, _between(layer, nxt, own, med, got, sectors), False))
        radius = got["radius"]
    if not out:
        return out
    again = _thin_line(med, cnt, out[-2], grad, fill, min_share, min_sharp, sectors) if len(out) > 1 else None
    if again is not None and len(again["fitted"]) > len(out[-1]["fitted"]):
        return out[:-1] + [again]
    line = _thin_line(med, cnt, out[-1], grad, fill, min_share, min_sharp, sectors)
    return out + [line] if line is not None else out
