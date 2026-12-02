# SPDX-License-Identifier: MIT
import numpy as np

from .colorfit import grad_u

BOTTOMS = np.arange(0.15, 0.851, 0.025)
CURVES = (-0.12, -0.06, 0.0, 0.04, 0.08, 0.12, 0.2)
OPACITIES = np.arange(0.1, 0.951, 0.05)
SOFT = 1.5
MIN_GAIN = 0.3
MIN_DROP = 0.01
MIN_PX = 200
SEARCH_PX = 6000
WHITE = np.ones(3, np.float32)


def _frame(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    u = grad_u(alpha, 90.0)
    cols = np.nonzero((alpha > 0.01).any(axis=0))[0]
    cx, half = (cols[0] + cols[-1]) / 2, max((cols[-1] - cols[0]) / 2, 1.0)
    rows = np.nonzero((alpha > 0.01).any(axis=1))[0]
    x = (np.arange(alpha.shape[1]) - cx) / half
    return u, np.broadcast_to(x, alpha.shape), float(max(rows[-1] - rows[0], 1))


def band(alpha: np.ndarray, bottom: float, curve: float, soft: float = SOFT) -> np.ndarray:
    u, x, height = _frame(alpha)
    return np.clip(((bottom - curve * x * x) - u) * height / soft + 0.5, 0, 1).astype(np.float32)


def shade(base: np.ndarray, alpha: np.ndarray, p: dict) -> np.ndarray:
    s = (p["opacity"] * band(alpha, p["bottom"], p["curve"], p.get("soft", SOFT)))[..., None]
    return (np.asarray(base, np.float32) * (1 - s) + WHITE * s).astype(np.float32)


def _bow(u: np.ndarray, x: np.ndarray, height: float, bottom: float, curve: float) -> np.ndarray:
    return np.clip(((bottom - curve * x * x) - u) * height / SOFT + 0.5, 0, 1)


def _linear_fit(img: np.ndarray, u: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 1 - s
    t = img - s[..., None]
    a11, a12, a22 = (w * w).sum(-1), (w * w * u).sum(-1), (w * w * u * u).sum(-1)
    b1, b2 = ((w[..., None] * t).sum(-2)), ((w * u)[..., None] * t).sum(-2)
    det = np.maximum(a11 * a22 - a12 * a12, 1e-9)[..., None]
    p0 = (a22[..., None] * b1 - a12[..., None] * b2) / det
    p1 = (a11[..., None] * b2 - a12[..., None] * b1) / det
    fit = (p0[..., None, :] + p1[..., None, :] * u[..., None]) * w[..., None] + s[..., None]
    return np.stack([p0, p0 + p1], -2), ((fit - img) ** 2).sum((-1, -2))


def fit(img: np.ndarray, current: np.ndarray, alpha: np.ndarray, inside: np.ndarray) -> tuple[dict, list] | None:
    ys, xs = np.nonzero(inside)
    if len(ys) < MIN_PX:
        return None
    u_all, x_all, height = _frame(alpha)
    u, x, px = u_all[ys, xs], x_all[ys, xs], img[ys, xs]
    err_now = float(((current[ys, xs] - px) ** 2).sum())
    _, err_plain = _linear_fit(px, u, np.zeros_like(u))
    ref = min(err_now, float(err_plain))
    step = max(1, len(ys) // SEARCH_PX)
    su, sx, spx = u[::step], x[::step], px[::step]
    best = None
    for bottom in BOTTOMS:
        for curve in CURVES:
            _, errs = _linear_fit(spx, su, OPACITIES[:, None] * _bow(su, sx, height, bottom, curve)[None])
            j = int(np.argmin(errs))
            if best is None or errs[j] < best[0]:
                best = (float(errs[j]), dict(opacity=round(float(OPACITIES[j]), 2), bottom=round(float(bottom), 3),
                                             curve=curve, soft=SOFT))
    p = best[1]
    ends, err = _linear_fit(px, u, p["opacity"] * _bow(u, x, height, p["bottom"], p["curve"]))
    err = float(err)
    drop = np.sqrt(ref / px.size) - np.sqrt(err / px.size)
    if 1 - err / max(ref, 1e-9) < MIN_GAIN or drop < MIN_DROP:
        return None
    return p, [np.clip(c, 0, 1) for c in ends]
