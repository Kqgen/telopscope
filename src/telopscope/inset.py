# SPDX-License-Identifier: MIT
import cv2
import numpy as np

DISTANCES = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
ANGLES = np.arange(0.0, 360.0, 30.0)
BLURS = (1.0, 2.0, 3.0, 4.0, 6.0)
MIN_GAIN = 0.3
MIN_DROP = 0.01
MIN_PX = 200
MIN_DARKER = 15.0


def cast(alpha: np.ndarray, dx: float, dy: float, blur: float) -> np.ndarray:
    a = alpha.astype(np.float32)
    moved = cv2.warpAffine(1 - a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    return cv2.GaussianBlur(moved, (0, 0), blur, borderType=cv2.BORDER_REPLICATE) * a


def _lightness(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.asarray(rgb, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab)[:, 0, 0]


def _offset(p: dict) -> tuple[float, float]:
    th = np.deg2rad(p["angle"])
    return p["distance"] * np.cos(th), p["distance"] * np.sin(th)


def shade(base: np.ndarray, alpha: np.ndarray, p: dict) -> np.ndarray:
    dx, dy = _offset(p)
    s = (p["opacity"] * cast(alpha, dx, dy, p["blur"]))[..., None]
    c = np.array([int(p["color"][i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
    return np.clip(np.asarray(base, np.float32) * (1 - s) + c * s, 0, 1).astype(np.float32)


def _solve(s0: np.ndarray, b: np.ndarray, r: np.ndarray) -> tuple[float, np.ndarray]:
    ss = float((s0 * s0).sum())
    sb = (s0[:, None] ** 2 * b).sum(axis=0)
    bb = float((s0[:, None] ** 2 * b * b).sum())
    sr = (s0[:, None] * r).sum(axis=0)
    br = float((s0[:, None] * b * r).sum())
    A = np.zeros((4, 4))
    A[:3, :3] = np.eye(3) * ss
    A[:3, 3] = A[3, :3] = -sb
    A[3, 3] = bb
    x = np.linalg.lstsq(A + np.eye(4) * 1e-9, np.r_[sr, -br], rcond=None)[0]
    a = float(np.clip(x[3], 0, 1))
    return a, np.clip(x[:3], 0, a)


def fit(img: np.ndarray, base: np.ndarray, alpha: np.ndarray, inside: np.ndarray) -> dict | None:
    ys, xs = np.nonzero(inside)
    if len(ys) < MIN_PX:
        return None
    b = base[ys, xs]
    r = img[ys, xs] - b
    err0 = float((r ** 2).sum())
    best = None
    for distance in DISTANCES:
        for angle in ANGLES:
            dx, dy = distance * np.cos(np.deg2rad(angle)), distance * np.sin(np.deg2rad(angle))
            for blur in BLURS:
                s0 = cast(alpha, dx, dy, blur)[ys, xs]
                if float(s0.max()) < 1e-3:
                    continue
                a, w = _solve(s0, b, r)
                err = float(((r - s0[:, None] * (w - a * b)) ** 2).sum())
                if best is None or err < best[0]:
                    best = (err, a, w, dict(distance=distance, angle=float(angle), blur=blur))
    if best is None or best[1] <= 0:
        return None
    err, a, w, p = best
    drop = np.sqrt(err0 / r.size) - np.sqrt(err / r.size)
    if 1 - err / max(err0, 1e-9) < MIN_GAIN or drop < MIN_DROP:
        return None
    c = np.clip(w / a, 0, 1)
    if _lightness(c)[0] > float(np.median(_lightness(b))) - MIN_DARKER:
        return None
    return dict(p, opacity=round(a, 3), color="#" + "".join(f"{int(round(v * 255)):02X}" for v in c))
