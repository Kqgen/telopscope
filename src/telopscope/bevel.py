# SPDX-License-Identifier: MIT
import cv2
import numpy as np

BLURS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
HEIGHTS = (2.0, 4.0, 8.0, 16.0, 32.0)
AZIMUTHS = np.arange(0.0, 360.0, 15.0)
ELEVATION = 45.0
MIN_GAIN = 0.3
MIN_DROP = 0.01
MIN_PX = 200


def normals(alpha: np.ndarray, blur: float, height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), blur) * height
    nx = -cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 4
    ny = -cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 4
    n = np.sqrt(nx * nx + ny * ny + 1)
    return nx / n, ny / n, 1 / n


def _lift(nx, ny, nz, azimuth, elevation):
    az, el = np.deg2rad(azimuth), np.deg2rad(elevation)
    return np.clip((nx * np.cos(az) + ny * np.sin(az)) * np.cos(el) + nz * np.sin(el), 0, 1) - np.sin(el)


def _apply(base, s):
    s = s[..., None]
    return np.where(s > 0, base + (1 - base) * s, base * (1 + s))


def shade(base: np.ndarray, alpha: np.ndarray, p: dict) -> np.ndarray:
    nx, ny, nz = normals(alpha, p["blur"], p["height"])
    s = p["strength"] * _lift(nx, ny, nz, p["azimuth"], p["elevation"])
    return np.clip(_apply(np.asarray(base, np.float32), s), 0, 1).astype(np.float32)


def fit(img: np.ndarray, base: np.ndarray, alpha: np.ndarray, inside: np.ndarray) -> dict | None:
    ys, xs = np.nonzero(inside)
    if len(ys) < MIN_PX:
        return None
    b = base[ys, xs]
    r = img[ys, xs] - b
    err0 = float((r ** 2).sum())
    az, el = np.deg2rad(AZIMUTHS), np.deg2rad(ELEVATION)
    best = None
    for blur in BLURS:
        for height in HEIGHTS:
            nx, ny, nz = (c[ys, xs][:, None] for c in normals(alpha, blur, height))
            f = np.clip((nx * np.cos(az) + ny * np.sin(az)) * np.cos(el) + nz * np.sin(el), 0, 1) - np.sin(el)
            g = np.where(f[..., None] > 0, 1 - b[:, None], b[:, None]) * f[..., None]
            num = (g * r[:, None]).sum(axis=(0, 2))
            den = np.maximum((g * g).sum(axis=(0, 2)), 1e-9)
            k = np.maximum(num / den, 0)
            err = err0 - 2 * k * num + k * k * den
            j = int(np.argmin(err))
            if best is None or err[j] < best[0]:
                best = (float(err[j]), dict(blur=blur, height=height, azimuth=float(AZIMUTHS[j]), elevation=ELEVATION,
                                            strength=round(float(k[j]), 3)))
    err, p = best
    drop = np.sqrt(err0 / r.size) - np.sqrt(err / r.size)
    if 1 - err / max(err0, 1e-9) < MIN_GAIN or drop < MIN_DROP:
        return None
    return p
