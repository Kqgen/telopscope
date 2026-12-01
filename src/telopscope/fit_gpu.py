# SPDX-License-Identifier: MIT
import contextlib
import functools
import os

import cv2
import numpy as np

ENV = "TELOPSCOPE_GPU"
_TAB_BITS = 5
_TAB = 1 << _TAB_BITS
_AB_SCALE = 1 << 10
_CACHE_LIMIT = 256


@functools.lru_cache(maxsize=1)
def _gpu_torch():
    try:
        import torch
    except (ImportError, OSError):
        return None
    device = pick_device(torch)
    return None if device == "cpu" or not _works_on(torch, device) else (torch, device)


def pick_device(torch) -> str:
    """CUDA が使えれば "cuda"、無ければ "cpu"。MPS は float32 の結果が CPU とずれるので使わない。"""
    cuda = getattr(torch, "cuda", None)
    return "cuda" if cuda is not None and cuda.is_available() else "cpu"


def _works_on(torch, device: str) -> bool:
    try:
        x = torch.ones((1, 1, 8, 8), dtype=torch.float32, device=device)
        torch.nn.functional.conv2d(x, torch.ones((1, 1, 1, 3), dtype=torch.float32, device=device)).cpu()
        torch.nn.functional.avg_pool2d(x, 2).cpu()
    except RuntimeError:
        return False
    return True


def make_core(model, ss: int):
    if os.environ.get(ENV) == "0":
        return None
    found = _gpu_torch()
    return None if found is None else GpuCore(model, ss, *found)


def _quantized_shift(delta: float) -> tuple[int, float]:
    """cv2.warpAffine が平行移動の小数部を 1/32 に丸めて使うのと同じ (整数部, 端数)。"""
    step = (round(-float(np.float32(delta)) * _AB_SCALE) + _AB_SCALE // _TAB // 2) >> (10 - _TAB_BITS)
    return step >> _TAB_BITS, (step & (_TAB - 1)) / _TAB


class GpuCore:
    def __init__(self, model, ss: int, torch, device: str):
        self.m, self.ss, self.torch = model, ss, torch
        self.F = torch.nn.functional
        self.dev = torch.device(device)
        self.alpha_fill = self._upload(model.alpha_fill)
        self._dists = {}
        self._tensors = {}
        self._reflect_cache = {}
        self._shape_key = None
        self._shape = None

    def _upload(self, array):
        return self.torch.from_numpy(np.ascontiguousarray(array, np.float32)).to(self.dev)

    def _remember(self, store: dict, source, make):
        entry = store.get(id(source))
        if entry is None or entry[0] is not source:
            if len(store) >= _CACHE_LIMIT:
                store.clear()
            entry = store[id(source)] = (source, make(source))
        return entry[1]

    def _dist(self, dist):
        return self._remember(self._dists, self.m.dist_hi if dist is None else dist, self._upload)

    def _roi_subs(self, dist):
        h, w = self.alpha_fill.shape
        view = self._dist(dist).view(h, self.ss, w, self.ss)
        return view[self.ys, :, self.xs, :].reshape(len(self.ys), self.ss * self.ss)

    def bind(self, ys, xs, bg):
        torch, m = self.torch, self.m
        w = self.alpha_fill.shape[1]
        self.ys = torch.from_numpy(ys).to(self.dev)
        self.xs = torch.from_numpy(xs).to(self.dev)
        self.idx = self.ys * w + self.xs
        self.bg = self._upload(bg[ys, xs])
        self.img = self._upload(m.img[ys, xs])
        self.af = self._upload(m.alpha_fill[ys, xs][:, None])
        dists = [m.dist_hi] if m.layer_dist is None else m.layer_dist
        made = {}
        for dist in dists:
            made.setdefault(id(dist), self._roi_subs(dist))
        self.subs = [made[id(dist)] for dist in dists]
        self._tensors.clear()

    def _coverage_t(self, D: float, dist):
        ss = self.ss
        cov = (float(D) - self._dist(dist) + 0.5 / ss).clamp_(0, 1 / ss) * ss
        return self.F.avg_pool2d(cov[None, None], ss)[0, 0]

    def coverage(self, D: float, dist=None) -> np.ndarray:
        return self._coverage_t(D, dist).cpu().numpy()

    def _cum(self, widths):
        return [float(v) for v in np.cumsum(self.m.solid(widths)[::-1])[::-1]]

    def shape(self, widths):
        m = self.m
        key = tuple(np.round(np.asarray(widths, np.float64), 6))
        if self._shape_key != key:
            cum = self._cum(widths)
            if not cum:
                shape = self.alpha_fill
            else:
                shape = self._coverage_t(cum[0], None if m.layer_dist is None else m.layer_dist[0])
            self._shape_key, self._shape = key, shape
        return self._shape

    def _reflect(self, n: int, r: int):
        key = (n, r)
        if key not in self._reflect_cache:
            torch = self.torch
            i = torch.arange(-r, n + r, device=self.dev)
            if n == 1:
                self._reflect_cache[key] = torch.zeros_like(i)
            else:
                period = 2 * n - 2
                j = i % period
                self._reflect_cache[key] = torch.where(j >= n, period - j, j)
        return self._reflect_cache[key]

    @contextlib.contextmanager
    def _exact_conv(self):
        backend = self.torch.backends.cudnn
        before = backend.allow_tf32
        backend.allow_tf32 = False
        try:
            yield
        finally:
            backend.allow_tf32 = before

    def _blur(self, x, sigma: float):
        torch = self.torch
        size = int(round(sigma * 8 + 1)) | 1
        kernel = torch.from_numpy(cv2.getGaussianKernel(size, sigma, cv2.CV_32F).reshape(-1)).to(self.dev)
        r = size // 2
        h, w = x.shape
        with self._exact_conv():
            wide = self.F.conv2d(x[:, self._reflect(w, r)][None, None], kernel.view(1, 1, 1, -1))[0, 0]
            return self.F.conv2d(wide[self._reflect(h, r)][None, None], kernel.view(1, 1, -1, 1))[0, 0]

    def _taps(self, padded, margin: int, iy: int, ix: int):
        h, w = self.alpha_fill.shape
        iy, ix = max(-margin, min(margin, iy)), max(-margin, min(margin, ix))
        return padded[margin + iy:margin + iy + h, margin + ix:margin + ix + w]

    def _translate(self, padded, margin: int, dx: float, dy: float):
        (ix, fx), (iy, fy) = _quantized_shift(dx), _quantized_shift(dy)
        out = None
        for oy, wy in ((iy, 1 - fy), (iy + 1, fy)):
            for ox, wx in ((ix, 1 - fx), (ix + 1, fx)):
                if wy * wx:
                    term = self._taps(padded, margin, oy, ox) * (wy * wx)
                    out = term if out is None else out + term
        return out if out is not None else self.torch.zeros_like(self.alpha_fill)

    def _padded(self, x, reach: float):
        h, w = x.shape
        margin = int(min(abs(reach) + 2, max(h, w) + 2))
        return self.F.pad(x, (margin, margin, margin, margin)), margin

    def _reach(self, *deltas) -> float:
        return max(abs(_quantized_shift(d)[0]) for d in deltas) + 1

    def _vector(self, values):
        return self.torch.from_numpy(np.clip(np.asarray(values, np.float32), 0, 1)).to(self.dev)

    def _shadow_t(self, widths, shadow):
        dx, dy, blur, op = shadow[:4]
        padded, margin = self._padded(self.shape(widths), self._reach(dx, dy))
        s = self._translate(padded, margin, np.float32(dx), np.float32(dy))
        if blur > 0.05:
            s = self._blur(s, blur)
        return float(np.clip(op, 0, 1)) * s, self._vector(shadow[4:7])

    def _glow_t(self, widths, p):
        m = self.m
        spread, blur, op = abs(p[0]), abs(p[1]), float(np.clip(p[2], 0, 1))
        if m.layer_dist is None:
            D = (float(np.sum(widths)) if len(widths) else 0.0) + spread
            base = self._coverage_t(D, None) if D > 0 else self.alpha_fill
        else:
            base = self._coverage_t(float(np.sum(m.solid(widths))) + spread, m.layer_dist[0])
        if blur > 0.05:
            base = self._blur(base, blur)
        return op * base, self._vector(p[3:6])

    def _extrude_t(self, widths, p):
        torch = self.torch
        th, L = np.deg2rad(p[0]), max(float(p[1]), 0.0)
        n = int(np.ceil(L))
        shifts = []
        for k in range(n, 0, -1):
            d = min(float(k), L)
            shifts.append((d, np.float32(d * np.cos(th)), np.float32(d * np.sin(th))))
        padded, margin = self._padded(self.shape(widths), max((self._reach(dx, dy) for _, dx, dy in shifts), default=0))
        acc = torch.zeros_like(self.alpha_fill)
        depth = torch.zeros_like(self.alpha_fill)
        for d, dx, dy in shifts:
            sh = self._translate(padded, margin, dx, dy)
            depth = depth.masked_fill(sh >= 0.5, d / max(L, 1e-6))
            acc = torch.maximum(acc, sh)
        c0, c1 = self._vector(p[2:5]), self._vector(p[5:8])
        return acc, c0 * (1 - depth[..., None]) + c1 * depth[..., None]

    def _effect_t(self, widths, eff):
        if not isinstance(eff, dict):
            return self._shadow_t(widths, eff)
        if eff["kind"] == "glow":
            return self._glow_t(widths, eff["p"])
        if eff["kind"] == "extrude":
            return self._extrude_t(widths, eff["p"])
        raise ValueError(eff["kind"])

    def effect(self, widths, eff):
        alpha, color = self._effect_t(widths, eff)
        return alpha.cpu().numpy(), color.cpu().numpy()

    def shadow_alpha(self, widths, shadow) -> np.ndarray:
        return self._shadow_t(widths, shadow)[0].cpu().numpy()

    def _color(self, color):
        def upload(c):
            tensor = self._upload(c)
            return tensor.reshape(-1, 3).index_select(0, self.idx) if tensor.ndim == 3 else tensor
        return self._remember(self._tensors, color, upload)

    def _layer_covs(self, cum):
        m, ss = self.m, self.ss
        covs = []
        for k, D in enumerate(cum):
            sub = self.subs[k if m.layer_dist is not None else 0]
            covs.append(((D - sub + 0.5 / ss) * ss).clamp_(0, 1).mean(dim=1, keepdim=True))
        if m.layer_dist is not None:
            for k in range(len(covs) - 2, -1, -1):
                covs[k] = self.torch.maximum(covs[k], covs[k + 1])
        return covs

    def loss(self, widths, effects) -> float:
        m = self.m
        out = self.bg
        for e in effects:
            alpha, color = self._effect_t(widths, e)
            a = alpha.reshape(-1).index_select(0, self.idx)[:, None]
            if color.ndim == 3:
                color = color.reshape(-1, 3).index_select(0, self.idx)
            out = out * (1 - a) + color * a
        for cov, c in zip(self._layer_covs(self._cum(widths)), m.colors[:-1]):
            out = out * (1 - cov) + self._color(c) * cov
        out = out * (1 - self.af) + self._color(m.colors[-1]) * self.af
        r = out - self.img
        return float((r * r).mean())
