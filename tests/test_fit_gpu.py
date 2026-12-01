# SPDX-License-Identifier: MIT
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from telopscope import fit as fit_module
from telopscope import fit_gpu
from telopscope.layers import decompose_candidates

ENV = fit_gpu.ENV
REL_TOL = 1e-5
EFFECTS = {
    "none": None,
    "glow": {"kind": "glow", "p": [5.0, 6.0, 0.7, 0.3, 0.6, 0.9]},
    "extrude": {"kind": "extrude", "p": [38.0, 12.5, 0.1, 0.2, 0.3, 0.8, 0.7, 0.6]},
    "shadow": [4.3, -3.7, 2.5, 0.6, 0.1, 0.1, 0.1],
}


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(f"_sibling_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cuda_or_skip() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA が使えない")


def _pictures() -> dict[str, np.ndarray]:
    stripe = np.clip(_sibling("test_effects").three_layers_stripe(), 0, 255).astype(np.uint8)
    shifted, _ = _sibling("test_strata")._shift3()
    return {"flat": stripe, "shifted": shifted}


def _models(monkeypatch: pytest.MonkeyPatch, picture: np.ndarray):
    dec = decompose_candidates(picture, top=1)[0]
    monkeypatch.setenv(ENV, "0")
    numpy_model = fit_module.Model(picture, dec)
    assert numpy_model._core() is None
    monkeypatch.delenv(ENV)
    gpu_model = fit_module.Model(picture, dec)
    assert gpu_model._core() is not None
    return numpy_model, gpu_model


def _width_sets(m) -> list[np.ndarray]:
    free = np.asarray([m.init_widths()[k] for k in m.free_layers], np.float64)
    return [m.full_widths(free * s) for s in np.linspace(0.4, 2.2, 10)]


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


@pytest.mark.parametrize("wide", [False, True], ids=["tight", "wide"])
@pytest.mark.parametrize("effect", list(EFFECTS), ids=list(EFFECTS))
@pytest.mark.parametrize("picture", ["flat", "shifted"])
def test_gpu_loss_matches_numpy_loss(monkeypatch: pytest.MonkeyPatch, picture: str, effect: str, wide: bool) -> None:
    _cuda_or_skip()
    numpy_model, gpu_model = _models(monkeypatch, _pictures()[picture])
    if wide:
        roi_wide = ndi.binary_dilation(numpy_model.dec.labels >= 0, iterations=30)
        numpy_model.use(True, roi_wide)
        gpu_model.use(True, roi_wide)
    worst = max(_rel(numpy_model.loss(w, EFFECTS[effect]), gpu_model.loss(w, EFFECTS[effect])) for w in _width_sets(numpy_model))
    assert worst <= REL_TOL, worst


@pytest.mark.parametrize("picture", ["flat", "shifted"])
def test_gpu_coverage_and_effects_match_numpy(monkeypatch: pytest.MonkeyPatch, picture: str) -> None:
    _cuda_or_skip()
    numpy_model, gpu_model = _models(monkeypatch, _pictures()[picture])
    widths = _width_sets(numpy_model)[4]
    assert np.allclose(numpy_model.coverage(7.3), gpu_model.coverage(7.3), atol=1e-6)
    for effect in ("glow", "extrude", "shadow"):
        want_alpha, want_color = numpy_model.effect(widths, EFFECTS[effect])
        got_alpha, got_color = gpu_model.effect(widths, EFFECTS[effect])
        assert np.allclose(want_alpha, got_alpha, atol=1e-5), effect
        assert np.allclose(want_color, got_color, atol=1e-5), effect
    want_alpha, want_outer = numpy_model.shadow_alpha(widths, EFFECTS["shadow"])
    got_alpha, got_outer = gpu_model.shadow_alpha(widths, EFFECTS["shadow"])
    assert np.allclose(want_alpha, got_alpha, atol=1e-5) and np.allclose(want_outer, got_outer, atol=1e-6)


@pytest.fixture
def fake_cuda_torch():
    import sys
    from types import SimpleNamespace

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    fake = SimpleNamespace(float32="float32", cuda=SimpleNamespace(is_available=lambda: True), ones=broken, zeros=broken, from_numpy=broken,
                           nn=SimpleNamespace(functional=SimpleNamespace(conv2d=broken, avg_pool2d=broken)))
    fit_gpu._gpu_torch.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(ENV, raising=False)
        patch.setitem(sys.modules, "torch", fake)
        yield
    fit_gpu._gpu_torch.cache_clear()


def test_the_numpy_path_is_chosen_when_the_startup_check_on_cuda_fails(fake_cuda_torch) -> None:
    assert fit_gpu.make_core(None, fit_module.SS) is None


def test_the_numpy_path_is_kept_when_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    picture = _pictures()["flat"]
    dec = decompose_candidates(picture, top=1)[0]
    monkeypatch.setenv(ENV, "0")
    model = fit_module.Model(picture, dec)
    assert model._core() is None
    assert model.loss(model.init_widths()) > 0
