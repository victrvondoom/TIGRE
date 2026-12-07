"""Validate the shared AwTV stencil without CUDA, then check one GPU update."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tigre.utilities.cuda_interface._AwminTV import AwminTV
from tigre.utilities.gpu import GpuIds


def _direction_reference(u, delta_xyz):
    u = u.astype(np.float64)
    flux = []
    for axis in range(3):
        edge = np.take(u, [0], axis=axis)
        differences = np.diff(u, axis=axis, prepend=edge)
        weights = np.exp(-(differences / delta_xyz[2 - axis]) ** 2)
        flux.append((differences, weights))
    denom = np.sqrt(sum(w * d**2 for d, w in flux)) + 1e-8
    divergence = np.zeros_like(u)
    for axis, (d, w) in enumerate(flux):
        q = w * d / denom
        divergence += q - np.take(q, list(range(1, u.shape[axis])) + [0], axis=axis)
    return divergence


@pytest.fixture(scope="module")
def stencil(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("needs a Linux C++ compiler to exercise the CUDA stencil on the CPU")
    tmp = tmp_path_factory.mktemp("awtv")
    harness = tmp / "stencil.cpp"
    library = tmp / "stencil.so"
    harness.write_text(
        '#include "awtv_direction.hpp"\n'
        'extern "C" void apply(const float* in, float* out, long nz, long ny, long nx,\n'
        '                      long first, long last, const float* delta) {\n'
        '    for (long z = 0; z < nz; ++z)\n'
        '        for (long y = 0; y < ny; ++y)\n'
        '            for (long x = 0; x < nx; ++x)\n'
        '                out[(z * ny + y) * nx + x] = tigre_awtv::direction_at(\n'
        '                    in, z, y, x, first, last, ny, nx, {delta[0], delta[1], delta[2]});\n'
        '}\n'
    )
    include = Path(__file__).resolve().parents[2] / "Common" / "CUDA"
    subprocess.run([compiler, "-std=c++14", "-O2", "-shared", "-fPIC",
                    "-I", str(include), str(harness), "-o", str(library)], check=True)
    fn = ctypes.CDLL(str(library)).apply
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [array, array, *([ctypes.c_long] * 5), array]
    fn.restype = None

    def direction(img, delta, first=0, last=None):
        img = np.ascontiguousarray(img, dtype=np.float32)
        out = np.empty_like(img)
        fn(img, out, *img.shape, first, img.shape[0] if last is None else last,
           np.asarray(delta, dtype=np.float32))
        return out

    return direction


@pytest.fixture
def phantom():
    z, y, x = np.indices((5, 7, 11))
    # Unequal steps in different axes plus sub-threshold changes within each slab.
    return (0.001 * (x + z) + 0.005 * (x > 5)
            + 0.012 * (y > 2) + 0.018 * (z > 1)).astype(np.float32)


def test_native_stencil_anisotropy_and_halo(stencil, phantom):
    delta = (0.003, 0.009, 0.021)
    expected = _direction_reference(phantom, delta)
    direction = stencil(phantom, delta)
    np.testing.assert_allclose(direction, expected, atol=6e-7, rtol=1e-5)
    assert np.max(np.abs(direction - stencil(phantom, delta[::-1]))) > 0.25

    # Swap the physical x/z image axes and the associated scales together.
    swapped = stencil(phantom.transpose(2, 1, 0), delta[::-1]).transpose(2, 1, 0)
    np.testing.assert_allclose(swapped, direction, atol=6e-7, rtol=1e-5)

    # No phantom signal should leak from invalid slots outside the true image.
    pad = np.pad(phantom, ((1, 1), (0, 0), (0, 0)), constant_values=123)
    np.testing.assert_array_equal(stencil(pad, delta, 1, 6)[1:-1], direction)


@pytest.mark.gpu
def test_gpu_awtv_step_and_scalar_compatibility(phantom):
    delta = (0.003, 0.009, 0.021)
    direction = _direction_reference(phantom, delta)
    alpha = 0.012
    expected = phantom - alpha * direction / np.sqrt((direction**2).sum() + 1e-7)
    ids = GpuIds()
    ids.devices = [0]

    got = AwminTV(phantom.copy(), alpha, 1, delta, gpuids=ids)
    np.testing.assert_allclose(got, expected, atol=3e-7, rtol=4e-5)

    scalar = AwminTV(phantom.copy(), alpha, 3, -0.005, gpuids=ids)
    vector = AwminTV(phantom.copy(), alpha, 3, (0.005, -0.005, 0.005), gpuids=ids)
    np.testing.assert_array_equal(vector, scalar)
