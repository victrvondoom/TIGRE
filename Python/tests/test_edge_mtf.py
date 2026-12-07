"""Analytic spatial-frequency checks; no CUDA initialization is needed."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import erf

path = Path(__file__).resolve().parents[1] / "tigre" / "utilities" / "edge_mtf.py"
spec = importlib.util.spec_from_file_location("tigre_edge_mtf_cpu_test", path)
edge = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = edge
spec.loader.exec_module(edge)


def _gaussian_edge(x, sigma):
    return 0.5 * (1 + erf(x / (np.sqrt(2) * sigma)))


def _crossing(sigma, level):
    return np.sqrt(-np.log(level) / 2) / (np.pi * sigma)


@pytest.mark.parametrize("sign", [1, -1])
def test_gaussian_matches_continuous_mtf(sign):
    sigma = 0.22
    h = 0.08
    x = np.arange(-64, 65) * h
    result = edge.edge_mtf(37 + sign * 1100 * _gaussian_edge(x, sigma), h)
    expected = np.exp(-2 * (np.pi * sigma * result.frequencies) ** 2)
    np.testing.assert_allclose(result.modulation, expected, atol=1e-10, rtol=1e-9)
    assert result.modulation[0] == 1.0
    assert result.mtf50 == pytest.approx(_crossing(sigma, 0.5), rel=0.002)
    assert result.mtf10 == pytest.approx(_crossing(sigma, 0.1), rel=0.002)


def test_oversampling_does_not_make_a_crossing_visible_past_native_nyquist():
    x = np.arange(-70, 71) * 0.04
    result = edge.edge_mtf(_gaussian_edge(x, 0.22), 0.04, native_nyquist=1.0)
    assert result.nyquist == 1.0
    assert result.frequencies[-1] <= result.nyquist
    assert result.mtf50 is not None
    assert result.mtf10 is None


def test_oblique_physical_edge_on_nonsquare_grid_and_transposed_axes():
    shape = (141, 185)
    spacing = np.array([0.20, 0.35])
    normal = np.array([5.0, 12.0]) / 13.0
    center = np.array([70.0, 92.0])
    y, x = np.ogrid[:shape[0], :shape[1]]
    positions = (y - center[0]) * spacing[0] * normal[0] + (x - center[1]) * spacing[1] * normal[1]
    image = _gaussian_edge(positions, 0.24)
    params = dict(bin_width_mm=0.04, half_width_mm=3.0)
    result = edge.planar_edge_mtf(image, spacing, normal, center, **params)
    transposed = edge.planar_edge_mtf(image.T, spacing[::-1], normal[::-1], center[::-1], **params)
    assert result.nyquist == pytest.approx(0.5 / np.max(spacing * normal))
    assert result.mtf50 == pytest.approx(_crossing(0.24, 0.5), rel=0.02)
    assert result.mtf10 == pytest.approx(_crossing(0.24, 0.1), rel=0.02)
    np.testing.assert_allclose(transposed.modulation, result.modulation, atol=1e-12)


def test_three_dimensional_thick_slices_limit_through_plane_frequencies():
    spacing = [0.8, 0.25, 0.25]
    z = (np.arange(17) - 8) * spacing[0]
    volume = np.broadcast_to(_gaussian_edge(z, 0.22)[:, None, None], (17, 9, 11))
    result = edge.planar_edge_mtf(volume, spacing, [1, 0, 0], [8, 4, 5],
                                  bin_width_mm=0.8, half_width_mm=4.0)
    assert result.nyquist == 0.625
    assert result.frequencies[-1] == result.nyquist


def test_undersampled_edge_is_phase_sensitive_even_inside_the_guarded_band():
    h = 0.8
    grid = np.arange(-12, 13) * h
    aligned = edge.edge_mtf(_gaussian_edge(grid, 0.22), h)
    shifted = edge.edge_mtf(_gaussian_edge(grid + h / 2, 0.22), h)
    # Same optical blur; different sample phase. A native Nyquist cap
    # cannot undo aliasing that happened before the first difference.
    assert aligned.frequencies[-1] == shifted.frequencies[-1] == 0.625
    assert aligned.modulation[-1] < 0.01
    assert shifted.modulation[-1] > 0.9


def test_rejects_flat_edges_and_empty_bins():
    with pytest.raises(ValueError, match="nonzero"):
        edge.edge_mtf(np.ones(30), 1.0)
    y = np.broadcast_to(np.arange(31)[:, None], (31, 9))
    with pytest.raises(ValueError, match="empty edge bins"):
        edge.planar_edge_mtf(y, [1, 1], [1, 0], [15, 4],
                             bin_width_mm=0.1, half_width_mm=2.0)
