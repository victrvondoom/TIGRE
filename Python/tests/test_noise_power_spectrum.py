"""Analytic and independent-noise checks without CUDA initialization."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / "tigre" / "utilities" / "noise_power_spectrum.py"
spec = importlib.util.spec_from_file_location("tigre_nps_cpu_test", path)
nps = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = nps
spec.loader.exec_module(nps)


def test_sinusoid_has_two_equal_lobes_and_correct_physical_units():
    width, height, tone_bin = 32, 19, 7
    amplitude = 3.0
    pixel_pitch = (0.8, 0.25)
    noise = np.broadcast_to(
        amplitude * np.cos(2 * np.pi * tone_bin * np.arange(width) / width), (height, width),
    )
    fixed_signal = np.arange(height)[:, None] * np.arange(width)[None, :] + 100.0
    result = nps.paired_noise_power(fixed_signal + np.sqrt(2) * noise, fixed_signal, pixel_pitch)
    fy, fx = result.frequency_axes
    x_peak = tone_bin / (width * pixel_pitch[1])
    indices = np.argwhere(result.power > 1e-12)
    assert len(indices) == 2
    np.testing.assert_allclose(fx[indices[:, 1]], [-x_peak, x_peak])
    np.testing.assert_array_equal(fy[indices[:, 0]], [0, 0])
    np.testing.assert_allclose(result.power[tuple(indices.T)] * result.bin_volume, amplitude**2 / 4)
    assert result.integrated_variance == pytest.approx(amplitude**2 / 2)


@pytest.mark.parametrize("window", ["none", "hann"])
def test_parseval_recovers_window_normalized_variance_for_anisotropic_volume(window):
    rng = np.random.default_rng(41)
    shape = (13, 18, 21)
    spacing = (0.8, 0.5, 0.25)
    a, b = rng.normal(size=(2, *shape))
    noise = (a - b) / np.sqrt(2)
    if window == "hann":
        weights = np.hanning(shape[0])[:, None, None] * np.hanning(shape[1])[None, :, None] * np.hanning(shape[2])[None, None, :]
        center = np.sum(noise * weights) / weights.sum()
        expected = np.sum((weights * (noise - center)) ** 2) / np.sum(weights**2)
    else:
        expected = np.var(noise)
    result = nps.paired_noise_power(a, b, spacing, window=window)
    assert result.bin_volume == pytest.approx(1 / (np.prod(shape) * np.prod(spacing)))
    assert result.integrated_variance == pytest.approx(expected, rel=1e-13)
    swapped = nps.paired_noise_power(b, a, spacing, window=window)
    np.testing.assert_array_equal(result.power, swapped.power)
    np.testing.assert_allclose(result.power[tuple(n // 2 for n in shape)], 0, atol=1e-24)


def test_directional_first_difference_has_exact_frequency_gain():
    rng = np.random.default_rng(17)
    a, b = rng.normal(size=(2, 64, 64))
    spacing = (0.8, 0.25)
    control = nps.paired_noise_power(a, b, spacing)
    colored = nps.paired_noise_power(a - np.roll(a, 1, axis=1),
                                    b - np.roll(b, 1, axis=1), spacing)
    gain = 4 * np.sin(np.pi * colored.frequency_axes[1] * spacing[1]) ** 2
    np.testing.assert_allclose(colored.power, control.power * gain, rtol=1e-11, atol=1e-13)
    # A radial average would obscure that the gain is purely along x.
    np.testing.assert_allclose(colored.power[:, 32], 0, atol=1e-24)
    assert gain[56] / gain[40] == pytest.approx(5.82842712474619)


def test_white_noise_from_independent_repeats_and_common_signal_cancellation():
    rng = np.random.default_rng(26)
    shape = (16, 48, 48)
    spacing = (1.0, 0.5, 0.4)
    sigma = 2.0
    a, b = rng.normal(0, sigma, size=(2, *shape))
    ramp = 1e3 * np.linspace(0, 1, shape[-1])[None, None, :]
    result = nps.paired_noise_power(a + ramp, b + ramp, spacing)
    expected_density = sigma**2 * np.prod(spacing)
    assert result.integrated_variance == pytest.approx(sigma**2, rel=0.02)
    assert np.mean(result.power) == pytest.approx(expected_density, rel=0.02)
    clean = nps.paired_noise_power(a, b, spacing)
    np.testing.assert_allclose(result.power, clean.power, rtol=2e-10, atol=1e-12)


def test_invalid_or_misaligned_inputs_are_rejected():
    roi = np.zeros((9, 11))
    with pytest.raises(ValueError, match="identical shapes"):
        nps.paired_noise_power(roi, roi.T, [1, 1])
    with pytest.raises(ValueError, match="positive finite pitch"):
        nps.paired_noise_power(roi, roi, [1, -1])
    with pytest.raises(ValueError, match="real, finite"):
        nps.paired_noise_power(roi + np.nan, roi, [1, 1])
    with pytest.raises(ValueError, match="window"):
        nps.paired_noise_power(roi, roi, [1, 1], window="unknown")


def test_correlated_repeats_cancel_shared_noise_as_predicted():
    rng = np.random.default_rng(31)
    a, independent = rng.normal(size=(2, 32, 48, 48))
    rho = 0.75
    b = rho*a + np.sqrt(1-rho**2)*independent
    result = nps.paired_noise_power(a, b, [0.8, 0.4, 0.4])
    # This is deliberately not a valid independent repeat pair: the
    # result is about 0.25, not the true per-scan variance of one.
    assert result.integrated_variance == pytest.approx(1-rho, rel=0.025)
