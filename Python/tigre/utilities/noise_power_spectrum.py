"""Two-sided spatial noise-power spectra from paired reconstructed CT ROIs."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoisePowerSpectrum:
    """Axis-ordered frequencies (cycles/mm), power density and its integral."""

    frequency_axes: tuple[np.ndarray, ...]
    power: np.ndarray
    bin_volume: float
    integrated_variance: float


def _real_image(image):
    array = np.asarray(image)
    if (
        array.ndim not in (2, 3)
        or min(array.shape) < 4
        or array.dtype.kind not in "fiu"
        or not np.all(np.isfinite(array))
    ):
        raise ValueError("each ROI must be real, finite, 2-D or 3-D, with at least four samples per axis")
    return array


def paired_noise_power(image_a, image_b, voxel_size_mm, *, window="none"):
    """Estimate the full directional NPS from two registered repeat scans.

    Use independent, equal-noise acquisitions of the same phantom ROI.
    Arrays must have identical shapes, with voxel_size_mm in NumPy axis
    order (z, y, x in 3-D). For a 2-D image, the scale uses pixel area, not
    slice thickness. The power is two-sided with zero frequency at the
    center and units of input intensity squared times mm**image.ndim.

    The pair difference is divided by sqrt(2). The "none" window removes
    the arithmetic mean; "hann" removes the window-weighted mean, then
    applies a separable symmetric Hann taper. The integral is the
    measured ROI variance (taper-weighted for Hann), not an unbiased
    estimator of population variance. This follows the Fourier NPS
    convention described in AAPM Task Group 233.
    """
    a, b = _real_image(image_a), _real_image(image_b)
    if a.shape != b.shape:
        raise ValueError("the paired ROIs must have identical shapes")
    raw_spacing = np.asarray(voxel_size_mm)
    if raw_spacing.shape != (a.ndim,) or raw_spacing.dtype.kind not in "fiu":
        raise ValueError("voxel_size_mm must give one positive finite pitch per image axis")
    spacing = raw_spacing.astype(np.float64, copy=False)
    if np.any(spacing <= 0) or not np.all(np.isfinite(spacing)):
        raise ValueError("voxel_size_mm must give one positive finite pitch per image axis")
    if not isinstance(window, str) or window not in ("none", "hann"):
        raise ValueError("window must be 'none' or 'hann'")

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        volumes = np.prod(spacing) * np.array([1.0, float(a.size)])
        if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0):
            raise ValueError("voxel_size_mm yields an unrepresentable physical volume")

        # Force floating subtraction before operating on integer-valued ROIs.
        noise = np.subtract(a, b, dtype=np.float64)
        noise /= np.sqrt(2)
        if window == "hann":
            weights = np.ones(a.shape, dtype=np.float64)
            for axis, length in enumerate(a.shape):
                shape = [1] * a.ndim
                shape[axis] = length
                weights *= np.hanning(length).reshape(shape)
            flat = weights.ravel()
            energy = float(np.dot(flat, flat))
            noise -= np.dot(noise.ravel(), flat) / flat.sum()
            noise *= weights
        else:
            energy = float(a.size)
            noise -= noise.mean()

        scale = volumes[0] / energy
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("the spectrum normalization is not representable")
        # Fold the physical normalization into the amplitude before squaring.
        spectrum = np.fft.fftn(noise)
        power = np.square(np.abs(spectrum) * np.sqrt(scale))
        power = np.fft.fftshift(power)
        bin_volume = float(1 / volumes[1])
        integrated = float(power.sum() * bin_volume)
        if not np.isfinite(bin_volume) or bin_volume <= 0 or not np.isfinite(integrated):
            raise ValueError("the frequency grid or integrated noise variance is not representable")
        frequencies = tuple(
            np.fft.fftshift(np.fft.fftfreq(n, d=h))
            for n, h in zip(a.shape, spacing, strict=True)
        )
        if any(not np.all(np.isfinite(f)) for f in frequencies):
            raise ValueError("the frequency grid is not representable")

    return NoisePowerSpectrum(frequencies, power, bin_volume, integrated)
