"""CPU-only spatial-frequency analysis of a supplied planar CT edge.

See AAPM Task Group 233, Performance Evaluation of Computed Tomography
Systems, for the ESF/LSF/MTF measurement convention.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EdgeMTF:
    """Frequencies in cycles/mm, normalized amplitudes, and in-band crossings."""

    frequencies: np.ndarray
    modulation: np.ndarray
    nyquist: float
    mtf50: float | None
    mtf10: float | None


def _positive_length(value, name):
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a positive finite scalar")
    scalar = float(array)
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return scalar


def _first_downcrossing(frequencies, modulation, target):
    crossings = np.flatnonzero((modulation[:-1] > target) & (modulation[1:] <= target))
    if crossings.size == 0:
        return None
    i = crossings[0]
    x0, x1 = frequencies[i : i + 2]
    y0, y1 = modulation[i : i + 2]
    return float(x0 + (x1 - x0) * (y0 - target) / (y0 - y1))


def edge_mtf(edge_response, spacing_mm, *, native_nyquist=None):
    """Measure MTF from uniformly spaced edge-spread samples.

    Supply a single edge with both plateaus inside the sampled profile.
    The first difference estimates the line-spread function. The result
    corrects its finite-interval sinc response, not detector or voxel
    aperture, motion, binning, or aliasing. Padding interpolates the
    transform; it does not extend the frequency band.

    native_nyquist is an optional stricter limit in cycles/mm. The first
    downward crossings of 0.50 and 0.10 are None if not in the measured band.
    An edge that falls instead of rises produces the same magnitude.
    """
    spacing = _positive_length(spacing_mm, "spacing_mm")
    nyquist = 0.5 / spacing
    if not np.isfinite(nyquist):
        raise ValueError("spacing_mm is too small to express the Nyquist limit")
    if native_nyquist is not None:
        nyquist = min(nyquist, _positive_length(native_nyquist, "native_nyquist"))
    values = np.asarray(edge_response)
    if values.ndim != 1 or values.size < 8 or values.dtype.kind not in "fiu":
        raise ValueError("edge_response must contain at least eight real samples")
    values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("edge_response must be finite")

    # Normalize before differencing to avoid overflow for alternate units.
    scale = np.max(np.abs(values))
    if scale == 0:
        raise ValueError("edge_response must have nonzero end-to-end contrast")
    values = values / scale
    delta = np.diff(values)
    contrast = abs(values[-1] - values[0])
    if contrast <= 32 * np.finfo(np.float64).eps:
        raise ValueError("edge_response must have nonzero end-to-end contrast")

    nfft = 1 << (4 * delta.size - 1).bit_length()
    frequencies = np.fft.rfftfreq(nfft, d=spacing)
    inside = frequencies <= nyquist
    frequencies = frequencies[inside]
    spectrum = np.abs(np.fft.rfft(delta, n=nfft))[inside]
    modulation = spectrum / spectrum[0] / np.sinc(frequencies * spacing)
    return EdgeMTF(
        frequencies, modulation, nyquist,
        _first_downcrossing(frequencies, modulation, 0.50),
        _first_downcrossing(frequencies, modulation, 0.10),
    )


def planar_edge_mtf(image, voxel_size_mm, normal, edge_center, *,
                    bin_width_mm, half_width_mm):
    """Measure a known planar edge in a small 2-D or 3-D image ROI.

    All vectors use NumPy axis order (z, y, x) in 3-D. The normal is in
    physical coordinates; edge_center is a point on the edge in zero-based
    voxel coordinates, possibly fractional. Samples are averaged in
    bins of signed physical distance. The ROI should contain a single
    straight edge and extend far enough to sample both plateaus.

    Empty distance bins are rejected, not interpolated. For a grid-aligned
    edge, bin_width_mm generally must be at least the spacing along its
    normal. The directional native Nyquist limit is the intersection of
    the frequency ray f*normal with the voxel grid's Nyquist box.
    """
    voxels = np.asarray(image)
    if (voxels.ndim not in (2, 3) or voxels.dtype.kind not in "fiu"
            or not voxels.size or not np.all(np.isfinite(voxels))):
        raise ValueError("image must be a finite real 2-D or 3-D ROI")

    def real_vector(value, name):
        vector = np.asarray(value)
        if (vector.shape != (voxels.ndim,) or vector.dtype.kind not in "fiu"
                or not np.all(np.isfinite(vector))):
            raise ValueError(f"{name} must contain one finite real value per image axis")
        return vector.astype(np.float64, copy=False)

    spacing = real_vector(voxel_size_mm, "voxel_size_mm")
    direction = real_vector(normal, "normal")
    center = real_vector(edge_center, "edge_center")
    norm = np.linalg.norm(direction)
    if np.any(spacing <= 0) or not np.isfinite(norm) or norm == 0:
        raise ValueError("voxel spacings must be positive and the normal nonzero")
    if np.any(center < 0) or np.any(center > np.asarray(voxels.shape) - 1):
        raise ValueError("edge_center must lie inside the ROI")
    direction = direction / norm
    normal_steps = np.abs(direction) * spacing
    nyquist = 0.5 / np.max(normal_steps)

    width = _positive_length(bin_width_mm, "bin_width_mm")
    radius = _positive_length(half_width_mm, "half_width_mm")
    total_half = radius / width
    if not 4 <= total_half <= voxels.size / 2:
        raise ValueError("requested widths must allow at least nine occupied bins")
    half = int(np.floor(total_half))
    count = 2 * half + 1
    distance = np.zeros(voxels.shape, dtype=np.float64)
    for axis, n in enumerate(voxels.shape):
        shape = [1] * voxels.ndim
        shape[axis] = n
        offset = (np.arange(n) - center[axis]) * (spacing[axis] * direction[axis])
        distance += offset.reshape(shape)
    # Reject extreme distances before converting them to integer bin indices.
    mask = np.abs(distance) < (half + 0.5) * width
    bin_index = np.floor(distance[mask] / width + 0.5).astype(np.intp) + half
    # A floating-point division can land exactly on the last edge.
    valid = (bin_index >= 0) & (bin_index < count)
    bin_index = bin_index[valid]
    counts = np.bincount(bin_index, minlength=count)
    if np.any(counts == 0):
        raise ValueError("empty edge bins: increase bin_width_mm or adjust the ROI")
    samples = voxels[mask][valid].astype(np.float64)
    scale = np.max(np.abs(samples))
    if scale == 0:
        raise ValueError("edge_response must have nonzero end-to-end contrast")
    profile = np.bincount(bin_index, weights=samples / scale, minlength=count) / counts
    return edge_mtf(profile, width, native_nyquist=nyquist)
