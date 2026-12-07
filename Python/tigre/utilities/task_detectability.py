"""Fourier model observers for a known reconstructed-image detection task."""

from typing import NamedTuple

import numpy as np


class TaskDetectability(NamedTuple):
    """Dimensionless d-prime for the prewhitening and matched-filter observers."""

    prewhitening: float
    nonprewhitening: float


def task_detectability(task, noise_power, voxel_size_mm):
    """Compare prewhitening and nonprewhitening observer d-prime.

    Parameters
    ----------
    task : array_like
        Real 2-D or 3-D expected signal-present minus signal-absent
        reconstructed image, in the same intensity units as the NPS input.
        The task is already blurred by the reconstruction, if applicable.
    noise_power : array_like
        Two-sided, FFT-shifted noise power density on the exact task grid,
        with units intensity squared times mm**task.ndim. Use an averaged or
        otherwise well-estimated spectrum, not an individual periodogram.
        Non-DC bins must be positive and inversion symmetric.
    voxel_size_mm : array_like
        Positive sample pitches in array axis order (z, y, x in 3-D).

    Returns
    -------
    TaskDetectability
        Prewhitening and nonprewhitening matched-filter d-prime, ignoring
        the DC bin in both cases. Both values are zero for a constant task.

    Notes
    -----
    Both observers model additive, equal-covariance, stationary noise with
    circular ROI boundaries, and a known location and signal. The
    prewhitening observer is ideal for Gaussian noise under that model.
    See Gang et al. (2014), doi:10.1118/1.4883816. This is not a scanner
    qualification or a prediction of human-reader performance.
    """
    task, power, pitch = map(np.asarray, (task, noise_power, voxel_size_mm))
    if (
        task.ndim not in (2, 3)
        or min(task.shape) < 2
        or task.dtype.kind not in "fiu"
        or not np.all(np.isfinite(task))
    ):
        raise ValueError("task must be a finite real 2-D or 3-D array")
    if (
        power.shape != task.shape
        or power.dtype.kind not in "fiu"
        or not np.all(np.isfinite(power))
        or np.any(power < 0)
    ):
        raise ValueError("noise_power must be a finite nonnegative real array on the task grid")
    if (
        pitch.shape != (task.ndim,)
        or pitch.dtype.kind not in "fiu"
        or not np.all(np.isfinite(pitch))
        or np.any(pitch <= 0)
    ):
        raise ValueError("voxel_size_mm must give one positive finite pitch per axis")

    power = np.fft.ifftshift(power.astype(np.float64, copy=False))
    origin = (0,) * task.ndim
    # The DC bin is deliberately excluded (paired NPS typically removes it).
    # Set a temporary positive value so division never uses the supplied DC.
    power[origin] = 1
    if np.any(power <= 0):
        raise ValueError("noise_power must be positive away from DC")
    partner = np.ix_(*[(-np.arange(n)) % n for n in task.shape])
    reverse_power = power[partner]
    if np.any(np.abs(power - reverse_power) > 1e-6 * np.minimum(power, reverse_power)):
        raise ValueError("noise_power must be inversion symmetric on the FFT grid")

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        sample_volume = np.prod(pitch, dtype=np.float64)
        if not np.isfinite(sample_volume) or sample_volume <= 0:
            raise ValueError("voxel_size_mm yields an unrepresentable sample volume")
        # Normalize to covariance eigenvalues, and ignore DC before arithmetic.
        power[origin] = sample_volume
        sigma = np.sqrt(power / sample_volume).ravel()
        if np.any(sigma <= 0) or not np.all(np.isfinite(sigma)):
            raise ValueError("noise covariance is not representable")
        if np.all(task == task.flat[0]):
            return TaskDetectability(0.0, 0.0)
        amplitude = np.abs(np.fft.fftn(task.astype(np.float64), norm="ortho")).ravel()
        amplitude[0] = 0
        # Scale the template before taking the NPW norm to avoid squaring its energy.
        energy_root = np.linalg.norm(amplitude)
        pw = np.linalg.norm(amplitude / sigma)
        npw = energy_root / np.linalg.norm((amplitude / energy_root) * sigma)
    if not (np.isfinite(pw) and np.isfinite(npw) and pw > 0 and npw > 0):
        raise ValueError("task detectability is not representable")
    return TaskDetectability(float(pw), float(npw))
