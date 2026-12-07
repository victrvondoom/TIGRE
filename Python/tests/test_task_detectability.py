"""CPU checks for discrete task-based detection and physical NPS scaling."""

import numpy as np
import pytest

from tigre.utilities.task_detectability import task_detectability


@pytest.mark.parametrize("shape, pitch", [((5, 6), (0.4, 0.7)), ((4, 5, 6), (2, 0.7, 0.4))])
def test_white_noise_equals_spatial_signal_energy(shape, pitch):
    task = np.arange(np.prod(shape)).reshape(shape) % 5
    nps = np.full(shape, 1.7**2 * np.prod(pitch))
    center = tuple(n // 2 for n in shape)
    nps[center] = 0
    expected = np.linalg.norm(task - task.mean()) / 1.7
    assert task_detectability(task + 19, nps, pitch) == pytest.approx((expected, expected))
    assert task_detectability(np.ones(shape), nps, pitch) == (0, 0)


def test_colored_noise_matches_spatial_covariance():
    shape = (5, 6)
    pitch = (0.32, 0.71)
    # Independent construction of a circular x-only filter as a dense operator.
    rng = np.random.default_rng(120)
    task = rng.normal(size=shape)
    signal = (task - task.mean()).ravel()
    basis = np.eye(task.size).reshape((-1, *shape))
    a = (basis + 0.5 * np.roll(basis, 1, axis=2)).reshape((task.size, -1)).T
    cov = a @ a.T
    var = 1.25 + np.cos(2 * np.pi * np.fft.fftshift(np.fft.fftfreq(shape[1])))
    nps = np.broadcast_to(np.prod(pitch) * var, shape)
    pw = np.sqrt(signal @ np.linalg.solve(cov, signal))
    npw = (signal @ signal) / np.sqrt(signal @ cov @ signal)
    assert pw > npw
    assert task_detectability(task, nps, pitch) == pytest.approx((pw, npw))
    assert task_detectability(task.T, nps.T, pitch[::-1]) == pytest.approx((pw, npw))
    assert task_detectability(2 * task, 4 * nps, pitch) == pytest.approx((pw, npw))


def test_direction_changes_detectability_at_nyquist():
    pitch = (0.5, 0.5)
    nyquist = 0.125 * (-1.0) ** np.arange(24)
    task_x = np.broadcast_to(nyquist[None, :], (24, 24))
    task_y = task_x.T
    var = 1.25 + np.cos(2 * np.pi * np.fft.fftshift(np.fft.fftfreq(24)))
    nps = 0.25 * np.broadcast_to(var, (24, 24))
    assert task_detectability(task_x, nps, pitch) == pytest.approx((6, 6))
    assert task_detectability(task_y, nps, pitch) == pytest.approx((2, 2))
    assert task_detectability(task_x + task_y, nps, pitch) == pytest.approx(
        (np.sqrt(40), 18 / np.sqrt(22.5))
    )


@pytest.mark.parametrize(
    "defect, message",
    [
        ("shape", "task grid"),
        ("negative", "nonnegative"),
        ("nan", "nonnegative"),
        ("zero", "positive away from DC"),
        ("asymmetry", "inversion symmetric"),
        ("pitch", "pitch per axis"),
        ("task", "finite real"),
    ],
)
def test_rejects_not_a_physical_grid(defect, message):
    task = np.zeros((5, 6))
    nps = np.ones(task.shape)
    pitch = (0.5, 0.5)
    if defect == "shape":
        nps = nps.T
    elif defect == "negative":
        nps[1, 1] = -1
    elif defect == "nan":
        nps[1, 1] = np.nan
    elif defect == "zero":
        nps[1, 1] = 0
    elif defect == "asymmetry":
        nps[1, 1] = 2
    elif defect == "pitch":
        pitch = (0.5, 0)
    else:
        task = task.astype(complex)
    with pytest.raises(ValueError, match=message):
        task_detectability(task, nps, pitch)
