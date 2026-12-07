"""Input handling shared by adaptive-TV algorithms and their CUDA wrapper."""

import numpy as np


def normalize_delta(delta):
    """Return finite, nonzero float32 scales in physical (x, y, z) order."""
    values = np.asarray(delta)
    if values.dtype.kind not in "fiu" or (values.size != 1 and values.shape != (3,)):
        raise ValueError("delta must be a real scalar or a (dx, dy, dz) vector")
    # The kernel uses float32: test after conversion to catch overflow/underflow.
    with np.errstate(over="ignore", under="ignore"):
        values = values.astype(np.float32).reshape(-1)
    if not np.all(np.isfinite(values)) or np.any(values == 0):
        raise ValueError("delta must be finite and nonzero in single precision")
    if values.size == 1:
        return (values[0],) * 3
    return tuple(values)
