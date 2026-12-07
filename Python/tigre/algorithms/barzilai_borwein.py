import operator

import numpy as np

from tigre.utilities.Atb import Atb
from tigre.utilities.Ax import Ax


def _dot(x, y):
    return float(np.einsum("i,i->", x.ravel(), y.ravel(), dtype=np.float64))


def barzilai_borwein(proj, geo, angles, niter, *, gpuids=None, computel2=False):
    """Reconstruct by the first Barzilai–Borwein least-squares step (BB1).

    Start from zero and minimize half the squared projection residual. The
    first step minimizes along the backprojected residual using one extra
    forward projection; subsequent iterations use one Ax and one Atb each.
    When no history is requested, the last Ax is skipped.
    Their step is the squared image displacement divided by the squared
    change in its projections. For an exact adjoint this is the BB1 quotient
    from Barzilai and Borwein (1988), doi:10.1093/imanum/8.1.141.

    Inputs follow the usual TIGRE conventions: NumPy float32 projections,
    geometry, angles in radians, and a maximum number of iterations. If
    computel2 is true, return (image, residual_history), with one residual
    norm per completed update.

    TIGRE's "matched" backprojector approximates the adjoint, so this method
    does not promise convergence or a monotone residual. Use early stopping
    for noisy data; no nonnegativity or TV is imposed.
    """
    niter = operator.index(niter)
    if niter < 0:
        raise ValueError("niter must be nonnegative")
    if not isinstance(proj, np.ndarray) or proj.dtype != np.float32:
        raise TypeError("proj must be a NumPy float32 array")

    image = np.zeros(tuple(geo.nVoxel), dtype=np.float32)
    residual = proj  # Ax(0) = 0.
    history = []
    step = None

    for iteration in range(niter):
        direction = Atb(residual, geo, angles, "matched", gpuids=gpuids)
        if step is None:
            projected = Ax(direction, geo, angles, "Siddon", gpuids=gpuids)
            descent = _dot(residual, projected)
            curvature = _dot(projected, projected)
            if not np.isfinite(descent) or not np.isfinite(curvature):
                raise FloatingPointError("Non-finite first-step data in Barzilai–Borwein")
            if descent <= 0 or curvature <= 0:
                break  # No positive least-squares step along this direction.
            step = initial_step = descent / curvature
            del projected

        updated = image + step * direction
        del direction
        displacement = updated - image
        distance2 = _dot(displacement, displacement)
        del displacement
        if distance2 == 0:
            break
        if not np.isfinite(distance2):
            raise FloatingPointError("Non-finite image update in Barzilai–Borwein")

        if iteration == niter - 1 and not computel2:
            return updated

        next_residual = proj - Ax(updated, geo, angles, "Siddon", gpuids=gpuids)
        change = residual - next_residual
        change2 = _dot(change, change)
        del change
        if not np.isfinite(change2):
            raise FloatingPointError("Non-finite projection change in Barzilai–Borwein")

        step = distance2 / change2 if change2 > 0 else initial_step
        image, residual = updated, next_residual
        if computel2:
            history.append(np.sqrt(_dot(residual, residual)))

    if computel2:
        return image, np.asarray(history, dtype=np.float64).reshape(1, -1)
    return image
