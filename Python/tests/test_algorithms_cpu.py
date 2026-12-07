"""Algorithm logic on the CPU, with Ax/Atb replaced by a small dense matrix.

TIGRE's projectors need a GPU, but the algorithms around them are plain NumPy.
Replacing the projectors by an explicit matrix A (and its exact transpose) lets
these tests compare the algorithms with direct linear-algebra solutions.
"""
import numpy as np
import pytest

import tigre
import tigre.algorithms as algs
from tigre.algorithms import iterative_recon_alg as base_mod
from tigre.algorithms import krylov_subspace_algorithms as krylov_mod

N_VOXEL = np.array([2, 3, 3])
N_DET = np.array([2, 3])
N_ANGLES = 5


@pytest.fixture
def problem(monkeypatch):
    rng = np.random.default_rng(1)
    n = int(np.prod(N_VOXEL))
    m = N_ANGLES * int(np.prod(N_DET))
    A = rng.random((m, n)) + np.eye(m, n)  # well conditioned, m > n

    def Ax(img, geo, angles, projection_type="Siddon", **kwargs):
        out = A @ np.asarray(img, dtype=np.float64).ravel()
        return out.reshape(len(angles), *N_DET).astype(np.float32)

    def Atb(proj, geo, angles, backprojection_type="FDK", **kwargs):
        out = A.T @ np.asarray(proj, dtype=np.float64).ravel()
        return out.reshape(N_VOXEL).astype(np.float32)

    for mod in (base_mod, krylov_mod):
        monkeypatch.setattr(mod, "Ax", Ax)
        monkeypatch.setattr(mod, "Atb", Atb)
    monkeypatch.setattr(tigre, "Ax", Ax)
    monkeypatch.setattr(tigre, "Atb", Atb)

    geo = tigre.geometry(mode="cone", nVoxel=N_VOXEL.copy(), default=True)
    geo.nDetector = N_DET.copy()
    geo.dDetector = np.array([1.0, 1.0])
    geo.sDetector = geo.nDetector * geo.dDetector
    angles = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False).astype(np.float32)
    x_true = rng.random(n)
    b = A @ x_true
    proj = b.reshape(N_ANGLES, *N_DET).astype(np.float32)
    return A, geo, angles, proj, x_true


def tikhonov(A, b, lmbda):
    n = A.shape[1]
    return np.linalg.solve(A.T @ A + lmbda**2 * np.eye(n), A.T @ b)


def test_lsmr_default_is_undamped_least_squares(problem):
    A, geo, angles, proj, x_true = problem
    x = algs.lsmr(proj, geo, angles, A.shape[1], verbose=False)
    np.testing.assert_allclose(x.ravel(), x_true, rtol=1e-3, atol=1e-3)


def test_lsmr_lambda_sets_damping(problem):
    A, geo, angles, proj, _ = problem
    alg = krylov_mod.LSMR(proj, geo, angles, 2, lmbda=3.0, verbose=False)
    assert alg.lmbda == 3.0
    assert krylov_mod.LSMR(proj, geo, angles, 2, verbose=False).lmbda == 0


def test_hybrid_lsqr_given_lambda_is_tikhonov(problem):
    A, geo, angles, proj, _ = problem
    x = algs.hybrid_lsqr(proj, geo, angles, A.shape[1], lmbda=2.0, verbose=False)
    np.testing.assert_allclose(x.ravel(), tikhonov(A, proj.ravel().astype(float), 2.0), rtol=1e-3, atol=1e-3)


def test_gcv_choice_matches_brute_force():
    rng = np.random.default_rng(2)
    B = rng.random((9, 8)) + np.eye(9, 8)
    b = rng.random(9)
    U, s, _ = np.linalg.svd(B)
    bhat = U.T @ b
    lam = krylov_mod._choose_lambda("gcv", None, None, B, b, bhat, s, np.linalg.norm(b))
    grid = np.linspace(1e-6, s[0], 200001)
    best = grid[np.argmin([krylov_mod._tikhonov_gcv(g, bhat, s) for g in grid])]
    assert lam == pytest.approx(best, rel=1e-2, abs=1e-4)


def test_hybrid_lsqr_gcv_runs(problem):
    A, geo, angles, proj, _ = problem
    rng = np.random.default_rng(2)
    noisy = (proj.ravel() + 0.05 * rng.standard_normal(proj.size)).reshape(proj.shape).astype(np.float32)
    alg = krylov_mod.hybrid_LSQR(noisy, geo, angles, A.shape[1], verbose=False)
    alg.run_main_iter()
    done = alg.lambda_vec[alg.l2l[0] > 0]
    assert len(done) >= 3 and np.all(done > 0)
    rel_res = np.linalg.norm(A @ alg.getres().ravel() - noisy.ravel()) / np.linalg.norm(noisy)
    assert rel_res < 0.1


def test_hybrid_lsqr_noise_level_meets_discrepancy(problem):
    A, geo, angles, proj, _ = problem
    rng = np.random.default_rng(3)
    b = proj.ravel().astype(float)
    noise = rng.standard_normal(b.size)
    noise *= 0.05 * np.linalg.norm(b) / np.linalg.norm(noise)
    noisy = (b + noise).reshape(proj.shape).astype(np.float32)
    x = algs.hybrid_lsqr(noisy, geo, angles, A.shape[1], noiselevel=0.05, verbose=False)
    rel_res = np.linalg.norm(A @ x.ravel() - noisy.ravel()) / np.linalg.norm(noisy.ravel())
    assert rel_res == pytest.approx(0.05, rel=0.05)


def test_flsqr_tv_derivative_pair_is_adjoint():
    rng = np.random.default_rng(4)
    u = rng.random((3, 4, 5))
    y = rng.random((3, 4, 5))
    for ax in range(3):
        lhs = np.sum(krylov_mod._forward_difference(u, ax) * y)
        rhs = np.sum(u * krylov_mod._forward_difference_adjoint(y, ax))
        assert lhs == pytest.approx(rhs, rel=1e-12)
        # D annihilates constants
        assert np.all(krylov_mod._forward_difference(np.ones_like(u), ax) == 0)


@pytest.mark.parametrize("kwargs", [{}, {"lmbda": 0.5}, {"noiselevel": 0.05}])
def test_hybrid_flsqr_tv_runs_and_fits_data(problem, kwargs):
    A, geo, angles, proj, x_true = problem
    x = algs.hybrid_flsqr_tv(proj, geo, angles, 6, verbose=False, **kwargs)
    rel_res = np.linalg.norm(A @ x.ravel() - proj.ravel()) / np.linalg.norm(proj.ravel())
    assert np.all(np.isfinite(x))
    assert rel_res < 0.2


def test_irn_tv_cgls_default_lambda_is_ten(problem):
    A, geo, angles, proj, _ = problem
    alg = krylov_mod.IRN_TV_CGLS(proj, geo, angles, 2, verbose=False)
    assert alg.lmbda == 10


def test_sart_family_reduces_lambda(problem, monkeypatch):
    from tigre.algorithms.art_family_algorithms import OS_SART

    # only the relaxation schedule is under test, not the update itself
    monkeypatch.setattr(OS_SART, "art_data_minimizing", lambda self: None)

    A, geo, angles, proj, _ = problem
    # W and V are given, so the setup does not call the projectors with other geometries
    nblocks = int(np.ceil(N_ANGLES / 2))
    alg = OS_SART(proj, geo, angles, 4, blocksize=2, lmbda=1.0, lmbda_red=0.5, verbose=False,
                  W=np.ones(proj.shape, np.float32), V=np.ones((nblocks, *N_VOXEL[1:]), np.float32))
    alg.run_main_iter()
    assert alg.lmbda == pytest.approx(1.0 * 0.5**4)


def _geo_snapshot(geo):
    return {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
            for k, v in vars(geo).items()}


@pytest.mark.parametrize("alg", ["cgls", "lsqr", "lsmr"])
def test_algorithms_leave_geo_unchanged(problem, alg):
    # The algorithms used to expand geo's fields to one value per angle in place,
    # so the same geo could not be reused with a different number of angles. All
    # iterative algorithms go through the same decorator; these three run with
    # the dense-matrix projector.
    A, geo, angles, proj, x_true = problem
    before = _geo_snapshot(geo)
    getattr(algs, alg)(proj, geo, angles, 2, verbose=False)
    after = _geo_snapshot(geo)
    assert after.keys() == before.keys()
    for key in before:
        np.testing.assert_array_equal(np.asarray(after[key]), np.asarray(before[key]), err_msg=key)


def test_sirt_discrepancy_stops_at_first_crossing(problem, monkeypatch):
    A, geo, angles, proj, x_true = problem
    sigma = 0.05
    proj = (proj + np.random.default_rng(5).normal(0, sigma, proj.shape)).astype(np.float32)
    row_weights = (1 / A.sum(axis=1)).reshape(proj.shape).astype(np.float32)
    # TIGRE's SIRT uses one normalisation per (y, x), shared by all z slices.
    column_weights = A.sum(axis=0).reshape(tuple(N_VOXEL)).mean(axis=0)
    opts = dict(W=row_weights, V=column_weights[None].astype(np.float32),
                verbose=False, noneg=False)
    ax, atb = base_mod.Ax, base_mod.Atb
    calls = dict(Ax=0, Atb=0)

    def counted_ax(*args, **kwargs):
        calls["Ax"] += 1
        return ax(*args, **kwargs)

    def counted_atb(*args, **kwargs):
        calls["Atb"] += 1
        return atb(*args, **kwargs)

    monkeypatch.setattr(base_mod, "Ax", counted_ax)
    monkeypatch.setattr(base_mod, "Atb", counted_atb)
    truth = x_true.reshape(tuple(N_VOXEL)).astype(np.float32)
    stopped, history = algs.sirt(proj, geo, angles, 250, noise_std=sigma, computel2=True,
                                groundTruth=truth, **opts)
    k = history.shape[1]
    assert 1 < k < 250
    assert history.shape == (2, k)  # residual and ground-truth rows both trimmed
    threshold = 1.02 * sigma * np.sqrt(proj.size)
    assert np.all(history[0, :-1] > threshold)
    assert history[0, -1] <= threshold
    assert calls == {"Ax": 2 * k, "Atb": k}  # logging reuses the discrepancy projection
    np.testing.assert_allclose(history[0, -1], np.linalg.norm(A @ stopped.ravel() - proj.ravel()),
                               rtol=2e-5)
    calls.update(Ax=0, Atb=0)
    same = algs.sirt(proj, geo, angles, 250, noise_std=sigma, **opts)
    np.testing.assert_array_equal(same, stopped)
    assert calls == {"Ax": 2 * k, "Atb": k}

    calls.update(Ax=0, Atb=0)
    fixed = algs.sirt(proj, geo, angles, k, **opts)
    np.testing.assert_array_equal(fixed, stopped)
    assert calls == {"Ax": k, "Atb": k}  # opt-out does not reproject just to check stopping

    _, capped = algs.sirt(proj, geo, angles, k - 1, noise_std=sigma, computel2=True, **opts)
    assert capped.shape == (1, k - 1) and capped[0, -1] > threshold


@pytest.mark.parametrize("options", [
    {"noise_std": -0.1}, {"noise_std": np.inf}, {"noise_std": [0.1]},
    {"noise_std": 0.1, "noise_tau": 0.9}, {"noise_std": 0.1, "noise_tau": np.nan},
])
def test_art_discrepancy_invalid_noise_options(problem, options):
    _, geo, angles, proj, _ = problem
    with pytest.raises(ValueError, match="noise_std|noise_tau"):
        algs.sirt(proj, geo, angles, 10, **options)


@pytest.mark.parametrize("sigma, expected_stop, overfits", [(0.01, 38, False), (0.05, 9, True)])
def test_sirt_discrepancy_on_noisy_parallel_beam_phantom(monkeypatch, sigma, expected_stop, overfits):
    # Parallel rays through a 12x12, 5 mm/pixel ellipse. A[i,j] is the
    # length in metres of intersection of ray i with pixel j.
    n, views = 12, 8
    bins = np.linspace(-0.026, 0.026, 25)
    edges = np.linspace(-0.03, 0.03, n + 1)
    lo = np.stack(np.meshgrid(edges[:-1], edges[:-1], indexing="ij"), axis=-1).reshape(-1, 2)
    hi = lo + (edges[1] - edges[0])
    centers = (lo + hi) / 2
    truth = 20.0 * ((centers[:, 0] / 0.013)**2 + (centers[:, 1] / 0.020)**2 < 1)
    angles = (np.linspace(0, np.pi, views, endpoint=False) + 0.037).astype(np.float32)
    lengths = []
    for a in angles:
        normal = np.array([np.cos(a), np.sin(a)])
        direction = np.array([-normal[1], normal[0]])
        origin = bins[:, None, None] * normal
        t1, t2 = (lo - origin) / direction, (hi - origin) / direction
        lengths.append(np.maximum(0, np.maximum(t1, t2).min(-1) - np.minimum(t1, t2).max(-1)))
    A = np.concatenate(lengths).astype(np.float32)
    noise = np.random.default_rng(7).normal(0, sigma, size=A.shape[0])
    proj = (A @ truth + noise).reshape(views, 1, bins.size).astype(np.float32)
    geo = tigre.geometry(mode="parallel", nVoxel=np.array([1, n, n]), default=True)
    geo.nDetector = np.array([1, bins.size])
    geo.dDetector = np.full(2, 0.005)
    geo.sDetector = geo.dDetector * geo.nDetector

    def ax(img, *_args, **_kw):
        return (A @ img.ravel()).reshape(proj.shape)

    def atb(data, *_args, **_kw):
        return (A.T @ data.ravel()).reshape(1, n, n)

    monkeypatch.setattr(base_mod, "Ax", ax)
    monkeypatch.setattr(base_mod, "Atb", atb)
    weights = 1 / A.sum(axis=1).reshape(proj.shape)
    column_sums = A.sum(axis=0)
    opts = dict(W=weights, V=np.where(column_sums > 0, column_sums, 1).reshape(1, n, n),
                computel2=True, verbose=False, noneg=False)
    stopped, h = algs.sirt(proj, geo, angles, 500, noise_std=sigma, **opts)
    fixed, _ = algs.sirt(proj, geo, angles, 500, **opts)
    assert abs(h.shape[1] - expected_stop) <= 1
    early_error = np.linalg.norm(stopped.ravel() - truth) / np.linalg.norm(truth)
    late_error = np.linalg.norm(fixed.ravel() - truth) / np.linalg.norm(truth)
    if overfits:
        assert early_error < 0.75 * late_error
    else:
        # At low noise this simple discrepancy bound can stop too soon.
        assert early_error > late_error
