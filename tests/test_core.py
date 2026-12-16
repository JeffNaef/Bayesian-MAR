import numpy as np
import pytest
from scipy import stats

from bayesmar import (dp_gmm_shared_sigma, fit_density, get_patterns, loglik_gauss,
                      optimize_mu_sigma, update_centers, update_shared_sigma)
from bayesmar.simulate import gaussian_example, SIMULATORS
from bayesmar.metrics import energy_distance

S3 = np.array([[1, .7, 0], [.7, 1, 0], [0, 0, 1.]])


def _mar_data(n=1000, seed=0):
    return gaussian_example(n, 3, np.random.default_rng(seed))


def test_loglik_matches_scipy():
    X, Xna = _mar_data(300)
    mu = np.array([0.1, -0.2, 0.3])
    ref = 0.0
    for x in Xna:
        o = ~np.isnan(x)
        ref += stats.multivariate_normal(mu[o], S3[np.ix_(o, o)]).logpdf(x[o])
    assert np.isclose(loglik_gauss(Xna, S3, mu), ref)


def test_em_equals_sample_moments_without_missing():
    X, _ = _mar_data(500)
    r = optimize_mu_sigma(X, ridge=0)
    assert np.allclose(r["mu_hat"], X.mean(0))
    assert np.allclose(r["Sigma_hat"], np.cov(X.T, bias=True), atol=1e-8)


def test_em_beats_complete_case_under_mar():
    X, Xna = _mar_data(20000, 1)
    r = optimize_mu_sigma(Xna)
    assert abs(r["mu_hat"][0]) < 0.03
    assert abs(np.nanmean(Xna[:, 0])) > 0.05   # complete-case mean is biased


def test_update_centers_is_exact_conditional():
    # complete data, one cluster: posterior N(m, V) is known in closed form
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([1, 2, 3], S3, size=50)
    pat = get_patterns(X)
    z = np.zeros(50, dtype=np.int64)
    tau2 = 4.0
    V = np.linalg.inv(np.eye(3) / tau2 + 50 * np.linalg.inv(S3))
    m = V @ (np.linalg.inv(S3) @ X.sum(0))
    draws = np.array([update_centers(pat, z, 1, S3, np.zeros(3), tau2, rng)[0]
                      for _ in range(20000)])
    assert np.allclose(draws.mean(0), m, atol=0.01)
    assert np.allclose(np.cov(draws.T), V, atol=0.003)


def test_mh_sigma_targets_inverse_wishart_posterior():
    # With complete data the exact Sigma posterior is IW(Psi0 + S, nu0 + n);
    # forcing the MH path must reproduce its mean (checks target + Jacobian).
    rng = np.random.default_rng(3)
    n = 200
    X = rng.multivariate_normal(np.zeros(3), S3, size=n)
    pat = get_patterns(X)
    z = np.zeros(n, dtype=np.int64)
    mu = np.zeros((1, 3))
    Psi0, nu0 = np.eye(3), 5.0
    state = {"exact": False, "step": 0.05, "n_steps": 50, "adapt": True, "t": 0,
             "acc": [], "Lprop": None, "hist": [], "shaped": False}
    Sig = np.eye(3)
    draws = []
    for it in range(3000):
        state["adapt"] = it < 500
        Sig = update_shared_sigma(pat, z, mu, Sig, nu0, Psi0, rng, state)
        if it >= 500:
            draws.append(Sig)
    exact_mean = (Psi0 + X.T @ X) / (nu0 + n - 3 - 1)
    assert np.allclose(np.mean(draws, 0), exact_mean, atol=0.03)


def test_end_to_end_recovers_mar_distribution():
    X, Xna = _mar_data(1000, 5)
    fit = dp_gmm_shared_sigma(Xna, mu0=np.zeros(3), tau0_sq=4, nu0=5, Psi0=np.eye(3),
                              niter=300, nburn=100, seed=1)
    Xs = fit.sample(20000, rng=0)
    assert abs(np.quantile(Xs[:, 0], .1) - stats.norm.ppf(.1)) < 0.12
    assert np.allclose(np.cov(Xs.T), S3, atol=0.15)


def test_seed_reproducible():
    _, Xna = _mar_data(300)
    a = fit_density(Xna, niter=50, nburn=10, seed=7).sample(10, rng=1)
    b = fit_density(Xna, niter=50, nburn=10, seed=7).sample(10, rng=1)
    assert np.array_equal(a, b)


def test_logpdf_marginal_integrates_to_one():
    _, Xna = _mar_data(400)
    fit = fit_density(Xna, niter=100, nburn=50, seed=0)
    g = np.linspace(-8, 8, 2001)
    q = np.column_stack([g, np.full_like(g, np.nan), np.full_like(g, np.nan)])
    assert np.isclose(np.trapezoid(fit.pdf(q, n_draws=50), g), 1, atol=1e-3)


def test_standardize_is_affine_equivariant():
    # with standardize=True the fit must not depend on units/location
    _, Xna = _mar_data(500, 2)
    shift, scale = np.array([100, -5, 1e3]), np.array([10, 0.1, 50])
    a = fit_density(Xna, niter=100, nburn=50, seed=0).sample(1000, rng=0)
    b = fit_density(Xna * scale + shift, niter=100, nburn=50, seed=0).sample(1000, rng=0)
    assert np.allclose(a * scale + shift, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", list(SIMULATORS))
def test_simulators_shapes_and_patterns(name):
    X, Xna = SIMULATORS[name](500, 3, np.random.default_rng(0))
    assert X.shape == Xna.shape == (500, 3)
    miss = np.isnan(Xna)
    assert not miss[:, 2].any() and not (miss[:, 0] & miss[:, 1]).any()
    assert 0.1 < miss.any(1).mean() < 0.9


def test_energy_distance_zero_for_identical():
    X = np.random.default_rng(0).normal(size=(100, 3))
    assert abs(energy_distance(X, X)) < 1e-12
