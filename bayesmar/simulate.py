"""
Data-generating processes and MAR mechanism of Section 2 / Section 6
(R: Section_2_QuantileTest_*.R, Density_Estimation_Missing.R).

Every simulator has the signature  sim(n, d, rng) -> (X, X_na)  and carries a
`.truth` dict with the population quantities used in the experiments, so new
experiments only need a new function with the same signature.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats

SIGMA_STAR = np.array([[1.0, 0.7, 0.0], [0.7, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _sigma_star(d):
    S = np.eye(d)
    k = min(d, 3)
    S[:k, :k] = SIGMA_STAR[:k, :k]
    return S


# -----------------------------------------------------------------------------
# MAR mechanism with three patterns
# -----------------------------------------------------------------------------
def mar_three_patterns(X, G1, G2, rng):
    """
    Pattern 1 (complete)      w.p. (G1 + G2) / 3
    Pattern 2 (X2 missing)    w.p. (2 - G1)  / 3
    Pattern 3 (X1 missing)    w.p. (1 - G2)  / 3
    G1, G2 in [0,1] are functions of X1, X2 (e.g. their CDFs). Since X1 is
    only missing when X2 is observed and vice versa, the mechanism is MAR.
    """
    P = np.column_stack([(G1 + G2) / 3, (2 - G1) / 3, (1 - G2) / 3])
    u = rng.random(len(X))[:, None]
    pattern = (u > np.cumsum(P, 1)).sum(1)
    pattern = np.minimum(pattern, 2)
    X_na = np.array(X, dtype=float, copy=True)
    X_na[pattern == 1, 1] = np.nan
    X_na[pattern == 2, 0] = np.nan
    return X_na


# -----------------------------------------------------------------------------
# Gaussian
# -----------------------------------------------------------------------------
def gaussian_example(n, d=3, rng=None, delta=0.01):
    rng = np.random.default_rng(rng)
    X = rng.multivariate_normal(np.zeros(d), _sigma_star(d), size=n)
    G = np.maximum(stats.norm.cdf(X[:, :2]), 2 * delta)
    return X, mar_three_patterns(X, G[:, 0], G[:, 1], rng)


gaussian_example.truth = {"q_0.1_X1": stats.norm.ppf(0.1)}
gaussian_example.sample_full = lambda n, d=3, rng=None: \
    np.random.default_rng(rng).multivariate_normal(np.zeros(d), _sigma_star(d), size=n)


# -----------------------------------------------------------------------------
# Gaussian mixture with shared covariance
# -----------------------------------------------------------------------------
GM_MEANS = np.array([[-3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 0.0, 0.0]])
GM_WEIGHTS = np.array([0.3, 0.4, 0.3])


def _gm_full(n, d=3, rng=None):
    rng = np.random.default_rng(rng)
    comp = rng.choice(len(GM_WEIGHTS), size=n, p=GM_WEIGHTS)
    means = np.zeros((len(GM_WEIGHTS), d))
    means[:, :3] = GM_MEANS
    return means[comp] + rng.multivariate_normal(np.zeros(d), _sigma_star(d), size=n)


def gaussian_mixture_example(n, d=3, rng=None, delta=0.01):
    rng = np.random.default_rng(rng)
    X = _gm_full(n, d, rng)
    G = np.maximum(stats.norm.cdf(X[:, :2]), 2 * delta)
    return X, mar_three_patterns(X, G[:, 0], G[:, 1], rng)


def _gm_quantile(a):
    cdf = lambda x: (GM_WEIGHTS * stats.norm.cdf(x - GM_MEANS[:, 0])).sum() - a
    return optimize.brentq(cdf, -20, 20)


# exact quantile (the R script used an empirical quantile of the last sample)
gaussian_mixture_example.truth = {"q_0.1_X1": _gm_quantile(0.1)}
gaussian_mixture_example.sample_full = _gm_full


# -----------------------------------------------------------------------------
# Uniform with FGM copula (X1, X2) and independent uniforms
# -----------------------------------------------------------------------------
def simulate_fgm(n, alpha=1.0, rng=None):
    """Inverse conditional-CDF sampling (R: simulate_fgm), vectorised."""
    rng = np.random.default_rng(rng)
    u1 = rng.random(n)
    v = rng.random(n)
    a = alpha * (2 * u1 - 1)
    b = 1 - a
    with np.errstate(divide="ignore", invalid="ignore"):
        u2 = np.where(np.abs(a) < 1e-10, v / b, (-b + np.sqrt(b * b + 4 * a * v)) / (2 * a))
    return np.column_stack([u1, u2])


def _unif_full(n, d=3, rng=None):
    rng = np.random.default_rng(rng)
    return np.column_stack([simulate_fgm(n, 1.0, rng), rng.random((n, d - 2))])


def uniform_example(n, d=3, rng=None):
    rng = np.random.default_rng(rng)
    X = _unif_full(n, d, rng)
    return X, mar_three_patterns(X, X[:, 0], X[:, 1], rng)


uniform_example.truth = {"q_0.1_X1": 0.1}
uniform_example.sample_full = _unif_full


# -----------------------------------------------------------------------------
# Gamma margins with Gaussian copula
# -----------------------------------------------------------------------------
GAMMA_SHAPE, GAMMA_RATE = 5.0, 2.0


def _gamma_full(n, d=3, rng=None, rho=0.7):
    rng = np.random.default_rng(rng)
    Z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    U = stats.norm.cdf(Z)
    g = stats.gamma(GAMMA_SHAPE, scale=1 / GAMMA_RATE)
    cols = [g.ppf(U[:, 0]), g.ppf(U[:, 1]), rng.gamma(GAMMA_SHAPE, 1 / GAMMA_RATE, n)]
    X = np.column_stack(cols)
    if d > 3:   # (R bug fixed: ncol = d - 3, not d - 2)
        X = np.column_stack([X, rng.standard_normal((n, d - 3))])
    return X


def gamma_example(n, d=3, rng=None):
    rng = np.random.default_rng(rng)
    X = _gamma_full(n, d, rng)
    g = stats.gamma(GAMMA_SHAPE, scale=1 / GAMMA_RATE)
    return X, mar_three_patterns(X, g.cdf(X[:, 0]), g.cdf(X[:, 1]), rng)


gamma_example.truth = {"q_0.1_X1": stats.gamma(GAMMA_SHAPE, scale=1 / GAMMA_RATE).ppf(0.1)}
gamma_example.sample_full = _gamma_full


SIMULATORS = {
    "Gaussian": gaussian_example,
    "GaussianMixture": gaussian_mixture_example,
    "Uniform": uniform_example,
    "Gamma": gamma_example,
}
