"""
Dirichlet-process Gaussian mixture with a shared covariance matrix, fitted on
data with (non-monotone) missing-at-random values.

Python port of the R code accompanying
    "Asymptotics of Nonparametric Estimation under general non-monotone MAR
     missingness: A Bayesian Approach" (arXiv:2603.23449).

R function                         ->  Python function
---------------------------------------------------------------------------
loglikGauss                        ->  loglik_gauss
optimize_mu_Sigma_constrained      ->  optimize_mu_sigma   (EM instead of BFGS)
UpdateAssignmentsShared  (Alg. 2)  ->  update_assignments_shared
UpdateCenters / MHsamplerMu        ->  update_centers      (exact Gibbs draw)
UpdateSharedSigma / MHsamplerSigma ->  update_shared_sigma (adaptive MH, or exact
                                                            IW draw if no NAs)
dp_gmm_shared_Sigma      (Alg. 1)  ->  dp_gmm_shared_sigma
dp_gmm_shared_Sigma_complete       ->  dp_gmm_shared_sigma_complete
sample_posterior_predictive        ->  sample_posterior_predictive
(new)                              ->  fit_density  (one-call convenience API)
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.special import logsumexp
from scipy.stats import invwishart

LOG2PI = math.log(2.0 * math.pi)


# =============================================================================
# Missingness patterns
# =============================================================================
@dataclass
class Patterns:
    """Missingness-pattern bookkeeping, computed once per data set."""
    X0: np.ndarray        # (n, d) data with NaN -> 0
    obs: np.ndarray       # (n, d) bool, True = observed
    pid: np.ndarray       # (n,)  pattern index of each row
    masks: np.ndarray     # (P, d) bool, observed coordinates of each pattern
    obs_idx: np.ndarray   # (P, d) int, observed coordinate indices (padded)
    n_obs: np.ndarray     # (P,)  number of observed coordinates
    counts: np.ndarray    # (P,)  number of rows with this pattern
    rows: list            # list of row-index arrays, one per pattern


def get_patterns(X: np.ndarray) -> Patterns:
    X = np.asarray(X, dtype=float)
    obs = ~np.isnan(X)
    masks, pid = np.unique(obs, axis=0, return_inverse=True)
    pid = pid.ravel().astype(np.int64)
    P, d = masks.shape
    obs_idx = np.zeros((P, d), dtype=np.int64)
    n_obs = masks.sum(1).astype(np.int64)
    for p in range(P):
        idx = np.flatnonzero(masks[p])
        obs_idx[p, : len(idx)] = idx
    counts = np.bincount(pid, minlength=P)
    rows = [np.flatnonzero(pid == p) for p in range(P)]
    X0 = np.where(obs, X, 0.0)
    return Patterns(X0, obs, pid, masks, obs_idx, n_obs, counts, rows)


def _check_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-d array (n x d).")
    all_missing = np.isnan(X).all(1)
    if all_missing.any():
        warnings.warn(f"Dropping {all_missing.sum()} rows that are entirely missing.")
        X = X[~all_missing]
    if np.isinf(X).any():
        raise ValueError("X contains infinite values.")
    return X


# =============================================================================
# Observed-data Gaussian log-likelihood  (R: loglikGauss)
# =============================================================================
def loglik_gauss(X, Sigma, mu, patterns: Patterns | None = None) -> float:
    """sum_i log N(x_i,obs | mu_obs, Sigma_obs,obs), grouped by pattern."""
    pat = patterns if patterns is not None else get_patterns(X)
    mu = np.asarray(mu, float)
    ll = 0.0
    for p, rows in enumerate(pat.rows):
        o = pat.masks[p]
        if not o.any() or len(rows) == 0:
            continue
        L = np.linalg.cholesky(Sigma[np.ix_(o, o)])
        R = pat.X0[np.ix_(rows, o)] - mu[o]
        W = np.linalg.solve(L, R.T)
        ll += -0.5 * (len(rows) * (o.sum() * LOG2PI + 2 * np.log(np.diag(L)).sum())
                      + (W * W).sum())
    return float(ll)


# =============================================================================
# MLE of (mu, Sigma) under MAR  (R: optimize_mu_Sigma_constrained)
# EM is used instead of BFGS on the Cholesky factor: same estimator, much
# faster and monotone.
# =============================================================================
def optimize_mu_sigma(X, max_iter: int = 500, tol: float = 1e-8, ridge: float = 1e-6):
    X = _check_X(X)
    pat = get_patterns(X)
    n, d = X.shape
    mu = np.nanmean(X, 0)
    Sigma = np.diag(np.nanvar(X, 0) + ridge)
    ll_old = -np.inf
    for it in range(max_iter):
        T1 = np.zeros(d)
        T2 = np.zeros((d, d))
        for p, rows in enumerate(pat.rows):
            o = pat.masks[p]
            m = ~o
            Xp = pat.X0[rows]
            Xhat = np.array(Xp, copy=True)
            C = np.zeros((d, d))
            if m.any():
                if o.any():
                    Soo = Sigma[np.ix_(o, o)]
                    Smo = Sigma[np.ix_(m, o)]
                    B = np.linalg.solve(Soo, Smo.T).T          # Smo Soo^-1
                    Xhat[:, m] = mu[m] + (Xp[:, o] - mu[o]) @ B.T
                    C[np.ix_(m, m)] = Sigma[np.ix_(m, m)] - B @ Smo.T
                else:
                    Xhat[:, m] = mu[m]
                    C[np.ix_(m, m)] = Sigma[np.ix_(m, m)]
            T1 += Xhat.sum(0)
            T2 += Xhat.T @ Xhat + len(rows) * C
        mu = T1 / n
        Sigma = T2 / n - np.outer(mu, mu)
        Sigma = 0.5 * (Sigma + Sigma.T) + ridge * np.eye(d)
        ll = loglik_gauss(X, Sigma, mu, pat)
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
    return {"mu_hat": mu, "Sigma_hat": Sigma, "loglik": ll, "n_iter": it + 1}


# =============================================================================
# Numba kernels
# =============================================================================
@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True)
def _logdens_obs(x, mu, oi, dp, L, logdet, buf):
    """log N(x_obs | mu_obs, L L^T) with L the Cholesky factor of Sigma_oo."""
    q = 0.0
    for a in range(dp):
        s = x[oi[a]] - mu[oi[a]]
        for b in range(a):
            s -= L[a, b] * buf[b]
        buf[a] = s / L[a, a]
        q += buf[a] * buf[a]
    return -0.5 * (dp * 1.8378770664093453 + logdet + q)


@njit(cache=True)
def _assign_sweep(X0, pid, obs_idx, n_obs, Lp, logdet_p, z, counts, mu, K,
                  alpha, mu0, Lprop, order):
    """One sweep of Algorithm 2 (Neal's Algorithm 8 with m = 1)."""
    n, d = X0.shape
    log_alpha = math.log(alpha)
    logp = np.empty(mu.shape[0] + 1)
    buf = np.empty(d)
    munew = np.empty(d)
    for t in range(n):
        i = order[t]
        p = pid[i]
        dp = n_obs[p]
        k_old = z[i]
        counts[k_old] -= 1
        singleton = counts[k_old] == 0
        if logp.shape[0] < K + 1:
            logp = np.empty(2 * (K + 1))
        x = X0[i]
        oi = obs_idx[p]
        L = Lp[p]
        ld = logdet_p[p]
        for k in range(K):
            if counts[k] > 0:
                logp[k] = math.log(counts[k]) + _logdens_obs(x, mu[k], oi, dp, L, ld, buf)
            else:
                logp[k] = -np.inf
        if singleton:
            # i was alone: its own (now empty) cluster plays the role of the
            # auxiliary "new" cluster (Neal 2000, Alg. 8), no fresh draw needed.
            logp[k_old] = log_alpha + _logdens_obs(x, mu[k_old], oi, dp, L, ld, buf)
            logp[K] = -np.inf
        else:
            for a in range(d):
                buf[a] = np.random.standard_normal()
            for a in range(d):
                s = mu0[a]
                for b in range(a + 1):
                    s += Lprop[a, b] * buf[b]
                munew[a] = s
            logp[K] = log_alpha + _logdens_obs(x, munew, oi, dp, L, ld, buf)
        # sample from softmax(logp[:K+1])
        m = -np.inf
        for k in range(K + 1):
            if logp[k] > m:
                m = logp[k]
        tot = 0.0
        for k in range(K + 1):
            logp[k] = math.exp(logp[k] - m)
            tot += logp[k]
        u = np.random.random() * tot
        acc = 0.0
        knew = K
        for k in range(K + 1):
            acc += logp[k]
            if u <= acc:
                knew = k
                break
        if knew == K:
            if K == mu.shape[0]:
                mu2 = np.empty((2 * K, d))
                mu2[:K] = mu
                mu = mu2
                c2 = np.zeros(2 * K, dtype=counts.dtype)
                c2[:K] = counts
                counts = c2
            for a in range(d):
                mu[K, a] = munew[a]
            counts[K] = 0
            K += 1
        z[i] = knew
        counts[knew] += 1
    return z, counts, mu, K


@njit(cache=True)
def _theta_to_L(theta, d):
    L = np.zeros((d, d))
    idx = 0
    for j in range(d):
        for i in range(j, d):
            L[i, j] = math.exp(theta[idx]) if i == j else theta[idx]
            idx += 1
    return L


@njit(cache=True)
def _log_target_sigma(theta, d, C, n_pat, obs_idx, n_obs, Psi0, nu0):
    """log IW(Sigma | Psi0, nu0) + observed-data loglik + log Jacobian."""
    L = _theta_to_L(theta, d)
    Sigma = L @ L.T
    logdetS = 0.0
    jac = 0.0
    for j in range(d):
        lj = math.log(L[j, j])
        logdetS += 2.0 * lj
        jac += (d - j + 1) * lj            # R: (d - j + 2) with 1-based j
    Linv = np.linalg.inv(L)
    Sinv = Linv.T @ Linv
    lp = -0.5 * (nu0 + d + 1) * logdetS - 0.5 * np.sum(Psi0 * Sinv)
    for p in range(n_pat.shape[0]):
        npp = n_pat[p]
        dp = n_obs[p]
        if npp == 0 or dp == 0:
            continue
        Soo = np.empty((dp, dp))
        Coo = np.empty((dp, dp))
        for a in range(dp):
            for b in range(dp):
                Soo[a, b] = Sigma[obs_idx[p, a], obs_idx[p, b]]
                Coo[a, b] = C[p, obs_idx[p, a], obs_idx[p, b]]
        Lo = np.linalg.cholesky(Soo)
        ld = 0.0
        for a in range(dp):
            ld += 2.0 * math.log(Lo[a, a])
        Loi = np.linalg.inv(Lo)
        Soi = Loi.T @ Loi
        lp += -0.5 * (npp * (dp * 1.8378770664093453 + ld) + np.sum(Soi * Coo))
    return lp + jac


@njit(cache=True)
def _mh_sigma_chain(theta, d, C, n_pat, obs_idx, n_obs, Psi0, nu0, step, Lprop, n_steps):
    """Gaussian random walk  theta' = theta + step * Lprop @ eps  (symmetric)."""
    k = theta.shape[0]
    lt = _log_target_sigma(theta, d, C, n_pat, obs_idx, n_obs, Psi0, nu0)
    nacc = 0
    prop = np.empty(k)
    eps = np.empty(k)
    states = np.empty((n_steps, k))
    for s in range(n_steps):
        for a in range(k):
            eps[a] = np.random.standard_normal()
        for a in range(k):
            acc = 0.0
            for b in range(a + 1):
                acc += Lprop[a, b] * eps[b]
            prop[a] = theta[a] + step * acc
        ltp = _log_target_sigma(prop, d, C, n_pat, obs_idx, n_obs, Psi0, nu0)
        if math.log(np.random.random()) < ltp - lt:
            theta[:] = prop
            lt = ltp
            nacc += 1
        states[s] = theta
    return theta, lt, nacc, states


def sigma_to_theta(Sigma):
    """R: Sigma_to_theta (log-Cholesky, column-major lower triangle)."""
    L = np.linalg.cholesky(Sigma)
    d = L.shape[0]
    out = []
    for j in range(d):
        for i in range(j, d):
            out.append(np.log(L[i, j]) if i == j else L[i, j])
    return np.array(out)


def theta_to_sigma(theta, d):
    L = _theta_to_L(np.asarray(theta, float), d)
    return L @ L.T


# =============================================================================
# Gibbs steps
# =============================================================================
def _pattern_cholesky(Sigma, pat: Patterns):
    P, d = pat.masks.shape
    Lp = np.zeros((P, d, d))
    logdet = np.zeros(P)
    for p in range(P):
        o = pat.masks[p]
        dp = o.sum()
        if dp == 0:
            continue
        L = np.linalg.cholesky(Sigma[np.ix_(o, o)])
        Lp[p, :dp, :dp] = L
        logdet[p] = 2 * np.log(np.diag(L)).sum()
    return Lp, logdet


def update_assignments_shared(pat: Patterns, z, counts, mu, K, Sigma, alpha,
                              mu0, tau0_sq, rng, new_center_cov="paper"):
    """Algorithm 2. Returns (z, counts, mu, K); mu/counts may contain empty slots."""
    d = mu0.shape[0]
    Lp, logdet = _pattern_cholesky(Sigma, pat)
    if new_center_cov == "paper":      # mu_new ~ N(mu0, Sigma + tau0^2 I) as in the paper
        Sprop = Sigma + tau0_sq * np.eye(d)
    elif new_center_cov == "prior":    # mu_new ~ G0 = N(mu0, tau0^2 I) (textbook Alg. 8)
        Sprop = tau0_sq * np.eye(d)
    else:
        raise ValueError("new_center_cov must be 'paper' or 'prior'")
    Lprop = np.linalg.cholesky(Sprop)
    order = rng.permutation(pat.X0.shape[0])
    return _assign_sweep(pat.X0, pat.pid, pat.obs_idx, pat.n_obs, Lp, logdet,
                         z, counts, mu, K, float(alpha), mu0, Lprop, order)


def _compact(z, counts, mu, K):
    """Remove empty clusters and relabel (R: 'Remove empty clusters')."""
    active = counts[:K] > 0
    new_lab = np.cumsum(active) - 1
    z = new_lab[z]
    mu = np.ascontiguousarray(mu[:K][active])
    counts = counts[:K][active].copy()
    return z, counts, mu, int(active.sum())


def update_centers(pat: Patterns, z, K, Sigma, mu0, tau0_sq, rng):
    """
    Draw mu_k | X_obs, z, Sigma for all clusters.

    Under the prior mu_k ~ N(mu0, tau0^2 I) and the observed-data likelihood
    prod_i N(x_i,obs | mu_k,obs, Sigma_obs,obs) the full conditional of mu_k is
    exactly Gaussian, so we draw from it directly. This targets the same
    distribution as the R MH sampler (MHsamplerMu) but mixes perfectly.
    """
    P, d = pat.masks.shape
    Q = np.zeros((P, d, d))                       # padded Sigma_oo^{-1}
    for p in range(P):
        o = pat.masks[p]
        if o.any():
            Q[p][np.ix_(o, o)] = np.linalg.inv(Sigma[np.ix_(o, o)])
    N = np.zeros((P, K))
    np.add.at(N, (pat.pid, z), 1.0)
    S = np.zeros((P, K, d))
    np.add.at(S, (pat.pid, z), pat.X0)
    prec = np.eye(d) / tau0_sq + np.einsum("pk,pij->kij", N, Q)
    h = mu0 / tau0_sq + np.einsum("pij,pkj->ki", Q, S)
    Lc = np.linalg.cholesky(prec)                           # prec = Lc Lc^T
    mean = np.linalg.solve(prec, h[..., None])[..., 0]
    eps = rng.standard_normal((K, d))
    # x = mean + Lc^{-T} eps  has covariance prec^{-1}
    draw = mean + np.linalg.solve(np.transpose(Lc, (0, 2, 1)), eps[..., None])[..., 0]
    return draw


def _pattern_scatter(pat: Patterns, z, mu):
    R = (pat.X0 - mu[z]) * pat.obs
    P, d = pat.masks.shape
    C = np.zeros((P, d, d))
    for p, rows in enumerate(pat.rows):
        if len(rows):
            Rp = R[rows]
            C[p] = Rp.T @ Rp
    return C


def update_shared_sigma(pat: Patterns, z, mu, Sigma, nu0, Psi0, rng, state):
    """
    Draw the shared Sigma | X_obs, z, mu.

    * No missing values: exact inverse-Wishart draw (as in R's
      UpdateSharedSigma_complete).
    * Missing values: random-walk MH on the log-Cholesky parameters
      (R: MHsamplerSigma). Proposal covariance and step size are adapted
      (adaptive Metropolis: covariance learned during burn-in, global scale
      tuned to 23.4% acceptance with diminishing adaptation) instead of the
      fixed isotropic step 0.001.
    """
    d = Sigma.shape[0]
    C = _pattern_scatter(pat, z, mu)
    if state["exact"]:
        n = pat.X0.shape[0]
        Sig = invwishart.rvs(df=nu0 + n, scale=Psi0 + C.sum(0), random_state=rng)
        return np.atleast_2d(Sig)
    theta = sigma_to_theta(Sigma)
    k = theta.shape[0]
    if state["Lprop"] is None:
        state["Lprop"] = np.eye(k)
    theta, lt, nacc, states = _mh_sigma_chain(
        theta, d, C, pat.counts.astype(np.float64), pat.obs_idx, pat.n_obs, Psi0,
        float(nu0), state["step"], state["Lprop"], state["n_steps"])
    rate = nacc / state["n_steps"]
    state["acc"].append(rate)
    # Global scale: Robbins-Monro towards 23.4% acceptance with diminishing
    # rate t^-0.6 over the whole run (diminishing adaptation keeps the chain
    # valid; needed because Sigma keeps shrinking/growing as clusters change).
    state["t"] += 1
    state["step"] *= math.exp((rate - 0.234) * min(1.0, 3.0 * state["t"] ** -0.6))
    if state["adapt"]:
        # Adaptive Metropolis during burn-in (Haario et al. 2001): learn the
        # proposal covariance from the recent chain history. Frozen afterwards.
        state["hist"].append(states[:: max(1, len(states) // 10)])
        if state["t"] % 10 == 0:
            H = np.concatenate(state["hist"][-200:])
            if len(H) > 5 * k:
                cov = np.cov(H.T) + 1e-10 * np.eye(k)
                try:
                    Lnew = np.linalg.cholesky(cov)
                except np.linalg.LinAlgError:
                    Lnew = None
                if Lnew is not None:
                    if not state["shaped"]:
                        state["step"] = 2.38 / math.sqrt(k)
                        state["shaped"] = True
                    state["Lprop"] = Lnew
    return theta_to_sigma(theta, d)


# =============================================================================
# Fit result
# =============================================================================
@dataclass
class DPGMMFit:
    mu_samples: list            # list of (K_t, d) arrays
    weights_samples: list       # list of (K_t,) arrays (n_k / n)
    Sigma_samples: np.ndarray   # (S, d, d)
    K_samples: np.ndarray       # (S,)
    z_samples: np.ndarray | None
    X: np.ndarray
    hyperparameters: dict
    diagnostics: dict = field(default_factory=dict)
    model_type: str = "shared_Sigma_independent_prior"

    @property
    def n_draws(self):
        return len(self.mu_samples)

    @property
    def density_samples(self):
        """R-compatible list of {'mu','Sigma','weights'} dicts."""
        return [{"mu": m, "Sigma": S, "weights": w} for m, S, w in
                zip(self.mu_samples, self.Sigma_samples, self.weights_samples)]

    def sample(self, n, rng=None):
        """Posterior predictive draws (complete d-dimensional vectors)."""
        return sample_posterior_predictive(self, n, rng)

    def logpdf(self, Xq, n_draws: int | None = None):
        """
        log of the posterior-mean density at the rows of Xq.
        NaN entries in Xq are marginalised out, so you can evaluate e.g. the
        marginal density of X1 by passing [[x, nan, nan]].
        """
        Xq = np.atleast_2d(np.asarray(Xq, float))
        S = self.n_draws
        idx = np.arange(S) if n_draws is None or n_draws >= S else \
            np.linspace(0, S - 1, n_draws).round().astype(int)
        pat = get_patterns(Xq)
        out = np.full((len(idx), Xq.shape[0]), -np.inf)
        for a, t in enumerate(idx):
            mu, w, Sig = self.mu_samples[t], self.weights_samples[t], self.Sigma_samples[t]
            lw = np.log(w)
            for p, rows in enumerate(pat.rows):
                o = pat.masks[p]
                if not o.any():
                    out[a, rows] = 0.0
                    continue
                L = np.linalg.cholesky(Sig[np.ix_(o, o)])
                ld = 2 * np.log(np.diag(L)).sum()
                D = pat.X0[np.ix_(rows, o)][:, None, :] - mu[None, :, o]     # (r,K,do)
                W = np.linalg.solve(L, D.reshape(-1, o.sum()).T).T.reshape(D.shape)
                q = (W ** 2).sum(-1)
                comp = -0.5 * (o.sum() * LOG2PI + ld + q) + lw
                out[a, rows] = logsumexp(comp, axis=1)
        return logsumexp(out, axis=0) - np.log(len(idx))

    def pdf(self, Xq, n_draws=None):
        return np.exp(self.logpdf(Xq, n_draws))

    def summary(self):
        K = self.K_samples
        dg = self.diagnostics
        s = (f"DP-GMM (shared Sigma) fit: n={self.X.shape[0]}, d={self.X.shape[1]}, "
             f"{self.n_draws} saved draws\n"
             f"  clusters: mean {K.mean():.2f}, range [{K.min()}, {K.max()}]\n"
             f"  runtime: {dg.get('runtime_sec', float('nan')):.2f}s")
        if dg.get("sigma_acc_rate") is not None:
            s += (f"\n  Sigma-MH acceptance (post burn-in): {dg['sigma_acc_rate']:.3f}, "
                  f"step {dg['sigma_step']:.4f}")
        return s


# =============================================================================
# Algorithm 1
# =============================================================================
def dp_gmm_shared_sigma(X,
                        niter: int = 600,
                        nburn: int = 200,
                        alpha: float = 1.0,
                        mu0=None,
                        tau0_sq: float | None = None,
                        nu0: float | None = None,
                        Psi0=None,
                        thin: int = 1,
                        K_init: int = 5,
                        Sigma_init=None,
                        n_mh_sigma: int = 50,
                        mh_step: float = 0.05,
                        new_center_cov: str = "paper",
                        standardize: bool = False,
                        store_z: bool = False,
                        seed=None,
                        verbose: bool = False) -> DPGMMFit:
    """
    DP Gaussian mixture with shared covariance under MAR missingness
    (Algorithm 1 of the paper; R: dp_gmm_shared_Sigma).

    Parameters
    ----------
    X : (n, d) array, NaN marks a missing value.
    niter, nburn, thin : MCMC length, burn-in and thinning.
    alpha : DP concentration.
    mu0, tau0_sq : prior mu_k ~ N(mu0, tau0_sq * I).
        Defaults: mu0 = observed-data MLE of the mean, tau0_sq = 2.
    nu0, Psi0 : prior Sigma ~ IW(Psi0, nu0). Defaults: nu0 = d + 2,
        Psi0 = observed-data MLE of the covariance.
    K_init : number of random initial clusters (R used 5).
    Sigma_init : starting value for Sigma. Default: observed-data MLE.
    n_mh_sigma : MH steps for Sigma per Gibbs sweep (R used 200 fixed steps of 0.001).
    mh_step : initial MH step size, adapted during burn-in.
    new_center_cov : 'paper' -> mu_new ~ N(mu0, Sigma + tau0_sq I) (as in the paper/R);
                     'prior' -> mu_new ~ N(mu0, tau0_sq I) (textbook Neal Alg. 8).
    standardize : fit on column-standardised data (observed mean/sd) and map
        all draws back to the original scale. Recommended for real data.
    store_z : keep the (S x n) cluster labels.
    seed : int or np.random.Generator.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    _seed_numba(int(rng.integers(2**31 - 1)))
    X = _check_X(X)
    n, d = X.shape
    if nburn >= niter:
        raise ValueError("nburn must be < niter")

    loc = np.zeros(d)
    scale = np.ones(d)
    Xw = X
    if standardize:
        loc = np.nanmean(X, 0)
        scale = np.nanstd(X, 0)
        scale[scale == 0] = 1.0
        Xw = (X - loc) / scale

    pat = get_patterns(Xw)
    has_missing = not pat.obs.all()

    mle = None
    if mu0 is None or Psi0 is None or Sigma_init is None:
        mle = optimize_mu_sigma(Xw)
    mu0 = np.asarray(mle["mu_hat"] if mu0 is None else mu0, float)
    Psi0 = np.asarray(mle["Sigma_hat"] if Psi0 is None else Psi0, float)
    tau0_sq = 2.0 if tau0_sq is None else float(tau0_sq)
    nu0 = d + 2.0 if nu0 is None else float(nu0)
    if nu0 <= d - 1:
        raise ValueError("nu0 must be > d - 1")

    # ---- initialise (Alg. 1 lines 2-4)
    z = rng.integers(0, K_init, size=n).astype(np.int64)
    K = K_init
    mu = mu0 + math.sqrt(tau0_sq) * rng.standard_normal((K, d))
    z, counts, mu, K = _compact(z, np.bincount(z, minlength=K).astype(np.int64), mu, K)
    Sigma = np.asarray(mle["Sigma_hat"] if Sigma_init is None else Sigma_init, float)

    sig_state = {"exact": not has_missing, "step": float(mh_step), "n_steps": int(n_mh_sigma),
                 "adapt": True, "t": 0, "acc": [], "Lprop": None, "hist": [],
                 "shaped": False}

    mu_s, w_s, Sig_s, K_s, z_s = [], [], [], [], []
    for it in range(1, niter + 1):
        sig_state["adapt"] = it <= nburn
        z, counts, mu, K = update_assignments_shared(pat, z, counts, mu, K, Sigma, alpha,
                                                     mu0, tau0_sq, rng, new_center_cov)
        z, counts, mu, K = _compact(z, counts, mu, K)
        mu = update_centers(pat, z, K, Sigma, mu0, tau0_sq, rng)
        Sigma = update_shared_sigma(pat, z, mu, Sigma, nu0, Psi0, rng, sig_state)
        if it > nburn and (it - nburn) % thin == 0:
            mu_s.append(mu * scale + loc)
            w_s.append(counts / n)
            Sig_s.append(Sigma * np.outer(scale, scale))
            K_s.append(K)
            if store_z:
                z_s.append(z.copy())
        if verbose and it % max(1, niter // 10) == 0:
            print(f"iter {it}/{niter}  K={K}")

    acc = sig_state["acc"][nburn:] if sig_state["acc"] else None
    diag = {"runtime_sec": time.perf_counter() - t0,
            "sigma_acc_rate": float(np.mean(acc)) if acc else None,
            "sigma_step": sig_state["step"],
            "sigma_update": "exact_inverse_wishart" if sig_state["exact"] else "adaptive_mh"}
    hyper = {"alpha": alpha, "mu0": mu0, "tau0_sq": tau0_sq, "nu0": nu0, "Psi0": Psi0,
             "standardize": standardize, "loc": loc, "scale": scale,
             "new_center_cov": new_center_cov}
    fit = DPGMMFit(mu_s, w_s, np.array(Sig_s), np.array(K_s),
                   np.array(z_s) if store_z else None, X, hyper, diag)
    if verbose:
        print(fit.summary())
    return fit


def dp_gmm_shared_sigma_complete(X, **kwargs) -> DPGMMFit:
    """
    Same model fitted on complete data (R: dp_gmm_shared_Sigma_complete, the
    'Bayes_full' oracle). With no NaNs all updates are exact conjugate draws.
    """
    X = np.asarray(X, float)
    if np.isnan(X).any():
        raise ValueError("dp_gmm_shared_sigma_complete expects data without NaNs.")
    return dp_gmm_shared_sigma(X, **kwargs)


def sample_posterior_predictive(fit: DPGMMFit, n_pred: int = 1000, rng=None):
    """R: sample_posterior_predictive, vectorised."""
    rng = np.random.default_rng(rng)
    S = fit.n_draws
    d = fit.X.shape[1]
    draw = rng.integers(0, S, size=n_pred)
    out = np.empty((n_pred, d))
    chol = np.linalg.cholesky(fit.Sigma_samples)
    for t in np.unique(draw):
        rows = np.flatnonzero(draw == t)
        w = fit.weights_samples[t]
        k = rng.choice(len(w), size=len(rows), p=w / w.sum())
        out[rows] = fit.mu_samples[t][k] + rng.standard_normal((len(rows), d)) @ chol[t].T
    return out


def fit_density(X, niter: int = 600, nburn: int = 200, standardize: bool = True,
                tau0_sq: float = 4.0, seed=None, **kwargs) -> DPGMMFit:
    """
    One-call density estimation for any numeric data set with missing values.

    Standardises the columns, fits the DP Gaussian mixture with
    prior mu_k ~ N(0, tau0_sq I), Sigma ~ IW(Psi0 = MLE correlation, d + 2),
    and returns a DPGMMFit on the original scale. Use .sample(n) for synthetic
    complete data and .logpdf(x) / .pdf(x) for (marginal) density values.

    Accepts a numpy array or a pandas DataFrame (numeric columns).
    """
    if hasattr(X, "to_numpy"):
        X = X.to_numpy(dtype=float)
    kwargs.setdefault("mu0", np.zeros(np.asarray(X).shape[1]))
    return dp_gmm_shared_sigma(X, niter=niter, nburn=nburn, standardize=standardize,
                               tau0_sq=tau0_sq, seed=seed, **kwargs)
