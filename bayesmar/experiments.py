"""
Experiment runner reproducing the Section 2 simulation study
(R: Section_2_QuantileTest_{Gaussian,GaussianMixture,Uniform,Gamma}.R).

For each replication:
  1. simulate complete X and its MAR-masked version X_na,
  2. produce n "completed" points with every method:
       Bayes_miss : DP-GMM fitted on X_na, n posterior-predictive draws
       Bayes_full : DP-GMM fitted on the complete X (oracle)
       mice_*     : single imputations of X_na
  3. record the 0.1-quantile of X1 and the energy distance to a fresh
     sample from the true distribution.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .core import dp_gmm_shared_sigma, dp_gmm_shared_sigma_complete
from .imputers import IMPUTERS
from .metrics import energy_distance

R_DEFAULT_BAYES = dict(tau0_sq=4.0, nu0=5.0, niter=600, nburn=200)


def _bayes_kwargs(d, kw):
    kw = dict(R_DEFAULT_BAYES, **(kw or {}))
    kw.setdefault("mu0", np.zeros(d))
    kw.setdefault("Psi0", np.eye(d))
    return kw


def run_replication(sim, n, d, seed, methods=("mice_rf",), bayes_kwargs=None,
                    full_bayes_kwargs=None, prob=0.1, keep_samples=False):
    rng = np.random.default_rng(seed)
    X, X_na = sim(n, d, rng)
    gen = {}
    timing = {}

    t = time.perf_counter()
    fit = dp_gmm_shared_sigma(X_na, seed=rng, **_bayes_kwargs(d, bayes_kwargs))
    gen["Bayes_miss"] = fit.sample(n, rng)
    timing["Bayes_miss"] = time.perf_counter() - t

    if full_bayes_kwargs is not False:
        t = time.perf_counter()
        fitf = dp_gmm_shared_sigma_complete(
            X, seed=rng, **_bayes_kwargs(d, full_bayes_kwargs or bayes_kwargs))
        gen["Bayes_full"] = fitf.sample(n, rng)
        timing["Bayes_full"] = time.perf_counter() - t

    for m in methods:
        t = time.perf_counter()
        gen[m] = IMPUTERS[m](X_na, rng)
        timing[m] = time.perf_counter() - t

    X_new = sim.sample_full(n, d, rng)          # fresh sample for the energy distance
    rows = []
    for m, Xs in gen.items():
        rows.append({"seed": seed, "n": n, "method": m,
                     "quantile": float(np.quantile(Xs[:, 0], prob)),
                     "energy": float(energy_distance(X_new, Xs)),
                     "seconds": timing[m]})
    return (rows, gen, X_na) if keep_samples else rows


def run_experiment(sim, n, d=3, n_rep=30, methods=("mice_cart", "mice_rf", "mice_norm.nob"),
                   bayes_kwargs=None, full_bayes_kwargs=None, prob=0.1, seed=2,
                   n_jobs=-1, verbose=0):
    """Run n_rep replications in parallel; returns a long-format DataFrame."""
    seeds = np.random.default_rng(seed).choice(2001, size=n_rep, replace=False)
    out = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(run_replication)(sim, n, d, int(s), methods, bayes_kwargs,
                                 full_bayes_kwargs, prob) for s in seeds)
    return pd.DataFrame([r for rows in out for r in rows])


def complete_case_quantile(sim, d=3, prob=0.1, n=10_000, seed=1):
    """Quantile of the observed X1 values only (red line in the R figures)."""
    _, X_na = sim(n, d, np.random.default_rng(seed))
    x = X_na[:, 0]
    return float(np.quantile(x[~np.isnan(x)], prob))


def plot_results(df, truth, cc_quantile=None, methods=("Bayes_miss", "Bayes_full", "mice_rf"),
                 title=None, axes=None, q_ylim=None):
    """Two-panel boxplot (quantile, -energy distance) as in the paper's figures."""
    import matplotlib.pyplot as plt
    methods = [m for m in methods if m in set(df["method"])]
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(6, 8))
    q = [df.loc[df.method == m, "quantile"].values for m in methods]
    e = [-df.loc[df.method == m, "energy"].values for m in methods]
    axes[0].boxplot(q, tick_labels=methods)
    axes[0].axhline(truth, color="blue", ls="--", label="truth")
    if cc_quantile is not None:
        axes[0].axhline(cc_quantile, color="red", ls="--", label="complete-case")
    if q_ylim:
        axes[0].set_ylim(q_ylim)
    axes[0].set_ylabel("0.1-quantile of X1")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].boxplot(e, tick_labels=methods)
    axes[1].axhline(0, color="blue", ls="--")
    axes[1].set_ylabel("- energy distance")
    if title:
        axes[0].set_title(title)
    return axes


def summarize(df, truth):
    g = df.assign(abs_err=(df["quantile"] - truth).abs()).groupby(["n", "method"])
    return g.agg(quantile_mean=("quantile", "mean"), quantile_mae=("abs_err", "mean"),
                 energy_mean=("energy", "mean"), seconds=("seconds", "mean")).round(4)
