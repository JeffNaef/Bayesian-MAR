"""
Lightweight chained-equation imputers mimicking the R `mice` methods used as
competitors in the experiments (m = 1 imputation):

    "mice_norm.nob" : linear regression + Gaussian noise (no parameter draw)
    "mice_cart"     : CART, impute by a random donor from the same leaf
    "mice_rf"       : random forest (10 trees), random donor pooled over the
                      leaves of all trees

These follow the logic of mice.impute.norm.nob / cart / rf but are not
bit-identical to R's mice. Add your own imputer by registering a function
f(X_na, rng) -> X_imputed in IMPUTERS.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


def _donor_draw(leaf_train, y_train, leaf_query, rng):
    order = np.argsort(leaf_train, kind="stable")
    lt, ys = leaf_train[order], y_train[order]
    start = np.searchsorted(lt, leaf_query, "left")
    stop = np.searchsorted(lt, leaf_query, "right")
    pick = start + (rng.random(len(leaf_query)) * (stop - start)).astype(int)
    return ys[pick]


def _impute_column(method, Xp_obs, y_obs, Xp_mis, rng):
    if method == "norm.nob":
        lm = LinearRegression().fit(Xp_obs, y_obs)
        resid = y_obs - lm.predict(Xp_obs)
        sd = np.sqrt((resid ** 2).sum() / max(len(y_obs) - Xp_obs.shape[1] - 1, 1))
        return lm.predict(Xp_mis) + sd * rng.standard_normal(len(Xp_mis))
    if method == "cart":
        tree = DecisionTreeRegressor(min_samples_leaf=5, ccp_alpha=1e-4,
                                     random_state=int(rng.integers(2**31 - 1)))
        tree.fit(Xp_obs, y_obs)
        return _donor_draw(tree.apply(Xp_obs), y_obs, tree.apply(Xp_mis), rng)
    if method == "rf":
        rf = RandomForestRegressor(n_estimators=10, min_samples_leaf=5,
                                   random_state=int(rng.integers(2**31 - 1)))
        rf.fit(Xp_obs, y_obs)
        L_obs, L_mis = rf.apply(Xp_obs), rf.apply(Xp_mis)      # (n, ntree)
        # pool donors over trees: pick a random tree, then a donor in its leaf
        tree_pick = rng.integers(0, L_obs.shape[1], size=len(Xp_mis))
        out = np.empty(len(Xp_mis))
        for t in np.unique(tree_pick):
            r = np.flatnonzero(tree_pick == t)
            out[r] = _donor_draw(L_obs[:, t], y_obs, L_mis[r, t], rng)
        return out
    raise ValueError(method)


def mice_impute(X_na, method="rf", maxit=5, rng=None):
    rng = np.random.default_rng(rng)
    X_na = np.asarray(X_na, float)
    miss = np.isnan(X_na)
    X = X_na.copy()
    for j in range(X.shape[1]):                     # initial fill: random observed draws
        m = miss[:, j]
        if m.any():
            X[m, j] = rng.choice(X_na[~m, j], size=m.sum())
    cols = [j for j in range(X.shape[1]) if miss[:, j].any()]
    for _ in range(maxit):
        for j in cols:
            m = miss[:, j]
            others = np.delete(np.arange(X.shape[1]), j)
            X[m, j] = _impute_column(method, X[~m][:, others], X[~m, j], X[m][:, others], rng)
    return X


IMPUTERS = {
    "mice_norm.nob": lambda X, rng: mice_impute(X, "norm.nob", rng=rng),
    "mice_cart": lambda X, rng: mice_impute(X, "cart", rng=rng),
    "mice_rf": lambda X, rng: mice_impute(X, "rf", rng=rng),
}
