"""Evaluation metrics used in the experiments."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def energy_distance(X, Y):
    """
    Energy distance (V-statistic)  2 E|X-Y| - E|X-X'| - E|Y-Y'|.

    The R scripts report  -eqdist.e(rbind(X, Y), c(n, n)) * 2n / n^2,
    which for equal sample sizes is exactly  -energy_distance(X, Y).
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    return 2 * cdist(X, Y).mean() - cdist(X, X).mean() - cdist(Y, Y).mean()


def quantile_x1(Xs, prob=0.1):
    return float(np.quantile(np.asarray(Xs)[:, 0], prob))
