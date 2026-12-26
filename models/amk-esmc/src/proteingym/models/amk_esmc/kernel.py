"""AMK's sequence-only branch (a = b = 0), fitted on the outer training set."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata

RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


@dataclass
class Features:
    main: np.ndarray
    side: np.ndarray
    source: np.ndarray
    destination: np.ndarray

    def take(self, rows):
        return Features(
            self.main[rows], self.side[rows], self.source[rows], self.destination[rows]
        )


def _scaler(x):
    # Inactive dimensions contribute zero, even if they vary in a test fold.
    sd = np.std(x, axis=0, dtype=np.float64)
    return x.mean(axis=0, dtype=np.float64), np.where(sd > 0, sd, np.inf)


def _kernel(x, y, scales):
    out = np.zeros((len(x.main), len(y.main)))
    for a, b, (mu, sd) in zip((x.main, x.side), (y.main, y.side), scales):
        u = (a - mu) / sd
        v = u if a is b else (b - mu) / sd
        dist = u @ v.T
        dist *= -2
        dist += np.einsum("ij,ij->i", u, u)[:, None]
        dist += np.einsum("ij,ij->i", v, v)[None, :]
        np.maximum(dist, 0, out=dist)
        if a is b:
            np.fill_diagonal(dist, 0)
        dist *= -0.5 / a.shape[1]
        out += np.exp(dist, out=dist)
    out += x.source[:, None] == y.source[None, :]
    out += x.destination[:, None] == y.destination[None, :]
    out *= 0.25
    return out


def _solve(gram, centered, ridge):
    k = gram.copy(order="F")
    k.flat[:: len(k) + 1] += ridge
    return solve(k, centered, assume_a="pos", overwrite_a=True)


def _select(x, y, seed):
    # ProteinGym2 supplies one training dataset without the legacy inner fold IDs.
    if len(y) < 4 or np.ptp(y) == 0:
        return 0.1
    oof = np.empty((len(y), len(RIDGES)))
    for val in np.array_split(np.random.default_rng(seed).permutation(len(y)), 4):
        train = np.ones(len(y), dtype=bool)
        train[val] = False
        fit, held = x.take(train), x.take(val)
        scales = (_scaler(fit.main), _scaler(fit.side))
        gram = _kernel(fit, fit, scales)
        cross = _kernel(held, fit, scales)
        mean = y[train].mean()
        centered = y[train] - mean
        for col, ridge in enumerate(RIDGES):
            oof[val, col] = mean + cross @ _solve(gram, centered, ridge)
    # Pooled inner Spearman. Prefer the largest ridge within 1e-6 of the best.
    truth = rankdata(y)
    truth -= truth.mean()
    ranks = rankdata(oof, axis=0)
    ranks -= ranks.mean(axis=0)
    norms = np.linalg.norm(truth) * np.linalg.norm(ranks, axis=0)
    rho = np.divide(
        truth @ ranks, norms, out=np.full(len(RIDGES), -np.inf), where=norms > 0
    )
    if not np.isfinite(rho).any():
        return 0.1
    return RIDGES[np.flatnonzero(rho >= rho.max() - 1e-6)[-1]]


class Readout:
    """Fixed training mean plus a four-block kernel ridge residual."""

    def __init__(self, x, y, seed):
        y = np.asarray(y, dtype=np.float64)
        if (
            y.ndim != 1
            or not len(y)
            or len(y) != len(x.main)
            or not np.isfinite(y).all()
        ):
            raise ValueError("Expected one finite training target per example")
        self.ridge = _select(x, y, seed)
        self.x = x
        self.scales = (_scaler(x.main), _scaler(x.side))
        self.mean = y.mean()
        # Target scaling cancels when predictions are returned to the input scale.
        self.alpha = _solve(_kernel(x, x, self.scales), y - self.mean, self.ridge)

    def predict(self, x):
        return self.mean + _kernel(x, self.x, self.scales) @ self.alpha
