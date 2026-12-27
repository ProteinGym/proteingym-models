"""VarCadence rank-Gaussian readout for the ProteinGym supervised runner."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import rankdata


@dataclass
class Features:
    main: np.ndarray
    llr: np.ndarray

    def take(self, rows):
        return Features(self.main[rows], self.llr[rows])


def _normal_scores(labels):
    # v4 uses a stable sort: observations tied on y retain the input row order.
    # For constant labels there is no ranking information to fit.
    if np.ptp(labels) == 0:
        return np.zeros(len(labels))
    return ndtri((rankdata(labels, method="ordinal") - 0.5) / len(labels))


def _blocks(x, device):
    if (
        x.main.ndim != 2
        or x.llr.ndim != 2
        or len(x.main) != len(x.llr)
        or not x.main.shape[1]
        or x.llr.shape[1] != 1
    ):
        raise ValueError("Expected matching rows of embeddings and one LLR column")
    if not np.isfinite(x.main).all() or not np.isfinite(x.llr).all():
        raise ValueError("Expected finite features")
    return tuple(
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x.main, x.llr)
    )


def _kernel(left, right):
    # Preserve the original LLR bandwidth even though it is now a single column.
    widths = (left[0].shape[1], 9)
    result = None
    for x, y, width in zip(left, right, widths, strict=True):
        d = x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2 * (x @ y.T)
        block = d.clamp_min_(0).mul_(-0.5 / width).exp_()
        result = block if result is None else result + block
    return result * 0.25


class Readout:
    """Linear LLR trend plus one residual kernel fit on the training rows."""

    ridge = 0.1
    dense_limit = 16_384
    landmarks = 4_096

    def __init__(self, x, y, device="cpu"):
        y = np.asarray(y, dtype=np.float64)
        if (
            y.ndim != 1
            or not len(y)
            or len(y) != len(x.main)
            or not np.isfinite(y).all()
        ):
            raise ValueError("Expected one finite training target per example")
        self.device = device
        blocks = _blocks(x, device)
        self.scales = []
        for a in blocks:
            sd = a.std(0, unbiased=False)
            self.scales.append((a.mean(0), torch.where(sd > 0, sd, torch.inf)))
        z = torch.as_tensor(_normal_scores(y), dtype=torch.float32, device=device)
        self.offset = z.mean()
        self.center = blocks[1][:, 0].mean()
        llr = blocks[1][:, 0] - self.center
        ss = llr.square().sum()
        self.slope = (llr @ (z - self.offset)) / ss if ss > 0 else 0.0
        residual = z - (self.offset + self.slope * llr)

        if len(y) > self.dense_limit:
            self._fit_landmarks(blocks, residual)
            return

        self.train = self._transform(blocks)
        # Construct the symmetric Gram matrix in row blocks to limit peak memory.
        n = len(y)
        gram = torch.empty((n, n), dtype=torch.float64, device=device)
        for start in range(0, n, 1024):
            part = slice(start, start + 1024)
            gram[part] = _kernel(tuple(a[part] for a in self.train), self.train)
        gram.diagonal().add_(self.ridge)
        factor = torch.linalg.cholesky(gram)
        self.alpha = torch.cholesky_solve(residual.double()[:, None], factor)[:, 0]
        self.fitted = (z.double() - self.ridge * self.alpha).cpu().numpy()

    def _fit_landmarks(self, blocks, residual):
        # Nyström KRR in the span of landmarks chosen without looking at labels.
        # Accumulate C.T C and C.T r by rows, where C = K(X, landmarks).
        n = len(residual)
        take = np.random.default_rng(42).choice(n, self.landmarks, replace=False)
        self.train = self._transform(tuple(a[take] for a in blocks))
        gram = _kernel(self.train, self.train).double().mul_(self.ridge)
        gram.diagonal().add_(1e-6)
        rhs = torch.zeros(self.landmarks, device=self.device, dtype=torch.float64)

        def rows():
            for start in range(0, n, 1024):
                part = slice(start, start + 1024)
                x = self._transform(tuple(a[part] for a in blocks))
                yield part, _kernel(x, self.train).double()

        for part, c in rows():
            gram.addmm_(c.T, c)
            rhs.addmv_(c.T, residual[part].double())
        self.alpha = torch.linalg.solve(gram, rhs)
        self.fitted = np.empty(n)
        for part, c in rows():
            base = self.offset + self.slope * (blocks[1][part, 0] - self.center)
            self.fitted[part] = (base.double() + c @ self.alpha).cpu().numpy()

    def _transform(self, blocks):
        return tuple(
            (a - mu) / sd
            for a, (mu, sd) in zip(blocks, self.scales, strict=True)
        )

    def predict(self, x):
        blocks = _blocks(x, self.device)
        baseline = self.offset + self.slope * (blocks[1][:, 0] - self.center)
        gram = _kernel(self._transform(blocks), self.train)
        return (baseline.double() + gram.double() @ self.alpha).cpu().numpy()
