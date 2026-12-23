"""Block bootstrap over blocks of 800 frames (32 s) of a recording."""
from __future__ import annotations

from copy import copy

import numpy as np

BLOCK = 800              # frames
N_BOOT = 2000
SEED = 20261126


def interval(replicates) -> list:
    """95% percentile interval of the finite replicates."""
    r = np.asarray(replicates, float)
    r = r[np.isfinite(r)]
    return [None, None] if not len(r) else [float(q) for q in np.quantile(r, [0.025, 0.975])]


def estimate(point, replicates) -> dict:
    return dict(point=float(point) if np.isfinite(point) else None, ci95=interval(replicates))


class Blocks:
    """Blocks of a roster and one fixed set of bootstrap draws that all quantities share."""

    def __init__(self, roster, n_boot: int = N_BOOT, seed: int = SEED, block: int = BLOCK):
        keys = [(p["rec"], p["frame"] // block) for p in roster]
        number = {k: i for i, k in enumerate(sorted(set(keys)))}
        self.block = np.array([number[k] for k in keys], dtype=int)
        self.n = len(number)
        draws = np.random.default_rng(seed).integers(0, self.n, (n_boot, self.n))
        self.count = np.stack([np.bincount(d, minlength=self.n) for d in draws]).astype(float)   # (n_boot, n)

    def of(self, pairs) -> "Blocks":
        """The same draws for quantities that belong to the given pairs, such as single vehicles."""
        other = copy(self)
        other.block = self.block[np.asarray(pairs, int)]
        return other

    def totals(self, v):
        """Sum over the pairs and its bootstrap replicates."""
        v = np.asarray(v, float)
        return float(v.sum()), self.count @ np.bincount(self.block, weights=v, minlength=self.n)

    def ratio(self, num, den):
        (a, ra), (b, rb) = self.totals(num), self.totals(den)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (a / b if b else np.nan), ra / rb

    def mean(self, v, keep):
        keep = np.asarray(keep, float)
        return self.ratio(np.asarray(v, float) * keep, keep)

    def log_ratio(self, num, den, keep):
        keep = np.asarray(keep, float)
        point, reps = self.ratio(np.asarray(num, float) * keep, np.asarray(den, float) * keep)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.log(point) if point > 0 else np.nan), np.log(reps)

    def matched(self, row, partner, V):
        """Mean over pairs of the mean over their partners, for the columns of V (one line per comparison).

        A replicate weights a pair by the multiplicity of its block and each partner by that of the partner's block;
        a pair without a retained partner is left out of the replicate.
        """
        row, partner, V = np.asarray(row), np.asarray(partner), np.asarray(V, float)
        order = np.argsort(row, kind="stable")
        row, partner, V = row[order], partner[order], V[order]
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        ends = np.r_[starts[1:], len(row)]
        point = np.mean([V[s:e].mean(0) for s, e in zip(starts, ends)], axis=0)
        num, den = np.zeros((len(self.count), V.shape[1])), np.zeros(len(self.count))
        for s, e in zip(starts, ends):
            w = self.count[:, self.block[partner[s:e]]]
            total = w.sum(1)
            weight = self.count[:, self.block[row[s]]] * (total > 0)
            num += (weight / np.where(total > 0, total, 1.0))[:, None] * (w @ V[s:e])
            den += weight
        with np.errstate(divide="ignore", invalid="ignore"):
            return point, num / den[:, None]
