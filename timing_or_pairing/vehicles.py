"""How single vehicles occupy the matching zone of their pair: entry, stay and calibration of the entry time.

These quantities describe the part of a bias that remains after vehicles are swapped between scenes.
"""
from __future__ import annotations

from math import comb

import numpy as np

from .bootstrap import Blocks, estimate
from .events import DT, T, n_observed, occupancy
from .roster import recorded_paths

DECILE = 0.1


def first_stay(occupied):
    """(enters, first sample, samples in the first uninterrupted stay, still inside at the end) of (..., n) occupancy."""
    enters, first = occupied.any(-1), occupied.argmax(-1)
    left = ~occupied & (np.arange(occupied.shape[-1]) > first[..., None])
    gone = left.any(-1)
    end = np.where(gone, left.argmax(-1), occupied.shape[-1])
    return enters, first, end - first, enters & ~gone


def _below(earlier, equal, n):
    """Probability that a randomised PIT value lies in the lowest decile, given how many of n draws are earlier or equal."""
    return np.where(equal > 0, np.clip((DECILE * n - earlier) / np.maximum(equal, 1), 0.0, 1.0), earlier < DECILE * n)


def low_share(entry, recorded: int) -> float:
    """Share in the lowest decile for a recorded entry sample; `entry` holds the entry samples, T if a draw never enters."""
    entry = np.asarray(entry)
    return float(_below((entry < recorded).sum(), (entry == recorded).sum(), len(entry)))


_TABLES = {}


def reference_share(entry) -> float:
    """Expected share for a self-consistent model.

    The record is one more of the entering draws, and as many comparison draws as there are draws come independently
    from all of them.  Draws that never enter count as later.
    """
    entry = np.asarray(entry)
    n, own = len(entry), entry[entry < T]
    if n not in _TABLES:
        earlier, equal = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        ways = np.array([[float(comb(n, i) * comb(n - i, j)) if i + j <= n else 0.0 for j in range(n + 1)] for i in range(n + 1)])
        _TABLES[n] = earlier, equal, np.maximum(n - earlier - equal, 0), ways * _below(earlier, equal, n)
    earlier, equal, later, weight = _TABLES[n]
    total = 0.0
    for v, c in zip(*np.unique(own, return_counts=True)):
        p, q = (own < v).sum() / n, c / n
        total += c / len(own) * float((weight * p**earlier * q**equal * max(1.0 - p - q, 0.0)**later).sum())
    return total


def describe(roster, windows, junction, paths: dict, matched, blocks: Blocks) -> dict:
    """Recorded and generated occupancy of the matching zone by the vehicles of the matched pairs.

    `paths` maps an agent row to its generated positions (checkpoints, K, T, 2).  Generated values are averaged over the
    draws that enter.  A recorded value that a truncated record leaves open is unknown, and its vehicle is left out.
    """
    first = {}
    for i in matched:
        for r in roster[i]["rows"]:
            first.setdefault((r, roster[i]["zone"]), i)
    names = ("enters", "entry_s", "stay_s", "stays_to_the_end")
    rec, mod = np.full((len(first), 4), np.nan), np.full((len(first), 4), np.nan)
    low = np.full((len(first), 2), np.nan)
    silent = 0
    for x, (r, z) in enumerate(first):
        polygon = junction.zones[z].polygon
        xy, valid = recorded_paths(windows, r)
        n = n_observed(valid, valid)
        enters, start, stay, inside = first_stay(occupancy(polygon, xy[:n]))
        if enters:
            rec[x, :2] = 1.0, start * DT
            if not inside or n >= T:
                rec[x, 2:] = stay * DT, inside
        elif n >= T:
            rec[x, 0] = 0.0
        o = occupancy(polygon, paths[r]).reshape(-1, T)
        e, s, w, i = first_stay(o)
        mod[x, 0] = e.mean()
        if e.any():
            mod[x, 1:] = s[e].mean() * DT, w[e].mean() * DT, i[e].mean()
            if enters:
                entry = np.where(e, s, T)
                low[x] = low_share(entry, start), reference_share(entry)
        silent += int(enters and not e.any())
    own = blocks.of(list(first.values()))
    out = dict(vehicles=len(first), entering_but_no_draw_enters=silent)
    for k, name in enumerate(names):
        both = np.isfinite(rec[:, k]) & np.isfinite(mod[:, k])
        a, b = np.where(both, rec[:, k], 0.0), np.where(both, mod[:, k], 0.0)
        out[name] = dict(n=int(both.sum()), recorded=estimate(*own.mean(a, both)), model=estimate(*own.mean(b, both)),
                         difference=estimate(*own.mean(b - a, both)))
    both = np.isfinite(low[:, 0])
    a, b = np.where(both[:, None], low, 0.0).T
    out["earliest_decile"] = dict(n=int(both.sum()), recorded_entries=estimate(*own.mean(a, both)),
                                  reference=estimate(*own.mean(b, both)), excess=estimate(*own.mean(a - b, both)))
    return out
