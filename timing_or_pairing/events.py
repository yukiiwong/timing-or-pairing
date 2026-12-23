"""Conflict-zone events of a vehicle pair, on a 5 Hz grid of T samples (0.0 to 4.8 s after the forecast origin).

A vehicle occupies a zone while its centre lies inside the zone polygon.  A pair co-enters a zone if both vehicles
occupy it at some sample.  The passage gap is the time between the last occupancy of the first vehicle and the first
occupancy of the second one; it is -inf when both occupy the zone at the same sample (simultaneous occupancy).
"""
from __future__ import annotations

import numpy as np
import shapely

T = 25                              # samples 0 .. 24
DT = 0.2                            # s
SIM = -np.inf
GAP_EDGES = (1.0, 2.0, 3.0)         # gap bins: simultaneous, [0, 1), [1, 2), [2, 3), [3, 4.8] s
EVENTS = ("SIM", "G", "E2", "E1")   # simultaneous occupancy, co-entry, passage within 2 s, passage within 1 s


def occupancy(polygon, xy: np.ndarray) -> np.ndarray:
    """(..., 2) positions -> (...) bool."""
    xy = np.asarray(xy, float)
    return shapely.contains_xy(polygon, xy[..., 0].ravel(), xy[..., 1].ravel()).reshape(xy.shape[:-1])


class Passage:
    """Occupancy sequences (..., n, T), with the first and last occupied samples that a gap needs."""

    def __init__(self, occupied: np.ndarray):
        occupied = np.asarray(occupied, bool)
        index = np.where(occupied, np.arange(occupied.shape[-1]), -1)
        before = np.maximum.accumulate(index, axis=-1)[..., :-1]
        self.occupied = occupied.astype(np.float32)
        self.enters, self.first = occupied.any(-1), occupied.argmax(-1)
        self.last = np.concatenate([np.full(before.shape[:-1] + (1,), -1), before], axis=-1)   # strictly before a sample

    def __getitem__(self, i) -> "Passage":
        out = object.__new__(Passage)
        out.occupied, out.enters, out.first, out.last = self.occupied[i], self.enters[i], self.first[i], self.last[i]
        return out


def gaps(a: Passage, b: Passage) -> np.ndarray:
    """Passage gaps of every sequence of a with every sequence of b in the same zone.

    (..., m, T) and (..., n, T) -> (..., m, n): nan without co-entry, -inf for simultaneous occupancy.
    """
    fa, fb = a.first[..., :, None], b.first[..., None, :]
    shape = np.broadcast_shapes(fa.shape, fb.shape)
    after_a = fb - np.take_along_axis(a.last, np.broadcast_to(fb, shape), axis=-1)
    after_b = fa - np.swapaxes(np.take_along_axis(b.last, np.swapaxes(np.broadcast_to(fa, shape), -1, -2), axis=-1), -1, -2)
    out = DT * (np.where(fa < fb, after_a, after_b) - 1).astype(float)
    out[(a.occupied @ np.swapaxes(b.occupied, -1, -2)) > 0] = SIM
    out[~(a.enters[..., :, None] & b.enters[..., None, :])] = np.nan
    return out


def smallest_gap(a: Passage, b: Passage) -> np.ndarray:
    """Smallest gap over the zones on the first axis; simultaneous occupancy counts as the smallest."""
    return np.fmin.reduce(gaps(a, b), axis=0)


def flags(gap: np.ndarray) -> np.ndarray:
    """(...) gaps -> (..., 4) floats in the order of EVENTS."""
    with np.errstate(invalid="ignore"):
        return np.stack([gap == SIM, ~np.isnan(gap), gap < 2.0, gap < 1.0], axis=-1).astype(float)


def gap_bin(gap: float) -> int:
    return 0 if gap == SIM else 1 + int(np.searchsorted(GAP_EDGES, gap, side="right"))


def n_observed(valid_a: np.ndarray, valid_b: np.ndarray) -> int:
    """Leading samples on which both vehicles are recorded."""
    bad = np.flatnonzero(~(valid_a & valid_b))
    return int(bad[0]) if len(bad) else len(valid_a)


def recorded_event(a: Passage, b: Passage, n: int):
    """(evaluable, gap) of a recorded pair, given the zones on the first axis and n samples on which both are recorded.

    Occupancy after the record of a vehicle ends is False.  A pair whose record ends early is evaluable only if it has
    already co-entered a zone by then.
    """
    gap = float(smallest_gap(a, b)[0, 0])
    return bool(n >= T or not np.isnan(gap)), gap
