"""Candidate vehicle pairs, chosen from the map and the history before the forecast origin only.

Two vehicles of different legs form a candidate pair if at least one conflict zone lies on a possible movement lane of
each of them, ahead of both and within MAX_DISTANCE.  A pair of vehicles enters the roster once, at its earliest
window.  Recorded outcomes are added by a separate function, so a roster can be fixed before any outcome is read.
"""
from __future__ import annotations

import math

import numpy as np
import shapely

from .events import DT, T, Passage, n_observed, occupancy, recorded_event
from .windows import NF, select

MAX_DISTANCE = 30.0      # m, vehicle centre to zone at the origin
SLOW = 0.5               # m/s
MAX_TAU = 10.0           # s


def _vehicle(windows: dict, r: int, junction, polygons, centroids):
    state = junction.vehicle_state(windows["hist_pos"][r], windows["hist_head"][r], windows["hist_valid"][r])
    if state is None:
        return None
    p, h = windows["hist_pos"][r, -1].astype(float), float(windows["hist_head"][r, -1])
    inside = shapely.contains_xy(polygons, p[0], p[1])
    ahead = (centroids - p) @ np.array([math.cos(h), math.sin(h)]) > 0.0
    dist = np.where(inside, 0.0, shapely.distance(polygons, shapely.Point(p)))
    zones = {int(z): float(dist[z]) for z in np.flatnonzero((inside | ahead) & (dist <= MAX_DISTANCE))}
    if windows["hist_valid"][r, -2]:
        speed = float(np.linalg.norm(p - windows["hist_pos"][r, -2]) / DT)
    else:
        speed = float(np.linalg.norm(windows["vel0"][r]))
    return dict(row=r, id=int(windows["agent_id"][r]), leg=state[0], lanes=state[1], speed=speed, zones=zones)


def _pair(a: dict, b: dict, junction):
    zones = {junction.zone_of[(p, q)] for p in a["lanes"] for q in b["lanes"] if (p, q) in junction.zone_of}
    zones = sorted(zones & set(a["zones"]) & set(b["zones"]))
    if not zones:
        return None
    tau = {z: tuple(min(v["zones"][z] / max(v["speed"], SLOW), MAX_TAU) for v in (a, b)) for z in zones}
    nearest = min(zones, key=lambda z: (round(max(tau[z]), 6), z))      # zones behind one edge tie: the lower number counts
    return dict(ids=(a["id"], b["id"]), rows=(a["row"], b["row"]), legs=(a["leg"], b["leg"]), zones=zones,
                zone=nearest, tau=tau[nearest], slow=(a["speed"] < SLOW, b["speed"] < SLOW))


def build_roster(windows: dict, junction) -> list[dict]:
    """Candidate pairs, each at its earliest window, ordered by recording, frame and vehicle ids."""
    polygons = np.array([z.polygon for z in junction.zones], dtype=object)
    centroids = np.array([z.centroid for z in junction.zones])
    first = {}
    for w in np.lexsort((windows["frame"], windows["rec_id"])):
        rows = range(windows["offsets"][w], windows["offsets"][w + 1])
        cars = [v for r in rows if windows["type"][r] == 0 and windows["hist_valid"][r, -1]
                and (v := _vehicle(windows, r, junction, polygons, centroids)) and v["zones"]]
        cars.sort(key=lambda v: v["id"])
        for x, a in enumerate(cars):
            for b in cars[x + 1:]:
                key = (int(windows["rec_id"][w]), a["id"], b["id"])
                if a["leg"] == b["leg"] or key in first:
                    continue
                if (p := _pair(a, b, junction)) is not None:
                    first[key] = dict(p, rec=key[0], frame=int(windows["frame"][w]), window=int(w))
    return sorted(first.values(), key=lambda p: (p["rec"], p["frame"], p["ids"]))


def keep_used(roster: list[dict], windows: dict):
    """(roster, windows, agent rows) reduced to the windows that the roster needs; the rows are numbered anew."""
    used = sorted({p["window"] for p in roster})
    small = select(windows, used)
    first = {w: (k, int(small["offsets"][k] - windows["offsets"][w])) for k, w in enumerate(used)}
    out = []
    for p in roster:
        k, shift = first[p["window"]]
        out.append(dict(p, window=k, rows=tuple(int(r) + shift for r in p["rows"])))
    rows = [np.arange(windows["offsets"][w], windows["offsets"][w + 1]) for w in used]
    return out, small, np.concatenate(rows) if rows else np.zeros(0, int)


def recorded_paths(windows: dict, r: int):
    """Recorded positions (T, 2) and validity (T,) of an agent row, from the origin to 4.8 s."""
    n = min(NF, T - 1)
    xy = np.concatenate([windows["hist_pos"][r, -1:], windows["fut_pos"][r, :n]]).astype(float)
    return xy, np.r_[True, windows["fut_valid"][r, :n]].astype(bool)


class Recorded:
    """Zone occupancy of the recorded paths, computed once per vehicle and zone."""

    def __init__(self, windows: dict, junction):
        self.windows, self.junction, self.paths, self.inside = windows, junction, {}, {}

    def _occupied(self, r: int, z: int) -> np.ndarray:
        if r not in self.paths:
            self.paths[r] = recorded_paths(self.windows, r)
        if (r, z) not in self.inside:
            self.inside[(r, z)] = occupancy(self.junction.zones[z].polygon, self.paths[r][0])
        return self.inside[(r, z)]

    def event(self, a: int, b: int, zones):
        """(evaluable, gap, number of samples on which both are recorded) of two vehicles."""
        occ = [np.stack([self._occupied(r, z) for z in zones]) for r in (a, b)]
        n = n_observed(self.paths[a][1], self.paths[b][1])
        seen = np.arange(T) < n
        return (*recorded_event(*(Passage((o & seen)[:, None]) for o in occ), n), n)


def add_outcomes(roster: list[dict], windows: dict, junction) -> list[dict]:
    """Add `evaluable`, `gap` (nan without co-entry, -inf for simultaneous occupancy) and `samples` to every pair."""
    recorded = Recorded(windows, junction)
    for p in roster:
        p["evaluable"], p["gap"], p["samples"] = recorded.event(*p["rows"], p["zones"])
    return roster
