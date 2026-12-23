"""A synthetic four-leg junction with traffic whose dependence is known, to test the method and to try the code.

Every scene holds two vehicles of different legs with independent routes and arrival times.  After the origin each
vehicle keeps its route and changes its speed by its own random factor.  The options produce known kinds of bias:

* yields       "recorded": if both vehicles would be in a zone together, the second one waits.  The generated draws
               lack this reaction, so their bias comes from the pairing.  "both": the draws react in the same way.
* stops=True   generated draws only: no vehicle drives past the entry of the junction.  Both sources are independent
               given the history, so the bias is there after the swap as well.
"""
from __future__ import annotations

import math

import numpy as np

from .events import DT, SIM, T, Passage, occupancy, smallest_gap
from .junction import Junction
from .lanelet import make_lane
from .windows import NF, NH

RADIUS, HALF_LANE, ENTRY, EXIT = 11.0, 1.75, 60.0, 90.0


def _band(centre):
    d = np.gradient(centre, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
    return centre + HALF_LANE * n, centre - HALF_LANE * n


def boundaries() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Left and right boundary of the 4 entry lanes (10 g), 4 exit lanes (10 g + 1) and 12 movements (100 + 10 g + h)."""
    out, ends = {}, {}
    for g in range(4):
        d = np.array([math.cos(g * math.pi / 2), math.sin(g * math.pi / 2)]).round(12)
        inside, outside = HALF_LANE * np.array([-d[1], d[0]]), HALF_LANE * np.array([d[1], -d[0]])
        s = np.linspace(0.0, 1.0, 40)[:, None]
        out[10 * g] = _band(d * (RADIUS + ENTRY * (1 - s)) + inside)
        out[10 * g + 1] = _band(d * (RADIUS + EXIT * s) + outside)
        ends[g] = d, d * RADIUS + inside, d * RADIUS + outside
    u = np.linspace(0.0, 1.0, 40)[:, None]
    for g in range(4):
        for h in range(4):
            if g != h:
                a, b, c = ends[g][1], ends[h][2], 0.55 * RADIUS
                p, q = a - ends[g][0] * c, b - ends[h][0] * c
                out[100 + 10 * g + h] = _band((1 - u)**3 * a + 3 * (1 - u)**2 * u * p + 3 * (1 - u) * u**2 * q + u**3 * b)
    return out


def junction() -> Junction:
    return Junction({i: make_lane(i, "road", *lr) for i, lr in boundaries().items()})


class _Path:
    """Position along entry lane, movement lane and exit lane."""

    def __init__(self, J, movement):
        g, h = divmod(movement - 100, 10)
        c = [J.lanes[10 * g].centre, J.lanes[movement].centre[1:], J.lanes[10 * h + 1].centre[1:]]
        self.xy = np.concatenate(c)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))]

    def at(self, s):
        return np.stack([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])], -1)



def scenes(n: int = 600, checkpoints: int = 4, draws: int = 8, yields: str = "none", stops: bool = False,
           spread: float = 0.15, seed: int = 0):
    """(junction, windows, rollouts) for n scenes, each in a block of its own."""
    J, rng = junction(), np.random.default_rng(seed)
    paths = {m: _Path(J, m) for m in J.movement}
    by_leg = [[m for m in sorted(J.movement) if J.leg[m] == g] for g in range(4)]
    legs = [{J.leg[m] for m in Z.lanes} for Z in J.zones]
    t_past, t_next = (np.arange(NH) - NH + 1) * DT, np.arange(1, NF + 1) * DT
    pos, fut, sims = [], [], [[] for _ in range(checkpoints)]
    for _ in range(n):
        from_legs = rng.permutation(4)[:2]
        lanes = [int(rng.choice(by_leg[g])) for g in from_legs]
        shared = [Z.polygon for Z, g in zip(J.zones, legs) if g == set(from_legs)]
        v = rng.uniform(6.0, 9.0, 2)
        s0 = ENTRY - v * rng.uniform(0.2, 2.5, 2)

        def future(c, factor, wait=0.0, end=np.inf):
            s = s0[c] + v[c] * factor * np.maximum(t_next - wait, 0.0)
            return paths[lanes[c]].at(np.minimum(s, end))

        def passage(c, xy):
            xy = np.concatenate([paths[lanes[c]].at(s0[c])[None], xy])
            return Passage(np.stack([occupancy(p, xy) for p in shared])[:, None])

        def scene(react, end=np.inf):
            f = np.exp(rng.normal(0.0, spread, 2))
            both = [future(c, f[c], end=end) for c in range(2)]
            if react:
                arrive = (ENTRY - s0) / (v * f)
                second, wait = int(arrive[1] > arrive[0]), 0.0
                first = passage(1 - second, both[1 - second])
                while wait < T * DT and smallest_gap(first, passage(second, both[second]))[0, 0] == SIM:
                    wait += DT
                    both[second] = future(second, f[second], wait, end)
            return both

        for c in range(2):
            pos.append(paths[lanes[c]].at(s0[c] + v[c] * t_past))
        fut += scene(yields != "none")
        for sim in sims:
            sim.append(np.stack([scene(yields == "both", ENTRY if stops else np.inf) for _ in range(draws)]))
    pos, fut = np.stack(pos), np.stack(fut)
    d = pos[:, -1] - pos[:, -2]
    rows = 2 * n
    windows = dict(rec_id=np.arange(n) // 100, frame=800 * (np.arange(n) % 100) + 75, offsets=np.arange(0, rows + 1, 2),
                   agent_id=np.arange(rows), type=np.zeros(rows, int), shape=np.tile([4.5, 1.8], (rows, 1)), hist_pos=pos,
                   hist_head=np.repeat(np.arctan2(d[:, 1], d[:, 0])[:, None], NH, 1), hist_valid=np.ones((rows, NH), bool),
                   vel0=d / DT, fut_pos=fut, fut_valid=np.ones((rows, NF), bool))
    return J, windows, [np.concatenate(s, axis=1) for s in sims]
