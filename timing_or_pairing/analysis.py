"""Frequency bias, draw re-pairing and matched swaps for a roster and a set of joint rollouts.

Rollouts are given as a list with one array per checkpoint, each of shape (K, agent rows, 24, 2), in the row order of
the windows.  Draw k of all agents of a window must come from the same joint sample.  Without rollouts only the
recorded quantities are computed.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

from . import vehicles
from .bootstrap import Blocks, estimate
from .events import EVENTS, GAP_EDGES, T, Passage, flags, gap_bin, occupancy, smallest_gap
from .roster import Recorded, recorded_paths
from .windows import NH, STEP

RULES = {"zone, 1 s": ("zone", 1.0), "zone, 0.5 s": ("zone", 0.5), "zone, 2 s": ("zone", 2.0),
         "any shared zone, 1 s": ("shared", 1.0)}
PRIMARY = "zone, 1 s"
MIN_SHARE, MIN_EVENT_PAIRS, MIN_EVENT_BLOCKS = 0.60, 30, 20      # support needed to interpret a decomposition
WINDOW = STEP * (NH - 1 + T - 1)                                 # frames covered by a window
GAP_BINS = ("simultaneous", "0-1 s", "1-2 s", "2-3 s", "3-4.8 s")
PP = 100.0


class Occupancies:
    """Zone occupancy of the recorded paths and of every draw, for the vehicles and zones of a roster."""

    def __init__(self, roster, windows, junction, rollouts=()):
        self.recorded, self.index, self.model = Recorded(windows, junction), {}, {}
        self.checkpoints = len(rollouts)
        need = defaultdict(set)
        for p in roster if self.checkpoints else ():
            for r in p["rows"]:
                need[r] |= set(p["zones"])
        for r, zones in need.items():
            self.index[r] = {z: k for k, z in enumerate(sorted(zones))}
            path = generated_paths(windows, rollouts, r)
            self.model[r] = Passage(np.stack([occupancy(junction.zones[z].polygon, path) for z in self.index[r]]))

    def grids(self, a, b, zones):
        """Gaps of every draw of a with every draw of b, per checkpoint: (checkpoints, K, K)."""
        return smallest_gap(self.model[a][[self.index[a][z] for z in zones]], self.model[b][[self.index[b][z] for z in zones]])


def generated_paths(windows, rollouts, r) -> np.ndarray:
    """Positions (checkpoints, K, T, 2) of an agent row in every draw, starting at its recorded position."""
    start = np.broadcast_to(recorded_paths(windows, r)[0][0], (len(rollouts), len(rollouts[0]), 1, 2))
    return np.concatenate([start, np.stack([s[:, r, :T - 1] for s in rollouts]).astype(float)], axis=2)


def _native(f):                      # (..., K, K, events) -> (..., events)
    return np.diagonal(f, axis1=-3, axis2=-2).mean(-1)


def _off(f):
    k = f.shape[-2]
    return (f.sum((-3, -2)) - np.diagonal(f, axis1=-3, axis2=-2).sum(-1)) / (k * (k - 1))


def _share(num, den, num_reps, den_reps) -> dict:
    """num / den with its interval; replicates whose denominator is zero up to rounding are left out."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return estimate(num / den if abs(den) > 1e-9 else np.nan,
                        np.where(np.abs(den_reps) > 1e-9, num_reps / den_reps, np.nan))


def _reading(ci, low, high, undecided):
    if ci[0] is not None and ci[0] > 0.5:
        return high
    if ci[1] is not None and ci[1] < 0.5:
        return low
    return undecided


def _excludes_zero(ci):
    return ci[0] is not None and (ci[0] > 0 or ci[1] < 0)


# ---------------------------------------------------------------------- frequencies
def frequencies(roster, occ: Occupancies, blocks: Blocks) -> dict:
    """Event frequencies of the recorded pairs, the native draws and the re-paired draws, on the evaluable pairs."""
    keep = np.array([p["evaluable"] for p in roster], float)
    rec = np.stack([flags(np.array(p["gap"])) for p in roster]) * keep[:, None]

    def average(v, unit=PP):
        return estimate(*blocks.mean(v * unit, keep))

    def bins(gaps, i, out):
        for g in gaps[~np.isnan(gaps)]:
            out[i, gap_bin(g)] += 1 / len(gaps)

    rec_bin = np.zeros((len(roster), len(GAP_BINS)))
    for i, p in enumerate(roster):
        if p["evaluable"]:
            bins(np.array([p["gap"]]), i, rec_bin)
    out = dict(pairs=len(roster), evaluable=int(keep.sum()), blocks=blocks.n,
               events={name: dict(recorded_pairs=int(rec[:, e].sum()), recorded_blocks=len(set(blocks.block[rec[:, e] > 0].tolist())),
                                  recorded_pct=average(rec[:, e])) for e, name in enumerate(EVENTS)})
    total, total_reps = blocks.totals(rec_bin.sum(1))
    out["gap_bins"] = {b: dict(recorded_pct=PP * rec_bin[:, k].sum() / total if total else None) for k, b in enumerate(GAP_BINS)}
    if not occ.checkpoints:
        return out

    native, off, mod_bin = [], [], np.zeros_like(rec_bin)
    for i, p in enumerate(roster):
        g = occ.grids(*p["rows"], p["zones"])
        f = flags(g)
        native.append(_native(f))
        off.append(_off(f))
        bins(np.diagonal(g, axis1=1, axis2=2).ravel(), i, mod_bin)
    native, off = np.stack(native), np.stack(off)                 # (pairs, checkpoints, events)
    k = g.shape[-1]
    for e, name in enumerate(EVENTS):
        n, o, y = native[..., e], off[..., e], rec[:, e]
        fair = (n - y[:, None])**2 - n * (1 - n) / (k - 1)        # Brier score without the penalty for a finite ensemble
        out["events"][name].update(
            native_pct=average(n.mean(1)), repaired_pct=average(o.mean(1)),
            native_minus_recorded_pp=average(n.mean(1) - y), native_minus_repaired_pp=average(n.mean(1) - o.mean(1)),
            fair_brier=average(fair.mean(1), 1.0),
            native_pct_by_checkpoint=[average(v)["point"] for v in n.T], fair_brier_by_checkpoint=[average(v, 1.0)["point"] for v in fair.T])
    # log bias of the 2 s proximity frequency = entry part + gap part
    g, e = EVENTS.index("G"), EVENTS.index("E2")
    bg, rg = blocks.log_ratio(native[..., g].mean(1), rec[:, g], keep)
    be, re = blocks.log_ratio(native[..., e].mean(1), rec[:, e], keep)
    with np.errstate(invalid="ignore"):
        bias = dict(b_G=estimate(bg, rg), b_E=estimate(be, re), b_T=estimate(be - bg, re - rg), s_G=_share(bg, be, rg, re))
    bias["reading"] = ("no bias detected" if not _excludes_zero(bias["b_E"]["ci95"]) else
                       _reading(bias["s_G"]["ci95"], "gap-dominated", "entry-dominated", "mixed"))
    out["proximity_bias"] = bias
    # passage gaps after co-entry
    mod_bin *= keep[:, None]
    mt, mr = blocks.totals(mod_bin.sum(1))
    for k, b in enumerate(GAP_BINS):
        (r, r_), (m, m_) = blocks.totals(rec_bin[:, k]), blocks.totals(mod_bin[:, k])
        with np.errstate(divide="ignore", invalid="ignore"):
            out["gap_bins"][b].update(native_pct=PP * m / mt if mt else None,
                                      difference_pp=estimate(PP * (m / mt - r / total) if total and mt else np.nan,
                                                             PP * (m_ / mr - r_ / total_reps)))
    return out


# ---------------------------------------------------------------------- matched swaps
def partners(roster, blocks: Blocks, rule: str = PRIMARY) -> dict[int, list[int]]:
    """Pairs of other blocks that meet the same zone from the same legs with similar times to the zone.

    Uses covariates at the origin only.  `rule` names one entry of RULES.
    """
    mode, tol = RULES[rule]
    by_leg = [{leg: (p["tau"][c], p["slow"][c]) for c, leg in enumerate(p["legs"])} for p in roster]
    out = {}
    for i, p in enumerate(roster):
        if not p["evaluable"]:
            continue
        out[i] = [j for j, q in enumerate(roster)
                  if q["evaluable"] and blocks.block[i] != blocks.block[j] and set(p["legs"]) == set(q["legs"])
                  and (q["zone"] == p["zone"] if mode == "zone" else set(p["zones"]) & set(q["zones"]))
                  and all(abs(by_leg[i][g][0] - by_leg[j][g][0]) <= tol and by_leg[i][g][1] == by_leg[j][g][1]
                          for g in by_leg[i])]
    return out


def comparisons(roster, occ: Occupancies, blocks: Blocks, rule: str = PRIMARY) -> dict:
    """Event values of the four pairings of every comparison between a pair r and a matched partner q.

    recorded  (n, 4, events): the pairings (A_r, B_r), (A_q, B_q), (A_r, B_q) and (A_q, B_r)
    model     (n, checkpoints, 3, events): native pairs, pairs of different draws of one scene, swapped pairs
    combos    (n, 4, 3): the two agent rows of a pairing and the pair whose scene holds the first of them
    Comparisons with a recorded pairing that is not evaluable are left out and counted.
    """
    side = [{leg: r for leg, r in zip(p["legs"], p["rows"])} for p in roster]
    row, partner, R, M, combos, dropped = [], [], [], [], [], 0

    @lru_cache(maxsize=None)
    def model(a, b, zones):
        f = flags(occ.grids(a, b, zones))
        return _native(f), _off(f)

    @lru_cache(maxsize=None)
    def recorded(a, b, zones):
        evaluable, gap, _ = occ.recorded.event(a, b, zones)
        return evaluable, flags(np.array(gap))

    for i, js in partners(roster, blocks, rule).items():
        g, h = sorted(side[i])
        for j in js:
            zones = tuple(sorted(set(roster[i]["zones"]) & set(roster[j]["zones"])))
            four = [(side[i][g], side[i][h], i), (side[j][g], side[j][h], j),
                    (side[i][g], side[j][h], i), (side[j][g], side[i][h], j)]
            rec = [recorded(a, b, zones) for a, b, _ in four]
            if not all(ok for ok, _ in rec):
                dropped += 1
                continue
            if occ.checkpoints:
                m = [model(a, b, zones) for a, b, _ in four]
                M.append(np.stack([m[0][0] + m[1][0], m[0][1] + m[1][1], m[2][1] + m[3][1]], axis=1) / 2)
            row.append(i)
            partner.append(j)
            R.append(np.stack([f for _, f in rec]))
            combos.append(four)
    n, ne = len(row), len(EVENTS)
    return dict(rule=rule, dropped=dropped, row=np.array(row, int), partner=np.array(partner, int),
                recorded=np.array(R, float).reshape(n, 4, ne), combos=np.array(combos, int).reshape(n, 4, 3),
                model=np.array(M, float).reshape(n if occ.checkpoints else 0, occ.checkpoints, 3, ne))


def _over_pairs(row, V) -> np.ndarray:
    """Mean over pairs of the mean over their partners, for the columns of V."""
    k = np.unique(row, return_inverse=True)[1]
    return (np.stack([np.bincount(k, weights=v) for v in V.T], axis=1) / np.bincount(k)[:, None]).mean(0)


def decompose(roster, terms: dict, blocks: Blocks, keep=None) -> dict:
    """Split the frequency difference T = N_model - N_recorded into T_x (after the swap) and T_D (pairing).

    N averages the event over the native pairings of a comparison and C over the swapped ones.  D = N - C,
    T_x = C_model - C_recorded and T_D = D_model - D_recorded.  `keep` selects comparisons.
    """
    keep = np.ones(len(terms["row"]), bool) if keep is None else np.asarray(keep, bool)
    row, partner, R, combos = (terms[k][keep] for k in ("row", "partner", "recorded", "combos"))
    ok = [i for i, p in enumerate(roster) if p["evaluable"]]
    ok_blocks = len(set(blocks.block[ok].tolist()))
    out = dict(comparisons=len(row), comparisons_not_evaluable=terms["dropped"], matched_pairs=len(set(row.tolist())),
               evaluable_pairs=len(ok), matched_blocks=len(set(blocks.block[row].tolist())), evaluable_blocks=ok_blocks, events={})
    if not len(row):
        return out
    NR, CR = PP * R[:, :2].mean(1), PP * R[:, 2:].mean(1)
    Q = {"N_recorded": NR, "C_recorded": CR, "D_recorded": NR - CR}
    modelled = terms["model"].shape[1] > 0
    if modelled:
        M = PP * terms["model"][keep]                                                 # (n, checkpoints, 3, events)
        NM, OM, CM = M.mean(1).transpose(1, 0, 2)
        Q.update(N_model=NM, C_model=CM, D_model=NM - CM, within_scene=NM - OM, history=OM - CM,
                 T=NM - NR, T_x=CM - CR, T_D=(NM - CM) - (NR - CR))
    names, ne = list(Q), len(EVENTS)
    columns = np.concatenate([Q[k] for k in names], axis=1)
    point, reps = blocks.matched(row, partner, columns)
    rec = np.array([p["rec"] for p in roster])
    without = {int(r): _over_pairs(row[m], columns[m]) for r in sorted(set(rec[ok].tolist()))
               if (m := (rec[row] != r) & (rec[partner] != r)).any()}
    split = ("T", "T_x", "T_D") if modelled else ("D_recorded",)
    for e, name in enumerate(EVENTS):
        at = {k: c * ne + e for c, k in enumerate(names)}
        d = {k: estimate(point[c], reps[:, c]) for k, c in at.items()}
        hit = R[..., e] > 0
        n_pairs = len(set(map(tuple, combos[hit][:, :2].tolist())))
        n_blocks = len(set(blocks.block[combos[hit][:, 2]].tolist()))
        d["recorded_positive_combinations"], d["recorded_positive_blocks"] = n_pairs, n_blocks
        d["supported"] = bool(out["matched_pairs"] >= MIN_SHARE * len(ok) and out["matched_blocks"] >= MIN_SHARE * ok_blocks
                              and n_pairs >= MIN_EVENT_PAIRS and n_blocks >= MIN_EVENT_BLOCKS)
        d["without_recording"] = {r: {k: float(v[at[k]]) for k in split} for r, v in without.items()}
        if modelled:
            d["pairing_share"] = _share(point[at["T_D"]], point[at["T"]], reps[:, at["T_D"]], reps[:, at["T"]])
            d["reading"] = ("not enough support" if not d["supported"] else
                            "no difference detected" if not _excludes_zero(d["T"]["ci95"]) else
                            _reading(d["pairing_share"]["ci95"], "post-swap dominated", "pairing-dominated", "undetermined"))
            n, c = M[:, :, 0, e], M[:, :, 2, e]
            r, s = NR[:, e, None], CR[:, e, None]
            seeds = [_over_pairs(row, v) for v in (n - r, c - s, (n - c) - (r - s))]
            d["by_checkpoint"] = [dict(zip(split, map(float, v))) for v in zip(*seeds)]
        out["events"][name] = d
    return out


def variants(roster, terms: dict, blocks: Blocks) -> dict:
    """Sensitivity of the decomposition to overlapping information, truncated records and the length of the blocks."""
    P, Q = ([roster[i] for i in terms[k]] for k in ("row", "partner"))
    same = np.array([p["rec"] == q["rec"] for p, q in zip(P, Q)], bool)
    vehicle = same & np.array([bool(set(p["ids"]) & set(q["ids"])) for p, q in zip(P, Q)], bool)
    overlap = same & np.array([abs(p["frame"] - q["frame"]) <= WINDOW for p, q in zip(P, Q)], bool)
    short = np.array([min(p["samples"], q["samples"]) < T for p, q in zip(P, Q)], bool)
    out = {f"without comparisons {name}": decompose(roster, terms, blocks, ~drop) for name, drop in (
        ("that share a vehicle", vehicle), ("with overlapping windows", overlap), ("with a record that ends early", short))}
    for frames in (1600, 3200):
        out[f"blocks of {frames} frames"] = decompose(roster, terms, Blocks(roster, block=frames))
    return out


# ---------------------------------------------------------------------- displacement errors
def displacement(roster, windows, rollouts) -> dict:
    """Smallest average and final displacement error over the K draws, for the vehicles of the roster."""
    rows = sorted({r for p in roster for r in p["rows"]})
    truth, valid = windows["fut_pos"][rows, :T - 1].astype(float), windows["fut_valid"][rows, :T - 1].astype(bool)
    ade, fde = [], []
    for sim in rollouts:
        d = np.linalg.norm(np.asarray(sim[:, rows, :T - 1], float) - np.where(valid[..., None], truth, 0.0)[None], axis=-1)
        some, last = valid.any(1), valid[:, -1]
        ade.append(float((np.where(valid, d, 0.0).sum(-1)[:, some] / valid.sum(1)[some]).min(0).mean()))
        fde.append(float(d[:, last, -1].min(0).mean()))
    return dict(vehicles=len(rows), min_ade_m=float(np.mean(ade)), min_fde_m=float(np.mean(fde)))


def evaluate(roster, windows, junction, rollouts=(), rules=(PRIMARY,), sensitivity: bool = False) -> dict:
    """Everything reported for one site and one model; without rollouts, everything reported for the recordings."""
    blocks = Blocks(roster)
    occ = Occupancies(roster, windows, junction, rollouts)
    out = dict(checkpoints=len(rollouts), draws=len(rollouts[0]) if len(rollouts) else 0,
               frequencies=frequencies(roster, occ, blocks), swaps={})
    for rule in rules:
        terms = comparisons(roster, occ, blocks, rule)
        out["swaps"][rule] = decompose(roster, terms, blocks)
        if rule == PRIMARY:
            if sensitivity:
                out["sensitivity"] = variants(roster, terms, blocks)
            if len(rollouts):
                matched = sorted(set(terms["row"].tolist()))
                paths = {r: generated_paths(windows, rollouts, r) for i in matched for r in roster[i]["rows"]}
                out["single_vehicles"] = vehicles.describe(roster, windows, junction, paths, matched, blocks)
    if len(rollouts):
        out["displacement"] = displacement(roster, windows, rollouts)
    return out
