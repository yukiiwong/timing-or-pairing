"""Command line: python -m timing_or_pairing demo | zones | prepare | train | generate | evaluate"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import analysis, windows as win
from .junction import Junction
from .lanelet import read_lanes
from .roster import add_outcomes, build_roster, keep_used

ROLLOUT_KEYS = ("rec_id", "frame", "offsets", "agent_id")


def dump(path, obj):
    def plain(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    Path(path).write_text(json.dumps(obj, indent=1, default=plain, allow_nan=False), encoding="utf-8")


def read_windows(a):
    origins = win.read_origins(a.origins) if a.origins else {}
    return win.join(win.cut_windows(win.read_tracks(a.data, r), a.stride, origins.get(r)) for r in a.recordings)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def site(folder):
    """(junction, windows, roster) of a folder written by `prepare`."""
    folder = Path(folder)
    info = json.loads((folder / "site.json").read_text(encoding="utf-8"))
    return Junction(read_lanes(info["map"], info["utm_origin"])), load_npz(folder / "windows.npz"), info["roster"]


def zones(a):
    origins = {win.recording_meta(a.data, r)["utm_origin"] for r in a.recordings}
    if len(origins) != 1:
        raise SystemExit("the recordings do not share one coordinate origin; use one site at a time")
    junction = Junction(read_lanes(a.map, origins.pop()))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dump(Path(a.out) / "zones.json", junction.summary())
    (Path(a.out) / "zones.svg").write_text(junction.svg(), encoding="utf-8")
    print(json.dumps({k: v for k, v in junction.summary().items() if k != "zone_list"}))
    return junction


def prepare(a):
    """Zones, roster and the windows that the roster needs.  No recorded outcome is looked at."""
    junction = zones(a)
    w = read_windows(a)
    roster, small, _ = keep_used(build_roster(w, junction), w)
    np.savez_compressed(Path(a.out) / "windows.npz", **small)
    dump(Path(a.out) / "site.json", dict(map=str(Path(a.map).resolve()), recordings=a.recordings, roster=roster,
                                         utm_origin=win.recording_meta(a.data, a.recordings[0])["utm_origin"]))
    print(f"{len(roster)} candidate pairs in {len(small['frame'])} windows")


def train(a):
    from . import generators
    net = generators.train(a.kind, read_windows(a), a.seed, a.origin, a.epochs, device=a.device)
    generators.save(net, a.out, a.seed)


def generate(a):
    from . import generators
    w = load_npz(Path(a.site) / "windows.npz")
    sim = generators.generate(generators.load(a.checkpoint, a.device), w, a.draws, a.seed, a.origin, device=a.device)
    np.savez_compressed(a.out, sim=sim.astype(np.float32), **{k: w[k] for k in ROLLOUT_KEYS})


def evaluate(a):
    junction, w, roster = site(a.site)
    rollouts = []
    for path in a.rollouts:
        z = load_npz(path)
        if not all(np.array_equal(z[k], w[k]) for k in ROLLOUT_KEYS):
            raise SystemExit(f"{path}: windows or agents differ from the site")
        rollouts.append(z["sim"])
    add_outcomes(roster, w, junction)
    result = analysis.evaluate(roster, w, junction, rollouts, rules=tuple(analysis.RULES), sensitivity=True)
    dump(a.out, dict(site=str(a.site), rollouts=[Path(p).name for p in a.rollouts], **result))
    show(result)


def show(r):
    """Main numbers of a result as text."""
    f, s = r["frequencies"], r["swaps"][analysis.PRIMARY]

    def text(e):
        lo, hi = e["ci95"]
        return "undefined" if e["point"] is None or lo is None else f"{e['point']:.2f} [{lo:.2f}, {hi:.2f}]"

    print(f"{f['pairs']} pairs, {f['evaluable']} evaluable; {s['matched_pairs']} matched, {s['comparisons']} comparisons")
    for name in ("SIM", "G", "E2"):
        e = f["events"][name]
        print(f"  {name:4s}" + "".join(f"  {k} {text(e[k + '_pct'])} %" for k in ("recorded", "native", "repaired") if k + "_pct" in e))
    if s["events"]:
        d = s["events"]["SIM"]
        print("  simultaneous occupancy in matched swaps: "
              + ", ".join(f"{k} {text(d[k])}" for k in ("D_recorded", "D_model", "T", "T_x", "T_D") if k in d))
        print(f"  pairing share {text(d['pairing_share'])}: {d['reading']}" if "reading" in d else
              f"  support for a decomposition: {'yes' if d['supported'] else 'no'}")


def demo(a):
    """Three synthetic models whose bias is known; no data needed."""
    from . import synthetic
    for title, world in (("draws without the reaction of the recorded traffic", dict(yields="recorded")),
                         ("draws that never enter the junction", dict(stops=True)), ("a correct model", dict())):
        junction, w, rollouts = synthetic.scenes(n=300, **world)
        print(title)
        show(analysis.evaluate(add_outcomes(build_roster(w, junction), w, junction), w, junction, rollouts))


def main():
    p = argparse.ArgumentParser(prog="timing_or_pairing", description=__doc__)
    sub = p.add_subparsers(required=True)

    def command(f, *names, **more):
        c = sub.add_parser(f.__name__, help=(f.__doc__ or "").split("\n")[0])
        c.set_defaults(run=f)
        for n in names:
            c.add_argument("--" + n, required=True, **more.get(n, {}))
        return c

    many = dict(type=int, nargs="+")
    command(demo)
    command(zones, "data", "map", "recordings", "out", recordings=many)
    q = command(prepare, "data", "map", "recordings", "out", recordings=many)
    t = command(train, "data", "recordings", "kind", "seed", "out", recordings=many, seed=dict(type=int))
    t.add_argument("--epochs", type=int, default=18)
    for c in (q, t):
        c.add_argument("--stride", type=int, default=25, help="frames between two forecast origins")
        c.add_argument("--origins", help="CSV file with the columns recording and frame, instead of --stride")
    g = command(generate, "site", "checkpoint", "out")
    g.add_argument("--draws", type=int, default=8)
    g.add_argument("--seed", type=int, default=1000)
    for c in (t, g):
        c.add_argument("--origin", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                       help="point of the recording frame that the generator uses as its origin")
        c.add_argument("--device", default="cpu")
    command(evaluate, "site", "out").add_argument("--rollouts", nargs="*", default=[], help="one file per checkpoint")
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
