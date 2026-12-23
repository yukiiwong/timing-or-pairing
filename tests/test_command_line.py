"""The whole chain on inD-format files written from a synthetic junction."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from test_geometry_events import write_map
from timing_or_pairing import generators, synthetic

ROOT = Path(__file__).resolve().parent.parent


def write_recording(folder, n=40):
    """n scenes one after the other in one recording at 25 Hz, 12 s apart."""
    _, w, _ = synthetic.scenes(n=n, checkpoints=1, draws=1, yields="recorded")
    past, future = np.arange(-14, 1) * 0.2, np.arange(1, 25) * 0.2
    tracks, meta = [], []
    for r in range(2 * n):
        origin = 300 * (r // 2) + 75
        xy = np.concatenate([w["hist_pos"][r], w["fut_pos"][r]])
        frames = np.arange(origin - 70, origin + 121)
        t = (frames - origin) / 25.0
        x, y = (np.interp(t, np.r_[past, future], xy[:, c]) for c in range(2))
        vx, vy = np.gradient(x, 0.04), np.gradient(y, 0.04)
        moving = np.hypot(vx, vy) > 1e-6
        h = np.degrees(np.where(moving, np.arctan2(vy, vx), w["hist_head"][r, -1])) % 360
        tracks += [[7, r, f, k, *v, 1.8, 4.5] for k, (f, v) in enumerate(zip(frames, np.c_[x, y, h, vx, vy].tolist()))]
        meta.append([7, r, frames[0], frames[-1], len(frames), 1.8, 4.5, "car"])
    for name, head, rows in (
            ("tracks", "recordingId,trackId,frame,trackLifetime,xCenter,yCenter,heading,xVelocity,yVelocity,width,length", tracks),
            ("tracksMeta", "recordingId,trackId,initialFrame,finalFrame,numFrames,width,length,class", meta),
            ("recordingMeta", "recordingId,locationId,frameRate,xUtmOrigin,yUtmOrigin", [[7, 1, 25, 295000.0, 5628000.0]])):
        with open(folder / f"07_{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows([head.split(",")] + rows)


def test_command_line():
    d = Path(tempfile.mkdtemp())
    write_recording(d)
    write_map(d / "map.osm", (295000.0, 5628000.0))

    def run(*words):
        p = subprocess.run([sys.executable, "-B", "-m", "timing_or_pairing", *map(str, words)], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-1500:]
        return p.stdout

    run("prepare", "--data", d, "--map", d / "map.osm", "--recordings", 7, "--out", d / "site")
    info = json.loads((d / "site" / "site.json").read_text())
    assert 25 <= len(info["roster"]) <= 40 and (d / "site" / "zones.svg").read_text().startswith("<svg")
    assert not any(k in p for p in info["roster"] for k in ("gap", "evaluable"))
    files = []
    for seed in (1, 2):
        net = generators.train("cvae", synthetic.scenes(n=40, checkpoints=1, draws=1)[1], seed=seed, epochs=10, batch=16)
        generators.save(net, d / f"{seed}.pt", seed)
        files.append(d / f"{seed}.npz")
        run("generate", "--site", d / "site", "--checkpoint", d / f"{seed}.pt", "--out", files[-1])
    only = run("evaluate", "--site", d / "site", "--out", d / "recorded.json")
    assert "recorded" in only and "native" not in only and json.loads((d / "recorded.json").read_text())["checkpoints"] == 0
    origins = d / "origins.csv"
    origins.write_text("recording,frame\n" + "".join(f"7,{300 * k + 77}\n" for k in range(40)))
    run("prepare", "--data", d, "--map", d / "map.osm", "--recordings", 7, "--out", d / "shifted", "--origins", origins)
    assert {p["frame"] % 300 for p in json.loads((d / "shifted" / "site.json").read_text())["roster"]} == {77}
    text = run("evaluate", "--site", d / "site", "--rollouts", *files, "--out", d / "result.json")
    r = json.loads((d / "result.json").read_text())
    assert r["checkpoints"] == 2 and r["draws"] == 8 and set(r["frequencies"]["events"]) == {"SIM", "G", "E2", "E1"}
    assert r["frequencies"]["events"]["SIM"]["recorded_pairs"] == 0 and "evaluable" in text
