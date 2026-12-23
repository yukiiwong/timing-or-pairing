"""Scene windows from the inD recordings: 3 s of history and 4.8 s of future for every road user at an origin.

A set of windows is a dict of arrays.  Per window: rec_id, frame (of the origin) and offsets, so that window w holds
the agent rows offsets[w]:offsets[w + 1].  Per agent row: agent_id, type (0 car, truck or bus; 1 pedestrian;
2 bicycle), shape (length, width), hist_pos (15, 2), hist_head (15), hist_valid (15), vel0 (2), fut_pos (24, 2) and
fut_valid (24).  Positions are in the local metric frame of the recording and headings in radians.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

NH, NF = 15, 24
STEP = 5                 # recording frames per sample: 25 Hz -> 5 Hz
AGENT_TYPES = {"car": 0, "truck_bus": 0, "pedestrian": 1, "bicycle": 2}
PARKED = 0.5             # m/s; a track that never moves faster is a parked vehicle and is left out
WINDOW_KEYS = ("rec_id", "frame")
AGENT_KEYS = ("agent_id", "type", "shape", "hist_pos", "hist_head", "hist_valid", "vel0", "fut_pos", "fut_valid")


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def recording_meta(data_dir, rec: int) -> dict:
    r = _rows(Path(data_dir) / f"{rec:02d}_recordingMeta.csv")[0]
    return dict(location=int(r["locationId"]), frame_rate=float(r["frameRate"]),
                utm_origin=(float(r["xUtmOrigin"]), float(r["yUtmOrigin"])))


def read_tracks(data_dir, rec: int) -> dict:
    """All tracks of a recording at 25 Hz, stored one after the other: track i has the rows row[i]:row[i] + count[i]."""
    data_dir = Path(data_dir)
    meta = recording_meta(data_dir, rec)
    if abs(meta["frame_rate"] - 25.0) > 1e-9:
        raise ValueError(f"recording {rec}: expected 25 frames per second, got {meta['frame_rate']}")
    path = data_dir / f"{rec:02d}_tracks.csv"
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    names = ("trackId", "frame", "xCenter", "yCenter", "heading", "xVelocity", "yVelocity")
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=[header.index(n) for n in names], ndmin=2)
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    track, frame = a[:, 0].astype(int), a[:, 1].astype(int)
    info = _rows(data_dir / f"{rec:02d}_tracksMeta.csv")
    n = 1 + max(int(r["trackId"]) for r in info)
    count = np.bincount(track, minlength=n)
    row = np.cumsum(count) - count
    start = np.zeros(n, int)
    start[count > 0] = frame[row[count > 0]]
    if not np.array_equal(frame, start[track] + np.arange(len(frame)) - row[track]):
        raise ValueError(f"recording {rec}: a track has missing or repeated frames")
    top = np.zeros(n)
    np.maximum.at(top, track, np.hypot(a[:, 5], a[:, 6]))
    kind, shape = np.full(n, -1), np.zeros((n, 2))
    for r in info:
        t = int(r["trackId"])
        shape[t] = float(r["length"]), float(r["width"])
        if top[t] >= PARKED:
            kind[t] = AGENT_TYPES.get(r["class"], -1)
    return dict(meta, rec=rec, row=row, count=count, start=start, type=kind, shape=shape, pos=a[:, 2:4],
                head=np.radians(a[:, 4]), vel=a[:, 5:7])


def cut_windows(tracks: dict, stride: int = 25, origins=None) -> dict:
    """One window at every frame in `origins`, by default every `stride` frames once a full history fits."""
    row, count, start = tracks["row"], tracks["count"], tracks["start"]
    if origins is None:
        first = -(-(NH - 1) * STEP // stride) * stride
        origins = range(first, int((start + count).max()), stride)
    out = {k: [] for k in WINDOW_KEYS + AGENT_KEYS}
    offsets = [0]
    for frame in origins:
        ids = np.flatnonzero((start <= frame) & (frame < start + count) & (tracks["type"] >= 0))
        if not len(ids):
            continue
        k = frame - start[ids][:, None] + STEP * np.arange(1 - NH, NF + 1)[None]          # (agents, history + future)
        valid = (k >= 0) & (k < count[ids][:, None])
        at = (row[ids][:, None] + k)[valid]
        pos, head = np.full(k.shape + (2,), np.nan), np.full(k.shape, np.nan)
        pos[valid], head[valid] = tracks["pos"][at], tracks["head"][at]
        new = dict(rec_id=[tracks["rec"]], frame=[frame], agent_id=ids, type=tracks["type"][ids], shape=tracks["shape"][ids],
                   hist_pos=pos[:, :NH], hist_head=head[:, :NH], hist_valid=valid[:, :NH],
                   vel0=tracks["vel"][row[ids] + k[:, NH - 1]], fut_pos=pos[:, NH:], fut_valid=valid[:, NH:])
        for name, v in new.items():
            out[name].append(v)
        offsets.append(offsets[-1] + len(ids))
    return dict({k: np.concatenate(v) for k, v in out.items()}, offsets=np.array(offsets))


def read_origins(path) -> dict[int, list[int]]:
    """Forecast origins from a CSV file with the columns recording and frame."""
    out = {}
    for r in _rows(path):
        out.setdefault(int(r["recording"]), []).append(int(r["frame"]))
    return {rec: sorted(frames) for rec, frames in out.items()}


def join(parts) -> dict:
    parts = list(parts)
    out = {k: np.concatenate([p[k] for p in parts]) for k in WINDOW_KEYS + AGENT_KEYS}
    sizes = np.concatenate([np.diff(p["offsets"]) for p in parts])
    out["offsets"] = np.r_[0, np.cumsum(sizes)]
    return out


def select(windows: dict, index) -> dict:
    """The windows with the given indices, in that order."""
    index = np.asarray(index, int)
    o = windows["offsets"]
    rows = np.concatenate([np.arange(o[w], o[w + 1]) for w in index])
    out = {k: windows[k][index] for k in WINDOW_KEYS}
    out.update({k: windows[k][rows] for k in AGENT_KEYS})
    out["offsets"] = np.r_[0, np.cumsum(np.diff(o)[index])]
    return out
