"""Session (.bin) -> training/eval windows, cached as .npz next to the recording."""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

from . import frontend as fe
from .proto import load_session
from .signals import coherent_go_no_go, dev_to_wall, packet_loss, resample_csi, wall_to_dev

LABEL_SIGMA = 4        # samples (40 ms)
SHIFT_B3 = 3000        # 30 s
MAX_LOSS = 0.10


def day_of(path):
    m = re.search(r"day(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def prepare_session(path, hop=50, verbose=True):
    """Returns a dict of windows for one recording, or None if it has no watch beats."""
    cache = path[:-4] + f".win{hop}.npz"
    side_beats = path[:-4] + ".beats.json"
    if not os.path.exists(side_beats):
        if verbose:
            print(f"{os.path.basename(path)}: no .beats.json (run airendil.watch), skipped")
        return None
    newest = max(os.path.getmtime(path), os.path.getmtime(side_beats))
    if os.path.exists(cache) and os.path.getmtime(cache) > newest:
        return dict(np.load(cache, allow_pickle=True))
    s = load_session(path)
    tg, amp, got = resample_csi(s.csi_t, s.csi_amp)
    a, b, lat95 = dev_to_wall(s)
    with open(side_beats) as f:
        wb = json.load(f)
    bdev = wall_to_dev(np.array(wb["beats_wall"]), a, b)
    cov_dev = [(wall_to_dev(c0, a, b), wall_to_dev(c1, a, b)) for c0, c1 in wb["coverage"]]
    covered = np.zeros(len(tg), bool)
    for c0, c1 in cov_dev:
        covered[(tg >= c0 + 1.0) & (tg <= c1 - 1.0)] = True
    # lag of the CSI chest event relative to the watch beat (also absorbs clock offset)
    bidx = np.round((bdev - tg[0]) * fe.FS).astype(int)
    bidx = bidx[(bidx > 100) & (bidx < len(tg) - 100)]
    bidx = bidx[covered[bidx]]
    gng = coherent_go_no_go(amp, bidx)
    delay = gng["delay_s"]
    beat_grid = (bdev + delay - tg[0]) * fe.FS
    y_full = np.zeros(len(tg), np.float32)
    kk = np.arange(-4 * LABEL_SIGMA, 4 * LABEL_SIGMA + 1)
    for bg in beat_grid:
        c = int(round(bg))
        idx = c + kk
        ok = (idx >= 0) & (idx < len(tg))
        y_full[idx[ok]] = np.maximum(y_full[idx[ok]], np.exp(-0.5 * ((idx[ok] - bg) / LABEL_SIGMA) ** 2))
    ends, Xs, As, Ys, Ls = [], [], [], [], []
    for end in range(fe.W - 1, len(tg), hop):
        lo = end - fe.W + 1
        if not covered[end - fe.WX + 1:end + 1].all():
            continue                                  # labels only where the watch saw every beat
        loss = 1.0 - got[lo:end + 1].mean()
        if loss > MAX_LOSS:
            continue
        X, A, _ = fe.frontend(amp[lo:end + 1])
        ends.append(end); Xs.append(X); As.append(A); Ys.append(y_full[end - fe.WX + 1:end + 1]); Ls.append(loss)
    if not ends:
        if verbose:
            print(f"{os.path.basename(path)}: no window fully inside watch coverage, skipped")
        return None
    ends = np.array(ends)
    cov_grid = np.array([[(c0 - tg[0]) * fe.FS, (c1 - tg[0]) * fe.FS] for c0, c1 in cov_dev]).reshape(-1, 2)
    out = dict(ends=ends, X=np.stack(Xs), A=np.stack(As), Y=np.stack(Ys), loss=np.array(Ls),
               beats_grid=beat_grid, cov_grid=cov_grid, t0=tg[0], delay=delay, gng_z=gng["z"],
               gng_p=gng["p"], host_lat95_ms=lat95, pkt_loss=packet_loss(s.csi_seq), day=day_of(path))
    side = path[:-4] + ".json"
    if os.path.exists(side):
        with open(side) as f:
            segs = json.load(f).get("segments", [])
        out["segments"] = np.array(json.dumps(segs))
    np.savez_compressed(cache, **out)
    if verbose:
        print(f"{os.path.basename(path)}: {len(ends)} windows, CSI-vs-watch lag {delay * 1e3:+.0f} ms, "
              f"z={gng['z']:.1f} p={gng['p']:.3f}, covered {covered.mean() * 100:.0f}%, loss={out['pkt_loss']:.3f}")
    return out


def b3_anchor(d):
    """Anchor taken from the window 30 s earlier (same statistics, broken timing)."""
    ends = d["ends"]
    pos = {e: i for i, e in enumerate(ends)}
    idx = np.array([pos.get(e - SHIFT_B3, -1) for e in ends])
    ok = idx >= 0
    return ok, idx


def load_dir(data_dir, hop=50):
    paths = [p for p in sorted(glob.glob(os.path.join(data_dir, "day*_s*.bin"))) if day_of(p) > 0]   # day0 = tests
    out = {p: prepare_session(p, hop) for p in paths}
    return {p: d for p, d in out.items() if d is not None}
