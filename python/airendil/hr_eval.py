"""Heart rate from 8 s windows, scored against Apple Watch beats per 30 s segment.

Each 8 s window gives an autocorrelation (of the model's beat probability, or of the
8 cardiac-band subcarriers for the DSP baseline B0). The autocorrelations of the windows
that end inside a 30 s segment are averaged, and the strongest peak between 40 and
150 bpm gives the heart rate. Reference: 60 / median watch beat interval in the segment.

    python3 -m airendil.hr_eval --data ../data/raw --ckpt ../models/checkpoints/B2_day1.pt
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

from . import frontend as fe
from .dataset import day_of, prepare_session

SEG = int(30 * fe.FS)
LAG_MIN, LAG_MAX = int(0.4 * fe.FS), int(1.5 * fe.FS)      # 150 .. 40 bpm
EDGE = 65


def acf(sig):
    """sig [C, T] -> mean normalised autocorrelation over channels, lags 0..LAG_MAX."""
    x = sig - sig.mean(-1, keepdims=True)
    x = x / (x.std(-1, keepdims=True) + 1e-9)
    n = x.shape[-1]
    f = np.fft.rfft(x, 2 * n, axis=-1)
    r = np.fft.irfft(f * np.conj(f), axis=-1)[..., :LAG_MAX + 1] / n
    return r.mean(0)


def hr_from_acf(r):
    seg = r[LAG_MIN:LAG_MAX + 1]
    k = int(np.argmax(seg)) + LAG_MIN
    half = k // 2
    if half >= LAG_MIN and r[half - 2:half + 3].max() >= 0.8 * r[k]:
        k = half - 2 + int(np.argmax(r[half - 2:half + 3]))
    if 1 <= k < len(r) - 1:                                   # parabolic refinement
        a, b, c = r[k - 1], r[k], r[k + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
        k = k + float(np.clip(d, -0.5, 0.5))
    return 60.0 * fe.FS / k


def segments(d):
    ends = d["ends"]
    lo, hi = int(ends[0]), int(ends[-1])
    out = []
    for a, b in d["cov_grid"]:
        a, b = max(int(a) + 300, lo), min(int(b) - 300, hi)
        for s in range(a, b - SEG + 1, SEG):
            out.append((s, s + SEG))
    return out


@torch.no_grad()
def window_acfs(model, d, variant):
    X, A = d["X"], d["A"]
    if variant == "B0":
        return np.stack([acf(x[:, EDGE:-EDGE]) for x in X])
    out = []
    for i in range(0, len(X), 32):
        p = torch.sigmoid(torch.as_tensor(model(torch.tensor(X[i:i + 32]), torch.tensor(A[i:i + 32])))).numpy()
        out += [acf(q[None, EDGE:-EDGE]) for q in p]
    return np.stack(out)


def evaluate(model, d, variant):
    R = window_acfs(model, d, variant)
    beats = np.sort(d["beats_grid"])
    errs, rows = [], []
    for a, b in segments(d):
        sel = (d["ends"] > a) & (d["ends"] <= b)
        bb = beats[(beats >= a) & (beats < b)]
        if sel.sum() < 10 or len(bb) < 10:
            continue
        ibi = np.diff(bb) / fe.FS
        ref = 60.0 / np.median(ibi[ibi < 2.0])
        est = hr_from_acf(R[sel].mean(0))
        errs.append(abs(est - ref)); rows.append((a / fe.FS, ref, est))
    e = np.array(errs)
    return {"hr_mae_bpm": float(e.mean()) if len(e) else float("nan"),
            "hr_within5": float((e <= 5).mean()) if len(e) else float("nan"),
            "n_seg": int(len(e)), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/raw")
    ap.add_argument("--ckpt", help="torch checkpoint; omit for B0")
    ap.add_argument("--days", default="", help="comma list of days to score (default: the ckpt's test_day)")
    args = ap.parse_args()
    model, variant, days = None, "B0", None
    if args.ckpt:
        from .model import build
        ck = torch.load(args.ckpt)
        model = build(ck["cfg"]); model.load_state_dict(ck["state"]); model.eval()
        variant = ck.get("variant", "B2")
        days = {ck.get("test_day")}
    if args.days:
        days = {int(x) for x in args.days.split(",")}
    for p in sorted(glob.glob(os.path.join(args.data, "day*_s*.bin"))):
        if day_of(p) == 0 or (days and day_of(p) not in days):
            continue
        d = prepare_session(p, hop=100, verbose=False)
        if d is None:
            continue
        r = evaluate(model, d, variant)
        print(f"{variant} {os.path.basename(p)}: HR MAE {r['hr_mae_bpm']:.1f} bpm, "
              f"{100 * r['hr_within5']:.0f}% within 5 bpm, {r['n_seg']} segments")


if __name__ == "__main__":
    main()
