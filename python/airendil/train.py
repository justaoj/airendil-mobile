"""Train and evaluate B0-B3 with leave-one-day-out splits.

    python3 -m airendil.train --data ../data/raw --variant B2 --epochs 20
    python3 -m airendil.train --data ../data/raw --all-variants      # B0..B3, every fold

Windows are never shuffled across the split: each fold holds out one recording day
(two sessions). Training windows overlap (0.5 s hop); evaluation runs the app's
streaming loop (1 s hop, decoder with commit lag) on the held-out sessions.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import find_peaks

from . import frontend as fe
from .dataset import b3_anchor, load_dir, prepare_session
from .decoder import BeatDecoder, Prior
from .model import BeatTCN

MATCH = 10          # samples = 100 ms
DEV = "cpu"


def make_arrays(sessions, variant):
    Xs, As, Ys = [], [], []
    for d in sessions:
        X, A, Y = d["X"], d["A"], d["Y"]
        if variant == "B3":
            ok, idx = b3_anchor(d)
            X, Y, A = X[ok], Y[ok], A[idx[ok]]
        Xs.append(X); As.append(A); Ys.append(Y)
    return (torch.tensor(np.concatenate(Xs)), torch.tensor(np.concatenate(As)),
            torch.tensor(np.concatenate(Ys)))


def augment(X, A, gen):
    B = X.shape[0]
    X = X * (0.7 + 0.6 * torch.rand(B, 1, 1, generator=gen))
    X = X + 0.1 * torch.randn(X.shape, generator=gen)
    return X, A


def train_model(model, X, A, Y, epochs=20, lr=2e-3, bs=64, seed=0, masks=None, log=True):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = X.shape[0]
    pos_w = torch.tensor(5.0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            xb, ab = augment(X[j], A[j], gen)
            logit = model(xb, ab)
            # ignore 0.65 s at each edge, where the receptive field runs past the window
            loss = F.binary_cross_entropy_with_logits(logit[:, 65:-65], Y[j][:, 65:-65], pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
            if masks is not None:
                with torch.no_grad():
                    for p, m in masks.items():
                        p.mul_(m)
            tot += loss.item() * len(j)
        sched.step()
        if log and (ep % 5 == 4 or ep == epochs - 1):
            print(f"  epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
    return model


# ------------------------------------------------------------------ evaluation
def match_beats(det, ref, tol=MATCH):
    det, ref = np.sort(np.asarray(det)), np.sort(np.asarray(ref))
    used = np.zeros(len(ref), bool)
    pairs = []
    for d in det:
        if len(ref) == 0:
            break
        k = np.searchsorted(ref, d)
        best, bk = tol + 1, -1
        for c in (k - 1, k):
            if 0 <= c < len(ref) and not used[c] and abs(ref[c] - d) < best:
                best, bk = abs(ref[c] - d), c
        if bk >= 0 and best <= tol:
            used[bk] = True
            pairs.append((d, ref[bk]))
    tp = len(pairs)
    sens = tp / max(len(ref), 1)
    ppv = tp / max(len(det), 1)
    f1 = 2 * sens * ppv / max(sens + ppv, 1e-9)
    return sens, ppv, f1, pairs


def ibi_mae(pairs):
    pairs = sorted(pairs)
    e = []
    for (d0, r0), (d1, r1) in zip(pairs[:-1], pairs[1:]):
        ri = (r1 - r0) / fe.FS
        if ri < 2.2:
            e.append(abs((d1 - d0) - (r1 - r0)) / fe.FS)
    return float(np.mean(e) * 1e3) if e else float("nan")


def hr_err(det, ref, lo, hi, seg=3000):
    errs = []
    for a in range(lo, hi - seg + 1, seg):
        def hr(x):
            x = np.sort(np.asarray(x)); x = x[(x >= a) & (x < a + seg)]
            if len(x) < 3:
                return np.nan
            return 60.0 / np.median(np.diff(x) / fe.FS)
        h1, h2 = hr(det), hr(ref)
        if np.isfinite(h1) and np.isfinite(h2):
            errs.append(abs(h1 - h2))
    return errs


@torch.no_grad()
def stream_eval(model, d, variant, prior):
    """Run the app loop on one session: one window per second, decode, commit."""
    ends = d["ends"]
    X, A = d["X"], d["A"]
    if variant == "B3":
        ok, idx = b3_anchor(d)
        ends, X, A = ends[ok], X[ok], A[idx[ok]]
    ref = np.round(d["beats_grid"]).astype(int)
    dec = BeatDecoder(prior, use_rsa=(variant == "B2"))
    det = []
    if variant == "B0":
        last = -10 ** 9
        for e, x in zip(ends, X):
            env = np.convolve((x ** 2).mean(0), np.ones(5) / 5, mode="same")
            pk, _ = find_peaks(env, distance=40, prominence=0.3 * np.std(env))
            for p in pk:
                g = e - fe.WX + 1 + p
                if e - 200 < g <= e - 100 and g - last > 33:
                    det.append(g); last = g
    else:
        model.eval()
        for i in range(0, len(ends), 32):
            p = torch.sigmoid(model(torch.tensor(X[i:i + 32]), torch.tensor(A[i:i + 32]))).numpy()
            for j in range(len(p)):
                k = i + j
                phi = np.arctan2(A[k, 0], A[k, 1])
                new, _ = dec.step(p[j], phi, A[k, 4], int(ends[k]))
                det.extend(new)
    # score only inside watch coverage, away from its edges and from the session ends
    lo, hi = int(ends[0] - fe.WX) + 130, int(ends[-1] - 200)
    segs = [(max(int(a) + 300, lo), min(int(b) - 300, hi)) for a, b in d["cov_grid"]]
    segs = [(a, b) for a, b in segs if b - a > 1000]
    inside = lambda x: any(a <= x <= b for a, b in segs)
    refw = np.array([r for r in ref if inside(r)], int)
    detw = np.array([b for b in det if inside(b)], int)
    sens, ppv, f1, pairs = match_beats(detw, refw)
    hr = [e for a, b in segs for e in hr_err(detw, refw, a, b)]
    return dict(sens=sens, ppv=ppv, f1=f1, ibi_mae_ms=ibi_mae(pairs),
                hr_err_bpm=float(np.mean(hr)) if hr else float("nan"),
                hr_within5=float(np.mean(np.array(hr) <= 5)) if hr else float("nan"),
                n_hr=len(hr), n_ref=int(len(refw)), n_det=int(len(detw)))


def new_model(variant):
    return BeatTCN(use_anchor=(variant in ("B2", "B3")))


def run_fold(data, test_day, variant, epochs, prior, save_dir=None, seed=0):
    tr = [d for p, d in data.items() if int(d["day"]) != test_day]
    te = {p: d for p, d in data.items() if int(d["day"]) == test_day}
    model = new_model(variant if variant != "B0" else "B1")
    if variant != "B0":
        X, A, Y = make_arrays(tr, variant)
        print(f"[{variant}] fold day{test_day}: {len(X)} training windows")
        torch.manual_seed(seed)
        train_model(model, X, A, Y, epochs=epochs, seed=seed)
    res = {}
    for p, d in te.items():
        ev = prepare_session(p, hop=100, verbose=False)
        res[os.path.basename(p)] = stream_eval(model, ev, variant, prior)
    if save_dir and variant != "B0":
        os.makedirs(save_dir, exist_ok=True)
        torch.save({"cfg": model.cfg, "state": model.state_dict(), "variant": variant,
                    "test_day": test_day}, os.path.join(save_dir, f"{variant}_day{test_day}.pt"))
    return model, res


def summarize(results):
    keys = ["sens", "ppv", "f1", "ibi_mae_ms", "hr_err_bpm", "hr_within5"]
    return {k: float(np.nanmean([r[k] for r in results])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/raw")
    ap.add_argument("--variant", default="B2", choices=["B0", "B1", "B2", "B3"])
    ap.add_argument("--all-variants", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--prior", default="../models/prior.json")
    ap.add_argument("--out", default="../models/checkpoints")
    ap.add_argument("--final", action="store_true", help="also train on all days (for export)")
    ap.add_argument("--test-days", type=int, nargs="*", help="only these held-out days (default: every day)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    prior = Prior.load(args.prior) if os.path.exists(args.prior) else Prior()
    data = load_dir(args.data, hop=50)
    if not data:
        raise SystemExit(f"no day*_s*.bin in {args.data}")
    days = args.test_days or sorted({int(d["day"]) for d in data.values()})
    variants = ["B0", "B1", "B2", "B3"] if args.all_variants else [args.variant]
    report = {}
    for v in variants:
        allres = []
        for day in days:
            t = time.time()
            _, res = run_fold(data, day, v, args.epochs, prior, args.out)
            for k, r in res.items():
                print(f"  {v} {k}: F1={r['f1']:.3f} PPV={r['ppv']:.3f} Se={r['sens']:.3f} "
                      f"IBI={r['ibi_mae_ms']:.0f} ms HR={r['hr_err_bpm']:.2f} bpm ({time.time() - t:.0f}s)")
            allres += list(res.values())
        report[v] = summarize(allres)
        print(v, report[v])
        if args.final and v != "B0":
            X, A, Y = make_arrays(list(data.values()), v)
            m = train_model(new_model(v), X, A, Y, epochs=args.epochs)
            torch.save({"cfg": m.cfg, "state": m.state_dict(), "variant": v, "test_day": None},
                       os.path.join(args.out, f"{v}_final.pt"))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
