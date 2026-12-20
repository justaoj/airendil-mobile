"""Before/after optimization on the real recordings, leave-one-day-out.

For each fold checkpoint (B2_day<d>.pt, trained without day d): prune (structured 75/50/25%
kept, unstructured 50% as control) with fine-tuning on the training days, export fp32 / dyn8 /
int8 LiteRT models, and score every .tflite on the held-out day: heart-rate error per 30 s
against the Apple Watch, size, and median CPU latency (1 thread). A fixed-rate guess (median
training-day heart rate) is scored as a control.

    cd python && python3 analysis/optimize_real.py --data ../data/raw --ckpts ../models/checkpoints --out ../results
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from airendil.dataset import day_of, load_dir, prepare_session          # noqa: E402
from airendil.export import LiteRTModel, export_one                     # noqa: E402
from airendil.hr_eval import evaluate                                    # noqa: E402
from airendil.model import build, count_macs, count_params              # noqa: E402
from airendil.prune import sweep                                         # noqa: E402
from airendil.train import make_arrays                                   # noqa: E402

KEEP_NAMES = {1.0: "dense", 0.75: "s75", 0.5: "s50", 0.25: "s25"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/raw")
    ap.add_argument("--ckpts", default="../models/checkpoints")
    ap.add_argument("--variant", default="B2")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--models", default="../models/real")
    ap.add_argument("--ft-epochs", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(args.models, exist_ok=True)
    train_data = load_dir(args.data, hop=50)
    rows = []
    for ck_path in sorted(glob.glob(os.path.join(args.ckpts, f"{args.variant}_day*.pt"))):
        ck = torch.load(ck_path)
        day = ck["test_day"]
        m = build(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
        tr = [d for d in train_data.values() if int(d["day"]) != day]
        X, A, Y = make_arrays(tr, args.variant)
        tests = {os.path.basename(p)[:-4]: prepare_session(p, hop=100, verbose=False)
                 for p in sorted(glob.glob(os.path.join(args.data, "day*_s*.bin"))) if day_of(p) == day}
        tests = {k: v for k, v in tests.items() if v is not None}
        # control: fixed heart rate = median watch HR of the training days
        tr_hr = []
        for d in tr:
            b = np.sort(d["beats_grid"]); ibi = np.diff(b) / 100.0
            tr_hr.append(60.0 / np.median(ibi[ibi < 2.0]))
        const = float(np.median(tr_hr))
        print(f"fold day{day}: {len(X)} training windows, tests {list(tests)}, fixed guess {const:.1f} bpm", flush=True)
        variants = {}
        res = sweep(m, X, A, Y, ft_epochs=args.ft_epochs, steps_per_level=1)
        for keep, (ms, mu) in res.items():
            variants[f"{KEEP_NAMES[keep]}"] = ms
            if keep == 0.5:
                variants["u50"] = mu
        calib_idx = np.random.default_rng(0).choice(len(X), min(200, len(X)), replace=False)
        calib = (X[calib_idx].numpy(), A[calib_idx].numpy())
        for vname, vm in variants.items():
            name = f"{args.variant}_day{day}_{vname}"
            p = os.path.join(args.models, name + ".pt")
            torch.save({"cfg": vm.cfg, "state": vm.state_dict(), "variant": args.variant, "test_day": day,
                        "kind": {"u50": "unstructured"}.get(vname, "structured" if vname != "dense" else "dense"),
                        "keep": {"dense": 1.0, "s75": 0.75, "s50": 0.5, "s25": 0.25, "u50": 0.5}[vname]}, p)
            paths = export_one(p, args.models, None, ("fp32", "dyn8", "int8"), calib)
            for q, tf in paths.items():
                lm = LiteRTModel(tf, threads=1)
                lat, lat95 = lm.latency_ms()
                ev = {k: evaluate(lm, d, args.variant) for k, d in tests.items()}
                errs = [abs(r[1] - r[2]) for e in ev.values() for r in e["rows"]]
                cerrs = [abs(r[1] - const) for e in ev.values() for r in e["rows"]]
                row = dict(fold=day, model=vname, quant=q, params_nonzero=count_params(vm, nonzero=True),
                           macs=count_macs(vm), file_kb=os.path.getsize(tf) / 1024, lat_ms=lat, lat95_ms=lat95,
                           hr_mae=float(np.mean(errs)), hr_w5=float(np.mean(np.array(errs) <= 5)),
                           const_mae=float(np.mean(cerrs)), const_w5=float(np.mean(np.array(cerrs) <= 5)),
                           n_seg=len(errs),
                           per_session={k: round(e["hr_mae_bpm"], 2) for k, e in ev.items()})
                rows.append(row)
                print(f"  {vname:5s} {q:4s} {row['file_kb']:6.0f} KB {lat:6.2f} ms  HR MAE {row['hr_mae']:.2f} "
                      f"w5 {row['hr_w5']:.2f}  {row['per_session']}", flush=True)
    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)
    with open(os.path.join(args.out, "tables", "optimization_real.json"), "w") as f:
        json.dump(rows, f, indent=1)
    keys = [k for k in rows[0] if k != "per_session"]
    with open(os.path.join(args.out, "tables", "optimization_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
