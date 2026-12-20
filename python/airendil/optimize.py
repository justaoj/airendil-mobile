"""Accuracy / latency / size before and after optimization (pruning, quantization).

    python3 -m airendil.optimize ../models/tflite --data ../data/raw --test-days 2 --out ../results

Evaluates every .tflite in the folder (fp32, dyn8, int8; dense and pruned) with the same
streaming loop the app runs, on the held-out days. Writes:
    results/tables/optimization.md, results/tables/optimization.csv
    results/figures/F7_optimization.png
Latency is the median single-window CPU time (1 thread) on this computer; the app's Bench
screen measures the same models on the phone.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import day_of, prepare_session
from .decoder import Prior
from .export import LiteRTModel
from .train import stream_eval, summarize

COLS = ["name", "variant", "kind", "keep", "quant", "params_nonzero", "macs", "file_kb",
        "lat_ms", "lat95_ms", "f1", "sens", "ppv", "ibi_mae_ms", "hr_err_bpm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("--data", default="../data/raw")
    ap.add_argument("--test-days", default="2")
    ap.add_argument("--prior", default="../models/prior.json")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    days = {int(d) for d in args.test_days.split(",")}
    prior = Prior.load(args.prior)
    sess = [p for p in sorted(glob.glob(os.path.join(args.data, "*.bin"))) if day_of(p) in days]
    evs = [e for e in (prepare_session(p, hop=100, verbose=False) for p in sess) if e is not None]
    print(f"test sessions: {[os.path.basename(p) for p in sess]} ({len(evs)} usable)")
    rows = []
    for tf in sorted(glob.glob(os.path.join(args.models, "*.tflite"))):
        side = json.load(open(tf[:-7] + ".json"))
        m = LiteRTModel(tf, threads=args.threads)
        lat, lat95 = m.latency_ms()
        met = summarize([stream_eval(m, e, side.get("variant") or "B2", prior) for e in evs]) if evs else {}
        r = dict(name=side["name"], variant=side.get("variant"), kind=side.get("kind"), keep=side.get("keep"),
                 quant=side.get("quant", "fp32"), params_nonzero=side["params_nonzero"], macs=side["macs"],
                 file_kb=side["file_bytes"] / 1024, lat_ms=lat, lat95_ms=lat95, **met)
        rows.append(r)
        side["metrics"] = met; side["lat_ms_host"] = lat
        json.dump(side, open(tf[:-7] + ".json", "w"), indent=1)
        print(f"{r['name']:32s} {r['file_kb']:6.0f} KB {lat:6.2f} ms  F1 {met.get('f1', float('nan')):.3f}  "
              f"HR err {met.get('hr_err_bpm', float('nan')):.1f} bpm")

    fd, td = os.path.join(args.out, "figures"), os.path.join(args.out, "tables")
    os.makedirs(fd, exist_ok=True); os.makedirs(td, exist_ok=True)
    with open(os.path.join(td, "optimization.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    base = next((r for r in rows if r["quant"] == "fp32" and r["keep"] == 1.0 and r["variant"] == "B2"), rows[0])
    with open(os.path.join(td, "optimization.md"), "w") as f:
        f.write(f"# Optimization: test days {sorted(days)}, {len(evs)} sessions\n\n")
        f.write("Latency: median per 8 s window, CPU, 1 thread, host computer. Ratios vs "
                f"{base['name']}.\n\n")
        f.write("| Model | Pruning | Quant | Nonzero params | MMAC | Size KB | Size × | Latency ms | Speed-up | F1 | HR err bpm |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            pr = "none" if r["keep"] == 1.0 else f"{r['kind']} {int(r['keep'] * 100)}% kept"
            f.write(f"| {r['name']} | {pr} | {r['quant']} | {r['params_nonzero']} | {r['macs'] / 1e6:.1f} | "
                    f"{r['file_kb']:.0f} | {base['file_kb'] / r['file_kb']:.1f} | {r['lat_ms']:.2f} | "
                    f"{base['lat_ms'] / r['lat_ms']:.1f} | {r.get('f1', float('nan')):.3f} | "
                    f"{r.get('hr_err_bpm', float('nan')):.1f} |\n")

    mk = {"fp32": "o", "dyn8": "s", "int8": "^"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for r in rows:
        c = plt.cm.viridis(1 - r["keep"])
        ax[0].scatter(r["file_kb"], r["lat_ms"], marker=mk[r["quant"]], color=c, s=50)
        ax[1].scatter(r["file_kb"], r.get("f1", np.nan), marker=mk[r["quant"]], color=c, s=50)
    for q, m_ in mk.items():
        ax[0].scatter([], [], marker=m_, color="gray", label=q)
    for k in sorted({r["keep"] for r in rows}, reverse=True):
        ax[0].scatter([], [], marker="o", color=plt.cm.viridis(1 - k), label=f"{int(k * 100)}% kept")
    ax[0].legend(fontsize=8); ax[0].set_xlabel("model size (KB)"); ax[0].set_ylabel("latency per window (ms)")
    ax[1].set_xlabel("model size (KB)"); ax[1].set_ylabel("beat F1 (held-out)")
    ax[0].set_title("size vs latency"); ax[1].set_title("size vs accuracy")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "F7_optimization.png"), dpi=150); plt.close(fig)
    print(open(os.path.join(td, "optimization.md")).read())


if __name__ == "__main__":
    main()
