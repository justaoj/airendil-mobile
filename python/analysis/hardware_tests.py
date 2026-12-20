"""Reproduce the hardware-test figures and table from the day-0 recordings.

    cd python && python3 analysis/hardware_tests.py --raw ../data/raw --out ../results

Needs day0_s3,s4,s5,s8,s9,s12,s13 (.bin) and, for s12/s13, .beats.json from airendil.watch.
Writes results/figures/*.png and results/tables/hardware_tests.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, welch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from airendil.proto import load_session                                   # noqa: E402
from airendil.signals import dev_to_wall, packet_loss, resample_csi, wall_to_dev  # noqa: E402

FS = 100
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(raw, name):
    s = load_session(os.path.join(raw, name + ".bin"))
    tg, A, _ = resample_csi(s.csi_t, s.csi_amp)
    valid = np.flatnonzero(A.mean(0) > 1)
    return s, tg, A[:, valid].astype(float)


def band(A, lo, hi, order=2):
    return sosfiltfilt(butter(order, [lo, hi], "bandpass", fs=FS, output="sos"), A - A.mean(0), axis=0)


def band_ratio_db(A, a, b):
    """Breathing band (0.1-0.6 Hz) power per Hz over 3.5-8 Hz power per Hz, median over subcarriers."""
    bp, hi = band(A, 0.1, 0.6), band(A, 3.5, 8)
    sl = slice(int(a * FS), int(b * FS))
    return 10 * np.log10(np.median(bp[sl].var(0) / 0.5) / np.median(hi[sl].var(0) / 4.5))


def beat_locked(A, s, tg, beats_json, n_sur=300, seed=1):
    a, b, _ = dev_to_wall(s)
    bw = np.array(json.load(open(beats_json))["beats_wall"])
    bi = np.round((wall_to_dev(bw, a, b) - tg[0]) * FS).astype(int)
    bi = bi[(bi > 150) & (bi < len(tg) - 150)]
    y = band(A, 0.8, 3.0, 3)
    y /= y.std(0)
    lags = np.arange(-45, 46)

    def stat(idx):
        return max(((y[idx + l].mean(0)) ** 2).mean() for l in lags) * len(idx)

    cur = stat(bi)
    rng = np.random.default_rng(seed)
    lo, hi = bi.min(), bi.max()
    sur = np.array([stat(np.sort(lo + ((bi - lo + rng.integers(200, hi - lo - 200)) % (hi - lo)))) for _ in range(n_sur)])
    z = (cur - sur.mean()) / sur.std()
    p = (1 + np.sum(sur >= cur)) / (n_sur + 1)
    W = np.arange(-120, 121)
    avg = np.stack([y[i + W] for i in bi]).mean(0)
    top = np.argsort(-(avg ** 2).mean(0))[:6]
    sg = np.sign(avg[np.argmax(np.abs(avg[:, top]).max(1)), top])
    curve = (avg[:, top] * sg).mean(1)
    surc = []
    for _ in range(200):
        j = (bi - 150 + rng.integers(200, len(y) - 400)) % (len(y) - 300) + 150
        surc.append((np.stack([y[i + W] for i in j]).mean(0)[:, top] * sg).mean(1))
    hr = 60 / np.median(np.diff(bw))
    return dict(z=z, p=p, n=len(bi), W=W * 10, curve=curve, band=np.percentile(np.array(surc), [2.5, 97.5], 0), hr=hr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../data/raw")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args()
    fig_dir = os.path.join(args.out, "figures")
    tab_dir = os.path.join(args.out, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    rows = []

    # F2: sensitivity at 90 cm, before gain compensation
    s, tg, A = load(args.raw, "day0_s3")
    lp = sosfiltfilt(butter(3, 1.0, fs=FS, output="sos"), A - A.mean(0), axis=0)
    t = np.arange(len(A)) / FS
    top = np.argsort(-lp[2100:3900].std(0))[:6]
    fig, ax = plt.subplots(figsize=(9, 3))
    for j in top:
        ax.plot(t, lp[:, j], lw=0.8)
    for (a, b), c, n in [((2, 19), "g", "still"), ((21, 39), "b", "deep breaths"), ((41, 58), "r", "leaning 10 cm")]:
        ax.axvspan(a, b, color=c, alpha=0.08)
        ax.text((a + b) / 2, ax.get_ylim()[1] * 0.9, n, ha="center")
    ax.set_xlabel("s"); ax.set_ylabel("CSI amplitude (<1 Hz)")
    ax.set_title("90 cm, no gain compensation: leaning visible, normal breathing not")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "F2_sensitivity_90cm.png"), dpi=150); plt.close(fig)
    for (a, b), n in [((2, 19), "still"), ((21, 39), "deep breaths"), ((41, 58), "leaning")]:
        rows.append(("day0_s3", "90 cm, no gain comp", n, f"{band_ratio_db(A, a, b):.1f}"))

    # breath-hold contrast at 90 and 60 cm (before gain compensation)
    for name, geo, segs in [("day0_s2", "90 cm, no gain comp", [(5, 38, "normal"), (43, 58, "hold"), (63, 85, "normal")]),
                            ("day0_s4", "60 cm, antennas lowered, no gain comp", [(2, 24, "normal"), (27, 44, "hold"), (47, 59, "normal")])]:
        if os.path.exists(os.path.join(args.raw, name + ".bin")):
            s, tg, A = load(args.raw, name)
            for a, b, n in segs:
                rows.append((name, geo, n, f"{band_ratio_db(A, a, b):.1f}"))

    # F4: gain compensation, 30 cm, before vs after
    fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for k, (name, title) in enumerate([("day0_s5", "30 cm, before gain compensation"), ("day0_s8", "30 cm, after gain compensation")]):
        s, tg, A = load(args.raw, name)
        bp = band(A, 0.1, 0.6)
        tt = np.arange(len(A)) / FS
        top = np.argsort(-bp[200:2800].std(0))[:5]
        for j in top:
            ax[k].plot(tt[200:2900], bp[200:2900, j] / bp[200:2900, j].std(), lw=0.8)
        r = band_ratio_db(A, 2, 28)
        ax[k].set_title(f"{title}\nbreathing band vs noise {r:.1f} dB")
        ax[k].set_xlabel("s")
        rows.append((name, title, "normal breathing", f"{r:.1f}"))
    ax[0].set_ylabel("0.1-0.6 Hz, normalised")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "F4_gain_compensation.png"), dpi=150); plt.close(fig)

    # F5: paced breathing 12/min + hold, 30 cm
    s, tg, A = load(args.raw, "day0_s9")
    segs = json.load(open(os.path.join(args.raw, "day0_s9.json")))["segments"]
    ix = lambda d: int(round((d - tg[0]) * FS))
    P0, P1, H0, H1 = ix(segs[0][1]), ix(segs[0][2]), ix(segs[1][1]), ix(segs[1][2])
    bp = band(A, 0.1, 0.6)
    X = A[P0 + 300:P1] - A[P0 + 300:P1].mean(0)
    fr, P = welch(X, fs=FS, nperseg=4096, axis=0)
    bnd = (fr > 0.1) & (fr < 0.6)
    pr = P[bnd].max(0) / np.median(P[(fr > 0.6) & (fr < 1.5)], 0)
    top = np.argsort(-pr)[:5]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [2, 1]})
    tt = np.arange(len(A)) / FS
    for j in top:
        ax[0].plot(tt, bp[:, j] / bp[P0:P1, j].std(), lw=0.8)
    ax[0].axvspan(H0 / FS, H1 / FS, color="r", alpha=0.12)
    ax[0].text((H0 + H1) / 2 / FS, 2.6, "breath-hold", ha="center")
    ax[0].set_xlabel("s"); ax[0].set_title("paced breathing at 12/min, then hold (30 cm)")
    ax[1].semilogy(fr * 60, P[:, top].mean(1)); ax[1].axvline(12, color="r", lw=0.8)
    ax[1].set_xlim(0, 40); ax[1].set_xlabel("breaths / min"); ax[1].set_title("spectrum, paced part")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "F5_paced_breathing.png"), dpi=150); plt.close(fig)
    pk = fr[bnd][np.median(P[bnd], 1).argmax()] * 60
    rows.append(("day0_s9", "30 cm, gain comp", "paced 12/min", f"{band_ratio_db(A, (P0 + 300) / FS, P1 / FS):.1f} (peak {pk:.1f}/min)"))
    rows.append(("day0_s9", "30 cm, gain comp", "hold", f"{band_ratio_db(A, (H0 + 300) / FS, H1 / FS):.1f}"))

    # F6: heartbeat go/no-go, sternum line vs heart-adjacent RX
    hb_rows = []
    res = {}
    for name, title in [("day0_s12", "line 5 cm in front of sternum"), ("day0_s13", "RX 5-10 cm from lower-left chest"),
                        ("day1_s1", "day 1 session 1 (same as s13)"),
                        ("day1_s2", "day 1 session 2 (same plan)")]:
        bj = os.path.join(args.raw, name + ".beats.json")
        if not (os.path.exists(bj) and os.path.exists(os.path.join(args.raw, name + ".bin"))):
            continue
        s, tg, A = load(args.raw, name)
        r = beat_locked(A, s, tg, bj)
        res[name] = (title, r)
        hb_rows.append((name, title, r["n"], f"{r['hr']:.1f}", f"{r['z']:.1f}", f"{r['p']:.3f}",
                        "PASS" if (r["z"] > 3 and r["p"] < 0.01) else "FAIL",
                        f"{100 * packet_loss(s.csi_seq):.2f}"))
    if res:
        fig, ax = plt.subplots(1, len(res), figsize=(4.2 * len(res), 3), sharey=True)
        ax = np.atleast_1d(ax)
        for k, (name, (title, r)) in enumerate(res.items()):
            ax[k].fill_between(r["W"], r["band"][0], r["band"][1], color="gray", alpha=0.3, label="95% chance band")
            ax[k].plot(r["W"], r["curve"], lw=1.4, label="CSI averaged at watch beats")
            ax[k].set_title(f"{title}\nz={r['z']:.1f}, p={r['p']:.3f}, n={r['n']} beats", fontsize=9)
            ax[k].set_xlabel("ms from watch beat")
        ax[0].legend(fontsize=8, loc="lower left")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "F6_heartbeat_gonogo.png"), dpi=150); plt.close(fig)

    with open(os.path.join(tab_dir, "hardware_tests.md"), "w") as f:
        f.write("# Hardware tests (2026-12-06/07)\n\n## Breathing visibility\n\n")
        f.write("Breathing band (0.1-0.6 Hz) vs noise (3.5-8 Hz), power per Hz, median over subcarriers.\n\n")
        f.write("| Recording | Setup | Segment | dB |\n|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(map(str, r)) + " |\n")
        f.write("\n## Heartbeat go/no-go (CSI averaged at Apple Watch beat times vs 300 shifted surrogates)\n\n")
        f.write("| Recording | Setup | Beats | Watch HR | z | p | Result | Packet loss % |\n|---|---|---|---|---|---|---|---|\n")
        for r in hb_rows:
            f.write("| " + " | ".join(map(str, r)) + " |\n")
    print(open(os.path.join(tab_dir, "hardware_tests.md")).read())


if __name__ == "__main__":
    main()
