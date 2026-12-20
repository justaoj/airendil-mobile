"""Fit the decoder's RSA interval prior on PhysioNet Fantasia.

    python3 -m airendil.fit_prior --records 40 --out ../models/prior.json

Model per beat n:  IBI_{n+1} / median(IBI_{n-8..n}) - 1 = a*sin(phi_n + theta) + noise,
phi_n = breathing phase at beat n (respiration band-passed 0.1-0.5 Hz, Hilbert phase,
polarity by derivative skewness as in the CSI frontend).
"""
from __future__ import annotations

import argparse
import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

RECORDS = [f"f1y{i:02d}" for i in range(1, 11)] + [f"f1o{i:02d}" for i in range(1, 11)] + \
          [f"f2y{i:02d}" for i in range(1, 11)] + [f"f2o{i:02d}" for i in range(1, 11)]


def one(rec, minutes=30):
    import wfdb
    hdr = wfdb.rdheader(rec, pn_dir="fantasia")
    fs = hdr.fs
    n = int(min(hdr.sig_len, minutes * 60 * fs))
    r = wfdb.rdrecord(rec, pn_dir="fantasia", sampto=n)
    ann = wfdb.rdann(rec, "ecg", pn_dir="fantasia", sampto=n)
    names = [s.upper() for s in r.sig_name]
    resp = r.p_signal[:, names.index("RESP")]
    resp = np.nan_to_num(resp)
    sos = butter(2, [0.1, 0.5], "bandpass", fs=fs, output="sos")
    b = sosfiltfilt(sos, resp)
    if np.mean(np.diff(b) ** 3) < 0:
        b = -b
    phi = np.angle(hilbert(b))
    beats = np.array([s for s, sy in zip(ann.sample, ann.symbol) if sy in "N"], int)
    ibi = np.diff(beats) / fs
    ok = (ibi > 0.33) & (ibi < 2.0)
    rows = []
    for k in range(9, len(ibi)):
        if not (ok[k] and ok[k - 8:k].all()):
            continue
        mu = np.median(ibi[k - 8:k])
        rows.append((phi[beats[k]], ibi[k] / mu - 1.0))
    return np.array(rows)


def fit(rows):
    ph, y = rows[:, 0], rows[:, 1]
    Xd = np.stack([np.sin(ph), np.cos(ph)], 1)
    (u, v), *_ = np.linalg.lstsq(Xd, y, rcond=None)
    a = float(np.hypot(u, v))
    theta = float(np.arctan2(v, u))          # a*sin(ph+theta) = a cos(theta) sin + a sin(theta) cos
    resid = y - Xd @ np.array([u, v])
    r2 = 1 - resid.var() / y.var()
    sigma = float(1.4826 * np.median(np.abs(resid)))
    return a, theta, sigma, float(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=40)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--out", default="../models/prior.json")
    args = ap.parse_args()
    allrows, per = [], {}
    for rec in RECORDS[:args.records] if args.records < 40 else RECORDS:
        try:
            rows = one(rec, args.minutes)
        except Exception as e:  # missing resp channel etc.
            print(rec, "skip:", e)
            continue
        a, th, sg, r2 = fit(rows)
        per[rec] = {"a": a, "theta": th, "sigma_rel": sg, "r2": r2, "n": len(rows)}
        print(f"{rec}: a={a:.3f} theta={th:+.2f} sigma={sg:.3f} R2={r2:.2f} n={len(rows)}")
        allrows.append(rows)
    a, th, sg, r2 = fit(np.concatenate(allrows))
    # theta differs between subjects, so the pooled fit underestimates a. Use the median
    # per-subject a and the a-weighted circular mean of theta; the app refines both
    # online from its own beats. sigma_rel is widened for CSI beat-timing jitter.
    aa = np.array([v["a"] for v in per.values()])
    tt = np.array([v["theta"] for v in per.values()])
    th_c = float(np.angle(np.sum(aa * np.exp(1j * tt))))
    out = {"a": float(np.median(aa)), "theta": th_c, "sigma_rel": 0.06,
           "sigma_rel_ecg": sg, "r2_pooled": r2,
           "median_r2_young": float(np.median([v["r2"] for k, v in per.items() if k[2] == "y"])),
           "median_r2_old": float(np.median([v["r2"] for k, v in per.items() if k[2] == "o"])),
           "records": per, "source": "PhysioNet Fantasia"}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"prior: a={out['a']:.3f} theta={out['theta']:+.2f} (pooled R2={r2:.2f}) -> {args.out}")


if __name__ == "__main__":
    main()
