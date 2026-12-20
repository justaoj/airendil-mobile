"""Hardware tests T1-T7 (see the guide, section "Test the devices").

    python3 -m airendil.devtest ports                 # T1 which serial ports exist
    python3 -m airendil.devtest link    --seconds 10  # T2 frames, CRC, CSI rate, loss, RSSI
    python3 -m airendil.devtest static  --seconds 30  # T3 empty scene: amplitude stability, AGC jumps
    python3 -m airendil.devtest breath  --seconds 60  # T5 seated person: breathing visible in CSI
    python3 -m airendil.devtest gonogo  --file ../data/raw/day0_s60.bin --distance-cm 60
                                                      # T6 beat visible? (recording + watch beats)
T4 (watch beats exported) is: python3 -m airendil.watch --export <export.zip> --list
Each test prints PASS/FAIL lines and saves a plot in data/devtest/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from . import frontend as fe
from .proto import parse_bytes, load_session
from .serialio import auto_port, find_ports, read_for
from .signals import cardiac_energy, dev_to_wall, go_no_go, packet_loss, resample_csi, wall_to_dev

OUT = "../data/devtest"


def verdict(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    return ok


def grab(args):
    if getattr(args, "file", None):
        return load_session(args.file)
    port = args.port or auto_port()
    print(f"reading {port} for {args.seconds} s ...")
    return parse_bytes(read_for(port, args.seconds))


def savefig(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{name}_{time.strftime('%H%M%S')}.png")
    fig.savefig(p, dpi=110, bbox_inches="tight")
    print("  plot:", p)


def t_ports(args):
    ps = find_ports()
    for dev, vid, pid, desc, esp in ps:
        print(f"  {dev:28s} {('%04x:%04x' % (vid, pid)) if vid else '-':10s} {desc} {'<- ESP32-S3' if esp else ''}")
    verdict(any(p[4] for p in ps), "an ESP32-S3 (VID 303A) is connected")


def t_link(args):
    s = grab(args)
    dur = (s.csi_t[-1] - s.csi_t[0]) if len(s.csi_t) > 1 else 0
    rate = len(s.csi_t) / dur if dur else 0
    print(f"  CSI frames {len(s.csi_t)}, {rate:.1f}/s, subcarrier values {s.csi_amp.shape[1] * 2}, "
          f"RSSI {np.mean(s.csi_rssi) if len(s.csi_rssi) else float('nan'):.0f} dBm, logs {s.logs[:2]}")
    verdict(s.bad_crc <= 2, f"CRC errors {s.bad_crc} <= 2 (one at port open is normal)")
    if s.restarts:
        print(f"  note: RX restarted {s.restarts}x when the port opened; data before that was dropped")
    verdict(rate > 95, "CSI rate > 95 packets/s")
    verdict(packet_loss(s.csi_seq) < 0.05, f"packet loss {packet_loss(s.csi_seq) * 100:.1f}% < 5%")
    if len(s.csi_rssi):
        verdict(-70 < np.mean(s.csi_rssi) < -25, "RSSI between -70 and -25 dBm (move boards if not)")
    if s.hellos:
        print(f"  RX status: dropped frames {s.hellos[-1][6]}")


def t_static(args):
    s = grab(args)
    tg, A, got = resample_csi(s.csi_t, s.csi_amp)
    m = A.mean(0); v = m > 1
    cv = (A[:, v].std(0) / m[v])
    mean_amp = A[:, v].mean(1)
    step = np.abs(np.diff(mean_amp)) / mean_amp[:-1]
    # a gain jump is a sustained level change: compare 1 s medians before and after each point.
    # Single-packet spikes are outliers the Hampel filter removes, not gain changes.
    w = 100
    med = np.array([np.median(mean_amp[i:i + w]) for i in range(0, len(mean_amp) - w + 1)])
    shift = np.abs(med[w:] - med[:-w]) / med[:-w] if len(med) > w else np.zeros(1)
    n_spike = int((step > 0.10).sum())
    print(f"  active subcarriers {v.sum()}, median CV {np.median(cv) * 100:.2f}%")
    verdict(np.median(cv) < 0.05, "median amplitude CV < 5% with nobody moving")
    verdict(shift.max() < 0.10, f"no sustained gain shift > 10% (largest 1 s level change {shift.max() * 100:.1f}%)")
    print(f"  info  {n_spike} single-sample spikes > 10% (removed by the Hampel filter)")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(9, 5))
    ax[0].plot(tg - tg[0], A[:, v][:, :8]); ax[0].set_title("amplitude, 8 subcarriers (static scene)")
    ax[1].plot(tg[1:] - tg[0], step * 100); ax[1].set_ylabel("step %")
    savefig(fig, "T3_static")


def t_breath(args):
    s = grab(args)
    tg, A, got = resample_csi(s.csi_t, s.csi_amp)
    if len(tg) < fe.W:
        return verdict(False, f"need >= {fe.W / 100:.0f} s of CSI")
    X, An, info = fe.frontend(A[-fe.W:])
    b = info["b_full"]
    F = np.abs(np.fft.rfft(b, 8192)); f = np.fft.rfftfreq(8192, 0.01)
    band = (f > 0.1) & (f < 0.5)
    fb = f[band][np.argmax(F[band])]
    print(f"  breathing rate {fb * 60:.1f} /min, breathing-band SNR {info['snr_db']:.1f} dB, "
          f"subcarriers {[int(v) for v in info['sel']]}")
    verdict(info["snr_db"] > 13, "breathing-band SNR (per Hz) > 13 dB")
    verdict(np.median(An[4]) > 0.5, f"anchor confidence c median {np.median(An[4]):.2f} > 0.5")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    tt = np.arange(fe.W) / 100
    ax[0].plot(tt, b); ax[0].set_ylabel("b (z)")
    ax[1].plot(tt, info["phi_full"]); ax[1].set_ylabel("phase")
    ax[2].plot(tt[-fe.WX:], X[:3].T); ax[2].set_ylabel("cardiac band")
    savefig(fig, "T5_breath")


def t_gonogo(args):
    if not args.file:
        return verdict(False, "needs --file: a recording made during a watch Mindfulness session")
    side = args.file[:-4] + ".beats.json"
    if not os.path.exists(side):
        return verdict(False, f"no {os.path.basename(side)}: export Health data, run airendil.watch")
    s = load_session(args.file)
    tg, A, got = resample_csi(s.csi_t, s.csi_amp)
    a, b, lat = dev_to_wall(s)
    wb = json.load(open(side))
    bdev = wall_to_dev(np.array(wb["beats_wall"]), a, b)
    if len(bdev) < 30:
        return verdict(False, f"only {len(bdev)} watch beats inside this recording (need >= 30)")
    m = A.mean(0); valid = np.flatnonzero(m > 1)
    sel = valid[np.argsort(-A[:, valid].std(0))[:8]]
    e = cardiac_energy(A, sel)
    bidx = np.round((bdev - tg[0]) * 100).astype(int)
    bidx = bidx[(bidx > 100) & (bidx < len(e) - 100)]
    g = go_no_go(e, bidx)
    # the wider curve shows whether the peak sits inside the search window
    wide = go_no_go(e, bidx, n_sur=1, lag_lo=-0.8, lag_hi=0.8)
    ok = verdict(g["p"] < 0.01 and g["z"] > 3,
                 f"beat seen at {args.distance_cm:.0f} cm: z={g['z']:.1f}, p={g['p']:.3f}, "
                 f"CSI-vs-watch lag {g['delay_s'] * 1e3:+.0f} ms ({len(bidx)} beats)")
    if abs(wide["delay_s"]) > 0.45:
        print(f"  WARN  strongest peak at {wide['delay_s'] * 1e3:+.0f} ms, outside +-450 ms: "
              "check that phone/Mac and iPhone clocks are set automatically")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "gonogo.csv"), "a", newline="") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), args.distance_cm, len(bidx),
                                f"{g['z']:.2f}", f"{g['p']:.4f}", f"{g['delay_s']:.3f}", "GO" if ok else "NO-GO"])
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot((np.arange(len(wide["curve"])) - wide["pre"]) * 10, wide["curve"])
    ax.axvline(0, color="r", lw=0.8); ax.axvspan(-450, 450, color="g", alpha=0.08)
    ax.set_xlabel("ms from watch beat")
    ax.set_title(f"watch-locked CSI cardiac energy, {args.distance_cm:.0f} cm, z={g['z']:.1f}")
    savefig(fig, f"T6_gonogo_{int(args.distance_cm)}cm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["ports", "link", "static", "breath", "gonogo"])
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--file")
    ap.add_argument("--distance-cm", type=float, default=100)
    a = ap.parse_args()
    {"ports": t_ports, "link": t_link, "static": t_static,
     "breath": t_breath, "gonogo": t_gonogo}[a.test](a)


if __name__ == "__main__":
    main()
