"""Synthetic sessions in the real wire format, for smoke tests and the app's demo replay.

    python3 -m airendil.synth --out ../data/synth --days 4 --per-day 2 --minutes 13

Physics (simplified): chest displacement x(t) = breathing (4-12 mm, inspiration shorter
than expiration) + heartbeat pulses (0.2-0.5 mm) delayed from the R-peak. Each
subcarrier sees |S_k + D_k exp(-j 4 pi (d0 + x) / lambda_k)|, quantised to int8 I/Q like
the ESP32. Beat intervals follow RSA. Breath-holds and paced segments follow the
session protocol. Ground truth mimics the Apple Watch: beat times at the wrist
(R + 250 ms), 10 ms resolution, a clock offset, only inside the three watch sessions.
Not evidence for any claim about real CSI.
"""
from __future__ import annotations

import argparse
import json
import os
import struct

import numpy as np

from .proto import CSI_HDR, HELLO, HOST, T_CSI, T_HELLO, T_HOST, T_LOG, build_frame
from .protocol import protocol_segments as _proto

C = 3e8
F0 = 2.437e9
DF = 312.5e3


def protocol_segments(minutes_spont=5.0):
    """(label, seconds, rate) from the real protocol; first spontaneous block scaled."""
    out, first = [], True
    for label, dur, rate, _ in _proto():
        if label == "spontaneous" and first:
            dur, first = minutes_spont * 60, False
        out.append((label, dur, rate))
    return out


def make(seed=0, minutes_spont=5.0, fs=1000, rsa_a=0.05, rsa_theta=-0.5, hr=66, delay=0.18,
         beat_mm=0.35, breath_mm=7.0, noise=0.6, loss=0.02):
    rng = np.random.default_rng(seed)
    segs = protocol_segments(minutes_spont)
    T = sum(s[1] for s in segs)
    n = int(T * fs)
    t = np.arange(n) / fs
    # breathing phase / amplitude
    f = np.empty(n); amp = np.empty(n); label = []
    k0 = 0
    for name, dur, fb in segs:
        k1 = k0 + int(dur * fs)
        if fb is None:
            base = rng.uniform(0.2, 0.3)
            drift = 0.03 * np.sin(2 * np.pi * t[k0:k1] / rng.uniform(40, 90))
            f[k0:k1] = base + drift
            amp[k0:k1] = 1.0
        elif fb == 0.0:
            f[k0:k1] = 0.25
            amp[k0:k1] = 0.0
        else:
            f[k0:k1] = fb
            amp[k0:k1] = 1.2
        label.append((name, k0 / fs, k1 / fs))
        k0 = k1
    f[k0:] = f[k0 - 1]; amp[k0:] = 1.0
    amp = np.convolve(amp, np.ones(fs) / fs, mode="same")
    psi = 2 * np.pi * np.cumsum(f) / fs
    # asymmetric breath: inspiration 40% of the cycle
    u = np.mod(psi, 2 * np.pi) / (2 * np.pi)
    w = np.where(u < 0.4, 0.5 - 0.5 * np.cos(np.pi * u / 0.4), 0.5 + 0.5 * np.cos(np.pi * (u - 0.4) / 0.6))
    xb = breath_mm * 1e-3 * amp * (w - 0.5)
    phi_true = np.angle(np.exp(1j * (psi - np.pi / 2)))     # ~ analytic phase of w
    # beats with RSA
    beats = []
    tb = 0.5
    mu = 60.0 / hr
    while tb < T:
        beats.append(tb)
        i = min(int(tb * fs), n - 1)
        a_eff = rsa_a * amp[i]
        ibi = mu * (1 + a_eff * np.sin(phi_true[i] + rsa_theta)) + rng.normal(0, 0.015)
        mu += rng.normal(0, 0.004) + 0.02 * (60.0 / hr - mu)
        tb += max(ibi, 0.4)
    beats = np.array(beats)
    xh = np.zeros(n)
    pw = int(0.3 * fs)
    tt = (np.arange(-pw, pw) / fs)
    pulse = np.exp(-0.5 * (tt / 0.06) ** 2) - 0.6 * np.exp(-0.5 * ((tt - 0.13) / 0.07) ** 2)
    pulse /= np.abs(pulse).max()
    for b in beats:
        c = int((b + delay) * fs)
        a, bb = c - pw, c + pw
        if a >= 0 and bb <= n:
            xh[a:bb] += beat_mm * 1e-3 * rng.uniform(0.8, 1.2) * pulse
    x = xb + xh + 0.3e-3 * np.cumsum(rng.normal(0, 1, n)) / np.sqrt(fs * 60)   # slow posture drift

    # packets
    tp = []
    tcur = 0.01
    while tcur < T - 0.01:
        tp.append(tcur)
        tcur += 0.01 + rng.normal(0, 0.0015)
    tp = np.array(tp)
    keep = rng.random(len(tp)) > loss
    seqs = np.arange(len(tp))[keep]
    tp = tp[keep]
    xi = np.interp(tp, t, x)
    K = 64
    ks = np.concatenate([np.arange(0, 32), np.arange(-32, 0)])   # ESP LLTF order
    null = (ks == 0) | (np.abs(ks) > 26)
    lam = C / (F0 + ks * DF)
    S = (30 + 8 * rng.standard_normal(K)) * np.exp(1j * rng.uniform(0, 2 * np.pi, K))
    D = 12 * rng.uniform(0.5, 1.0, K)
    d0 = rng.uniform(0.5, 2.0)
    out = bytearray()
    out += build_frame(T_LOG, b"AIRENDIL RX up (synthetic)")
    for i, (tpi, xv, sq) in enumerate(zip(tp, xi, seqs)):
        H = S + D * np.exp(-1j * 4 * np.pi * (d0 + xv) / lam)
        H = H + noise * (rng.standard_normal(K) + 1j * rng.standard_normal(K))
        H[null] = 0
        H2 = np.concatenate([H, H * 1.05])                       # L-LTF + HT-LTF
        iq = np.empty(2 * len(H2), np.int8)
        iq[0::2] = np.clip(np.round(H2.imag), -127, 127)
        iq[1::2] = np.clip(np.round(H2.real), -127, 127)
        hdr = CSI_HDR.pack(int(tpi * 1e6), int(tpi * 1e6) & 0xFFFFFFFF, -45, -95, 6, 2, int(sq) & 0xFFFF, len(iq))
        out += build_frame(T_CSI, hdr + iq.tobytes())
    # host clock frames (recorder): wall = WALL0 + dev * (1 + drift) + USB latency
    wall0 = 1.8e9 + seed * 1e5
    drift = rng.normal(0, 20e-6)
    host_frames = []
    for k in range(1, int(T)):
        dev = k + rng.uniform(-0.01, 0)
        wall = wall0 + dev * (1 + drift) + rng.exponential(0.003)
        host_frames.append((dev, build_frame(T_HOST, HOST.pack(int(wall * 1e3), int(dev * 1e6)))))
    # Apple Watch beats: pulse arrival = R + 0.25 s (+jitter), 10 ms resolution, own clock offset,
    # only inside the three watch sessions
    watch_off = rng.normal(0, 0.08)
    wall_of = lambda dv: wall0 + dv * (1 + drift) + watch_off
    cov, tcur = [], 0.0
    for name, dur, _ in segs:
        if name == "watch_start":
            if cov:
                cov[-1][1] = tcur
            cov.append([tcur + 3.0, None])
        tcur += dur
    cov[-1][1] = tcur
    wb = []
    for b in beats:
        if any(c0 <= b <= c1 for c0, c1 in cov):
            wb.append(round(wall_of(b + 0.25 + rng.normal(0, 0.01)), 2))
    from .watch import coverage as _cov
    watch = {"source": "apple_watch (synthetic)", "beats_wall": wb, "coverage": _cov(np.array(wb))}
    merged = bytearray()
    from .proto import FrameParser
    fr = FrameParser().feed(bytes(out))
    ci = [(CSI_HDR.unpack_from(pl)[0] * 1e-6 if ft == T_CSI else 0.0, build_frame(ft, pl)) for ft, pl in fr]
    allf = sorted(ci + host_frames, key=lambda z: z[0])
    for k, (_, fb) in enumerate(allf):
        merged += fb
        if k % 100 == 0:
            merged += build_frame(T_HELLO, HELLO.pack(1, 0x100, 6, 0, 98, 0, 0))
    truth = {"beats": beats.tolist(), "delay": delay, "segments": label, "rsa_a": rsa_a,
             "rsa_theta": rsa_theta, "seed": seed, "watch_offset": watch_off, "watch": watch}
    return bytes(merged), truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/synth")
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--per-day", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=5.0, help="spontaneous-breathing minutes")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = 0
    for d in range(1, args.days + 1):
        for k in range(1, args.per_day + 1):
            data, truth = make(seed=s, minutes_spont=args.minutes)
            name = f"day{d}_s{k}"
            with open(os.path.join(args.out, name + ".bin"), "wb") as f:
                f.write(data)
            with open(os.path.join(args.out, name + ".json"), "w") as f:
                json.dump({"segments": truth["segments"], "synthetic_truth": truth}, f)
            with open(os.path.join(args.out, name + ".beats.json"), "w") as f:
                json.dump(truth["watch"], f)
            print(name, f"{len(data) / 1e6:.1f} MB", len(truth["beats"]), "beats")
            s += 1


if __name__ == "__main__":
    main()
