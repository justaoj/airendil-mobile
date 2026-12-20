"""Host-clock mapping, resampling, CSI-vs-watch lag, go/no-go statistic."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .proto import Session

FS = 100.0


# ---------------------------------------------------------------- host clock
def dev_to_wall(s: Session):
    """Fit wall = a + b * dev from the recorder's HOST frames.

    Each HOST frame pairs the host wall clock with the newest CSI device time the host
    had received, so wall - dev = offset + USB/OS latency (>= 0) + drift. The fit uses
    the lower envelope (lowest 20 % of residuals), like a minimum-latency estimate.
    Returns (a, b, p95 latency ms).
    """
    d, w = s.host_dev, s.host_wall
    if len(d) < 5:
        raise ValueError("recording has no HOST frames (record with airendil.record or the app)")
    w0 = w[0]
    y = w - w0
    keep = np.ones(len(d), bool)
    for _ in range(3):
        A = np.vstack([np.ones(keep.sum()), d[keep]]).T
        c = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = y - (c[0] + c[1] * d)
        keep = res <= np.quantile(res, 0.2)
    lat = y - (c[0] + c[1] * d)
    return w0 + c[0], c[1], float(np.quantile(lat, 0.95) * 1e3)


def wall_to_dev(t_wall, a, b):
    return (np.asarray(t_wall) - a) / b


# ---------------------------------------------------------------- CSI resample
def resample_csi(t, amp, fs=FS):
    """Linear interpolation of each subcarrier onto a uniform grid starting at t[0].
    Identical rule to the app's streaming resampler. Returns (tg, A[T,K], got[T]) where
    got marks grid points whose bracketing packets are < 25 ms apart (else lost)."""
    order = np.argsort(t)
    t, amp = t[order], amp[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, amp = t[keep], amp[keep]
    n = int(np.floor((t[-1] - t[0]) * fs)) + 1
    tg = t[0] + np.arange(n) / fs
    A = np.empty((n, amp.shape[1]), np.float32)
    for k in range(amp.shape[1]):
        A[:, k] = np.interp(tg, t, amp[:, k])
    idx = np.clip(np.searchsorted(t, tg), 1, len(t) - 1)
    gap = t[idx] - t[idx - 1]
    return tg, A, gap < 0.025


def packet_loss(seq: np.ndarray) -> float:
    if len(seq) < 2:
        return 1.0
    d = np.diff(seq.astype(np.int64)) % 65536
    expected = int(d.sum()) + 1
    return 1.0 - len(seq) / max(expected, 1)


# ---------------------------------------------------------------- go / no-go
def cardiac_energy(A: np.ndarray, sel: np.ndarray, fs=FS) -> np.ndarray:
    sos = butter(3, [0.8, 3.0], "bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, A[:, sel] - A[:, sel].mean(0), axis=0)
    y /= y.std(0) + 1e-9
    e = (y ** 2).mean(1)
    w = int(0.05 * fs)
    return np.convolve(e, np.ones(w) / w, mode="same")


def locked_average(e, beat_idx, pre, post):
    segs = [e[b - pre:b + post] for b in beat_idx if b - pre >= 0 and b + post <= len(e)]
    return np.mean(segs, 0) if segs else np.zeros(pre + post)


LAG_LO, LAG_HI = -0.45, 0.45   # s, CSI event relative to the watch beat time


def go_no_go(e: np.ndarray, beat_idx: np.ndarray, fs=FS, n_sur=200, seed=0, lag_lo=LAG_LO, lag_hi=LAG_HI):
    """Beat-locked average of CSI cardiac-band energy vs. 200 surrogates with the beat
    train shifted by random offsets. The reference is the Apple Watch beat time (pulse
    arrival at the wrist), so the CSI chest event can come before it (lag < 0); the
    window also absorbs a small watch-vs-recorder clock offset. It must stay narrower
    than one beat interval, or the next beat aliases in. Returns delay_s, z, p, curve."""
    pre, post = int(0.8 * fs), int(0.8 * fs)
    lo, hi = pre + int(lag_lo * fs), pre + int(lag_hi * fs)
    avg = locked_average(e, beat_idx, pre, post)
    stat = avg[lo:hi].max() - np.median(avg)
    rng = np.random.default_rng(seed)
    sur = []
    for _ in range(n_sur):
        sh = (beat_idx + rng.integers(int(fs), max(len(e) - int(fs), int(fs) + 1))) % len(e)
        a = locked_average(e, np.sort(sh), pre, post)
        sur.append(a[lo:hi].max() - np.median(a))
    sur = np.array(sur)
    z = (stat - sur.mean()) / (sur.std() + 1e-12)
    p = (1 + np.sum(sur >= stat)) / (1 + n_sur)
    delay = (lo + int(np.argmax(avg[lo:hi])) - pre) / fs
    return {"delay_s": float(delay), "z": float(z), "p": float(p), "curve": avg, "pre": pre}


def coherent_go_no_go(amp, beat_idx, fs=FS, n_sur=100, seed=0, lag_lo=LAG_LO, lag_hi=LAG_HI):
    """Coherent beat-locked test (the one in analysis/hardware_tests.py): band-pass every
    valid subcarrier to 0.8-3 Hz, average the signed signal at the beat times, and score the
    mean squared average at the best lag against beat trains shifted by random offsets.
    Keeps the per-subcarrier sign, so it sees a beat that energy averaging misses.
    Returns delay_s (lag of the CSI event after the watch beat), z, p."""
    from scipy.signal import butter, sosfiltfilt
    valid = np.flatnonzero(amp.mean(0) > 1)
    x = amp[:, valid].astype(float)
    y = sosfiltfilt(butter(3, [0.8, 3.0], "bandpass", fs=fs, output="sos"), x - x.mean(0), axis=0)
    y /= y.std(0) + 1e-9
    m = int(0.5 * fs) + 1
    bi = beat_idx[(beat_idx > m) & (beat_idx < len(y) - m)]
    lags = np.arange(int(lag_lo * fs), int(lag_hi * fs) + 1)

    def scores(idx):
        return np.array([((y[idx + l].mean(0)) ** 2).mean() for l in lags]) * len(idx)

    sc = scores(bi)
    stat = sc.max()
    rng = np.random.default_rng(seed)
    lo, hi = bi.min(), bi.max()
    sur = np.array([scores(np.sort(lo + (bi - lo + rng.integers(200, hi - lo - 200)) % (hi - lo))).max()
                    for _ in range(n_sur)])
    z = (stat - sur.mean()) / (sur.std() + 1e-12)
    p = (1 + np.sum(sur >= stat)) / (1 + n_sur)
    return {"delay_s": float(lags[int(np.argmax(sc))] / fs), "z": float(z), "p": float(p)}
