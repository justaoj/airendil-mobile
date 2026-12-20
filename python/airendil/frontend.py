"""Window frontend: resampled CSI amplitude window -> (X cardiac channels, A anchor).

This is the single definition of the DSP. The Android app (Frontend.kt) implements
the same steps; python/tests/test_parity.py writes test vectors the app's unit test
checks against. Change both or neither.

Input  amp: [W, K] float, W = 2400 (24 s at 100 Hz), K raw subcarriers (zeros allowed).
Output X:   [8, 800]  cardiac band (0.8-3 Hz), per-channel z-scored, last 8 s
       A:   [5, 800]  sin(phi), cos(phi), b, g, c over the last 8 s
       info dict (selected subcarriers, signs, snr)
"""
from __future__ import annotations

import numpy as np

FS = 100.0
W = 2400
WX = 800
NSEL = 8
NFFT = 4096
HAMPEL_HALF = 5
HAMPEL_NSIG = 3.0
SLOPE_HALF = 75
POW_HALF = 300
SNR_MID_DB = 13.0      # calibrated on a real paced/hold recording (30 cm): paced ~30 dB,
SNR_SCALE_DB = 2.5     # normal ~16 dB, held breath ~10 dB
BW_BREATH = 0.4        # Hz, width of the breathing band
BW_NOISE = 4.5         # Hz, width of the 3.5-8 Hz noise band
EPS = 1e-9


def _taper(f, f0, w):
    x = (f - (f0 - w / 2)) / w
    return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, 0.5 * (1 - np.cos(np.pi * x))))


def band_mask(lo, hi, wlo, whi):
    f = np.arange(NFFT // 2 + 1) * FS / NFFT
    m = np.ones_like(f)
    if lo > 0:
        m *= _taper(f, lo, wlo)
    if hi is not None:
        m *= 1.0 - _taper(f, hi, whi)
    return m


M_BREATH = band_mask(0.1, 0.5, 0.05, 0.1)
M_LOW = band_mask(0.0, 0.8, 0, 0.2)
M_CARD = band_mask(0.8, 3.0, 0.2, 0.4)
M_NOISE = band_mask(3.5, 8.0, 0.4, 0.4)


def fft_filter(x, mask):
    """x: [W] or [W, n]. Zero-pad to NFFT, multiply rfft by mask, return first W samples."""
    n = x.shape[0]
    F = np.fft.rfft(x, NFFT, axis=0)
    F = F * (mask if x.ndim == 1 else mask[:, None])
    return np.fft.irfft(F, NFFT, axis=0)[:n]


def hampel(x):
    """Window [i-5, i+5] clipped at the ends; outliers > 3 scaled MAD replaced by the median."""
    n, h = len(x), HAMPEL_HALF
    y = x.copy()
    win = np.lib.stride_tricks.sliding_window_view(x, 2 * h + 1)      # interior
    med = np.median(win, 1)
    mad = 1.4826 * np.median(np.abs(win - med[:, None]), 1)
    xi = x[h:n - h]
    bad = np.abs(xi - med) > HAMPEL_NSIG * mad
    y[h:n - h] = np.where(bad, med, xi)
    for i in list(range(h)) + list(range(n - h, n)):                   # clipped edges
        seg = x[max(0, i - h):min(n, i + h + 1)]
        m = np.median(seg)
        d = 1.4826 * np.median(np.abs(seg - m))
        if abs(x[i] - m) > HAMPEL_NSIG * d:
            y[i] = m
    return y


def movavg_centered(x, half):
    """Mean over [i-half, i+half] clipped to the array (same rule in Kotlin)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    i = np.arange(n)
    a = np.maximum(i - half, 0)
    b = np.minimum(i + half + 1, n)
    return (c[b] - c[a]) / (b - a)


def analytic_phase(b):
    n = len(b)
    F = np.fft.fft(b, NFFT)
    h = np.zeros(NFFT)
    h[0] = 1.0
    h[1:NFFT // 2] = 2.0
    h[NFFT // 2] = 1.0
    z = np.fft.ifft(F * h)[:n]
    return np.arctan2(z.imag, z.real)


def frontend(amp: np.ndarray):
    amp = np.asarray(amp, np.float64)
    assert amp.shape[0] == W, amp.shape
    mean = amp.mean(0)
    valid = np.flatnonzero(mean > 1.0)
    if len(valid) < NSEL:
        raise ValueError("fewer than 8 usable subcarriers")
    xc = amp[:, valid] - mean[valid]

    # subcarrier selection by breathing-band energy
    F = np.fft.rfft(xc, NFFT, axis=0)
    eb = (np.abs(F) ** 2 * M_BREATH[:, None]).sum(0)
    order = np.lexsort((np.arange(len(eb)), -eb))[:NSEL]   # high energy first, ties by index
    sel = valid[order]
    xs = np.stack([hampel(xc[:, j]) for j in order], 1)      # [W, 8]

    bk = fft_filter(xs, M_BREATH)
    ref = bk[:, 0]
    signs = np.where((bk * ref[:, None]).sum(0) >= 0, 1.0, -1.0)
    b_raw = (bk * signs).mean(1)
    # polarity: CSI amplitude may rise or fall with chest expansion. Inspiration is
    # shorter than expiration, so the true waveform rises faster than it falls ->
    # derivative skewness > 0. Flip when negative (Fantasia prior uses the same rule).
    d = np.diff(b_raw)
    if np.mean(d ** 3) < 0:
        signs = -signs
        b_raw = -b_raw
    b = b_raw / (b_raw.std() + EPS)
    phi = analytic_phase(b)

    # visibility: local slope of low-passed amplitude against b
    lk = fft_filter(xs, M_LOW)
    mb = movavg_centered(b, SLOPE_HALF)
    vb = movavg_centered(b * b, SLOPE_HALF) - mb * mb
    sl2 = np.zeros(W)
    for j in range(NSEL):
        ml = movavg_centered(lk[:, j], SLOPE_HALF)
        cov = movavg_centered(lk[:, j] * b, SLOPE_HALF) - ml * mb
        s = cov / (vb + EPS)
        sl2 += s * s
    g = np.sqrt(sl2 / NSEL)
    g = np.clip(g / (np.median(g) + EPS), 0.0, 5.0)

    # confidence from breathing-band vs high-band power
    n_raw = fft_filter((xs * signs).mean(1), M_NOISE)
    pb = movavg_centered(b_raw * b_raw, POW_HALF)
    pn = movavg_centered(n_raw * n_raw, POW_HALF)
    snr = 10 * np.log10(((pb + EPS) / BW_BREATH) / ((pn + EPS) / BW_NOISE))   # power per Hz
    c = 1.0 / (1.0 + np.exp(-(snr - SNR_MID_DB) / SNR_SCALE_DB))

    y = fft_filter(xs, M_CARD)[-WX:]
    y = y / (y.std(0) + EPS)
    X = y.T.astype(np.float32)
    A = np.stack([np.sin(phi), np.cos(phi), b, g, c])[:, -WX:].astype(np.float32)
    return X, A, {"sel": sel, "signs": signs, "snr_db": float(np.median(snr[-WX:])),
                  "b_full": b, "phi_full": phi}
