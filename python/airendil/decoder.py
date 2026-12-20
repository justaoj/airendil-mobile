"""Beat decoder: candidate peaks of the beat probability, joined by Viterbi under an
interval prior (recent IBIs + RSA term in breathing phase). Mirrors BeatDecoder.kt.

Prior: IBI_next / mu = 1 + a * sin(phi_at_beat + theta) * c, sigma = sigma_rel * mu.
With c -> 0 (breath-hold, speech, motion) the RSA term vanishes and the decoder uses
the beat-history prior alone.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

FS = 100.0
P_MIN = 0.15
NMS = 25                 # samples
MIN_IBI, MAX_IBI = 0.33, 2.2
COMMIT_LAG = 2.0         # s
LOG_START = math.log(0.3)
LOG_RESTART = math.log(1e-3)
LOG_SKIP = math.log(0.1)
RIDGE = 30.0             # online RSA fit: pseudo-observations pulling toward the Fantasia prior


@dataclass
class Prior:
    a: float = 0.03
    theta: float = 0.0
    sigma_rel: float = 0.08

    @staticmethod
    def load(path):
        with open(path) as f:
            d = json.load(f)
        return Prior(d["a"], d["theta"], d["sigma_rel"])


@dataclass
class DecoderState:
    committed: list = field(default_factory=list)   # absolute sample index (int)
    ibis: list = field(default_factory=list)        # seconds


def _lognorm(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - math.log(sd)


def candidates(p):
    idx = [i for i in range(1, len(p) - 1) if p[i] > P_MIN and p[i] > p[i - 1] and p[i] >= p[i + 1]]
    idx.sort(key=lambda i: (-p[i], i))
    kept = []
    for i in idx:
        if all(abs(i - j) > NMS for j in kept):
            kept.append(i)
    return sorted(kept)


class BeatDecoder:
    def __init__(self, prior: Prior | None = None, use_rsa=True):
        self.prior0 = prior or Prior()
        self.prior = Prior(self.prior0.a, self.prior0.theta, self.prior0.sigma_rel)
        self.use_rsa = use_rsa
        self.st = DecoderState()
        self.sxx = [0.0, 0.0, 0.0]   # sum ss, sc, cc
        self.sxy = [0.0, 0.0]
        self.n_rsa = 0

    def _update_rsa(self, phi, ratio):
        """Online ridge fit of ratio = u*sin(phi) + v*cos(phi), pulled toward the prior."""
        s, c = math.sin(phi), math.cos(phi)
        self.sxx[0] += s * s; self.sxx[1] += s * c; self.sxx[2] += c * c
        self.sxy[0] += s * ratio; self.sxy[1] += c * ratio
        self.n_rsa += 1
        u0 = self.prior0.a * math.cos(self.prior0.theta)
        v0 = self.prior0.a * math.sin(self.prior0.theta)
        a11, a12, a22 = self.sxx[0] + RIDGE, self.sxx[1], self.sxx[2] + RIDGE
        b1, b2 = self.sxy[0] + RIDGE * u0, self.sxy[1] + RIDGE * v0
        det = a11 * a22 - a12 * a12
        u = (a22 * b1 - a12 * b2) / det
        v = (a11 * b2 - a12 * b1) / det
        self.prior.a = min(math.hypot(u, v), 0.15)
        self.prior.theta = math.atan2(v, u)

    def mu(self):
        ib = self.st.ibis[-8:]
        return float(np.median(ib)) if len(ib) >= 3 else 1.0

    def _trans(self, dt, phi, c, mu):
        if dt < MIN_IBI or dt > MAX_IBI:
            return -math.inf
        pr = self.prior
        r = 1.0 + (pr.a * math.sin(phi + pr.theta) * c if self.use_rsa else 0.0)
        m1, sd = mu * r, pr.sigma_rel * mu
        t1 = _lognorm(dt, m1, sd)
        t2 = _lognorm(dt, 2 * m1, 2 * sd) + LOG_SKIP
        return max(t1, t2)

    def step(self, p, phi, c, end_index):
        """p, phi, c: arrays over the window (len WX), last sample = absolute end_index.
        Returns (newly committed beats, provisional beats) as absolute sample indices."""
        n = len(p)
        start = end_index - n + 1
        mu = self.mu()
        cand = candidates(p)
        last = self.st.committed[-1] if self.st.committed else None
        score, back = [], []
        for jj, j in enumerate(cand):
            tj = (start + j) / FS
            e = math.log(max(p[j], 1e-6))
            best, arg = -math.inf, -1
            if last is not None:
                li = last - start
                ph = phi[li] if 0 <= li < n else 0.0
                cc = c[li] if 0 <= li < n else 0.0
                best = self._trans(tj - last / FS, ph, cc, mu)
            if best == -math.inf:
                best = LOG_START if (j / FS) < 1.5 * mu and (last is None or last < start) else LOG_RESTART
            for ii in range(jj):
                i = cand[ii]
                if score[ii] == -math.inf:
                    continue
                v = score[ii] + self._trans((j - i) / FS, phi[i], c[i], mu)
                if v > best:
                    best, arg = v, ii
            score.append(best + e)
            back.append(arg)
        if not cand:
            return [], []
        endsc = []
        for jj, j in enumerate(cand):
            gap = (n - 1 - j) / FS
            endsc.append(score[jj] + (0.0 if gap < 1.5 * mu else LOG_SKIP * gap / mu))
        jj = int(np.argmax(endsc))
        path = []
        while jj >= 0:
            path.append(start + cand[jj])
            jj = back[jj]
        path.reverse()
        new = []
        lim = end_index - int(COMMIT_LAG * FS)
        for b in path:
            lastc = self.st.committed[-1] if self.st.committed else None
            if b <= lim and (lastc is None or b > lastc + int(MIN_IBI * FS)):
                if lastc is not None:
                    ibi = (b - lastc) / FS
                    if ibi <= MAX_IBI:
                        li = lastc - start
                        if 0 <= li < n and c[li] > 0.5 and len(self.st.ibis) >= 3:
                            self._update_rsa(phi[li], ibi / mu - 1.0)
                        self.st.ibis.append(ibi)
                        self.st.ibis = self.st.ibis[-32:]
                self.st.committed.append(b)
                new.append(b)
        prov = [b for b in path if b > lim]
        return new, prov
