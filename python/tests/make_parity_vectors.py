"""Write test vectors that the Android unit test (ParityTest.kt) checks the Kotlin
frontend and decoder against.   python3 tests/make_parity_vectors.py <session.bin>"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from airendil import frontend as fe                    # noqa: E402
from airendil.decoder import BeatDecoder, Prior        # noqa: E402
from airendil.proto import load_session                # noqa: E402
from airendil.signals import resample_csi              # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "../../android/app/src/test/resources/parity")


def main(path):
    os.makedirs(OUT, exist_ok=True)
    s = load_session(path)
    tg, A, got = resample_csi(s.csi_t, s.csi_amp)
    cols = np.r_[0:6, 30:44]                        # includes null subcarriers on purpose
    win = A[3000:3000 + fe.W][:, cols].astype(np.float32)
    win[1234, 9] += 40                               # a spike for the Hampel filter
    X, An, info = fe.frontend(win)
    json.dump({"amp": win.tolist(), "X": X.tolist(), "A": An.tolist(),
               "sel": info["sel"].tolist(), "snr_db": info["snr_db"]},
              open(os.path.join(OUT, "frontend_case.json"), "w"))
    # decoder: 40 consecutive windows of a noisy oracle probability
    rng = np.random.default_rng(1)
    full = np.zeros(len(tg))
    beats = np.array(json.load(open(path[:-4] + ".json"))["synthetic_truth"]["beats"])
    for b in beats:
        c = int(round((b + 0.18 - tg[0]) * 100))
        if 0 <= c < len(full):
            full[max(c - 8, 0):c + 9] = np.maximum(full[max(c - 8, 0):c + 9],
                                                    np.exp(-0.5 * ((np.arange(max(c - 8, 0), min(c + 9, len(full))) - c) / 4) ** 2))
    full = np.clip(full * rng.uniform(0.5, 1.0, len(full)) + 0.12 * rng.random(len(full)), 0, 1).astype(np.float32)
    phase = np.angle(np.exp(1j * 2 * np.pi * 0.25 * np.arange(len(tg)) / 100))
    conf = np.clip(0.5 + 0.5 * np.sin(np.arange(len(tg)) / 900), 0, 1)
    pr = Prior(0.03, -0.5, 0.06)
    dec = BeatDecoder(pr)
    steps = []
    for k in range(40):
        end = 3000 + 100 * k
        p = full[end - 799:end + 1]
        ph = phase[end - 799:end + 1]
        c = conf[end - 799:end + 1]
        new, prov = dec.step(p, ph, c, end)
        steps.append({"end": end, "p": p.tolist(), "phi": ph.tolist(), "c": c.tolist(),
                      "new": [int(b) for b in new], "prov": [int(b) for b in prov]})
    json.dump({"prior": [pr.a, pr.theta, pr.sigma_rel], "steps": steps, "a_end": dec.prior.a,
               "theta_end": dec.prior.theta}, open(os.path.join(OUT, "decoder_case.json"), "w"))
    print("wrote", OUT, "decoder beats:", sum(len(s["new"]) for s in steps))


if __name__ == "__main__":
    main(sys.argv[1])
