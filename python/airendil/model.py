"""TCN (centred dilated convs by default; causal=True available) with FiLM conditioning on the breathing anchor.

Residual stream width C; each block: causal conv (C->M_i) -> FiLM(M_i) -> ReLU ->
causal conv (M_i->C) + residual. Structured pruning removes inner channels M_i; the
FiLM generator's hidden layer stays dense and its output rows for a removed channel go
with that channel (a FiLM row for a channel that no longer exists has nothing to modulate).

Inputs  X [B, 8, T]  cardiac band channels
        A [B, 5, T]  sin phi, cos phi, b, g, c
Output  logits [B, T]
All variants take both inputs so the app can swap .tflite files freely; B1 ignores A.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_IN, N_ANCHOR = 8, 5


class CausalConv(nn.Module):
    """Dilated conv. causal=True pads left only; causal=False pads both sides (centred).
    The decoder commits beats 2 s late, so the default uses look-ahead inside the window."""
    def __init__(self, cin, cout, k, d, causal=False):
        super().__init__()
        p = (k - 1) * d
        self.pad = (p, 0) if causal else (p // 2, p - p // 2)
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(F.pad(x, self.pad))


class Block(nn.Module):
    def __init__(self, c, m, d, k=3, causal=False):
        super().__init__()
        self.c1 = CausalConv(c, m, k, d, causal)
        self.c2 = CausalConv(m, c, k, d, causal)
        self.m = m

    def forward(self, x, gamma, beta, use_film: bool):
        h = self.c1(x)
        if use_film:
            h = h * (1.0 + gamma) + beta
        return x + self.c2(F.relu(h))


class BeatTCN(nn.Module):
    def __init__(self, c=32, inner=None, dilations=(1, 2, 4, 8, 16, 32), hidden=32, use_anchor=True, causal=False):
        super().__init__()
        inner = list(inner) if inner is not None else [c] * len(dilations)
        self.cfg = dict(c=c, inner=inner, dilations=list(dilations), hidden=hidden, use_anchor=use_anchor,
                        causal=causal)
        self.use_anchor = use_anchor
        self.inp = nn.Conv1d(N_IN, c, 1)
        self.blocks = nn.ModuleList(Block(c, m, d, causal=causal) for m, d in zip(inner, dilations))
        self.film_h = nn.Conv1d(N_ANCHOR, hidden, 1)
        self.film_out = nn.Conv1d(hidden, 2 * sum(inner), 1)
        nn.init.zeros_(self.film_out.weight)
        nn.init.zeros_(self.film_out.bias)          # starts as identity FiLM
        self.out = nn.Conv1d(c, 1, 1)

    def forward(self, X, A):
        x = self.inp(X)
        if self.use_anchor:
            fo = self.film_out(F.relu(self.film_h(A)))
        off = 0
        for blk in self.blocks:
            if self.use_anchor:
                g = fo[:, off:off + blk.m]
                b = fo[:, sum(self.cfg["inner"]) + off: sum(self.cfg["inner"]) + off + blk.m]
            else:
                g = b = None
            x = blk(x, g, b, self.use_anchor)
            off += blk.m
        return self.out(F.relu(x))[:, 0]


def count_params(m: nn.Module, nonzero=False) -> int:
    if nonzero:
        return int(sum((p != 0).sum().item() for p in m.parameters()))
    return int(sum(p.numel() for p in m.parameters()))


def count_macs(m: BeatTCN, T=800) -> int:
    c, inner, h = m.cfg["c"], m.cfg["inner"], m.cfg["hidden"]
    macs = N_IN * c + c
    for mi in inner:
        macs += 3 * c * mi * 2
    if m.use_anchor:
        macs += N_ANCHOR * h + h * 2 * sum(inner)
    return macs * T


def build(cfg: dict) -> BeatTCN:
    m = BeatTCN(c=cfg["c"], inner=cfg["inner"], dilations=cfg["dilations"],
                hidden=cfg["hidden"], use_anchor=cfg["use_anchor"], causal=cfg.get("causal", False))
    if "inner0" in cfg:
        m.cfg["inner0"] = list(cfg["inner0"])
    return m
