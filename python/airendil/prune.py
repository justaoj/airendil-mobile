"""Iterative structured pruning (L1 filter norm) vs unstructured magnitude pruning.

    python3 -m airendil.prune --data ../data/raw --ckpt ../models/checkpoints/B2_final.pt
    python3 -m airendil.prune --data ../data/raw --folds          # anchor gain per sparsity

Structured: each TCN block keeps 75/50/25 % of its inner channels (removed whole, so
the dense model shrinks). FiLM rows for removed channels go with them; the FiLM hidden
layer stays dense. Unstructured control zeroes the same share of block weights.
Torch-Pruning (DepGraph) is not needed for this fixed architecture; the index-based
surgery below is exact and easy to check (test_prune in tests/).
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import torch

from .dataset import load_dir, prepare_session
from .decoder import Prior
from .model import BeatTCN, build, count_macs, count_params
from .train import make_arrays, stream_eval, summarize, train_model

KEEPS = (0.75, 0.5, 0.25)


def prune_structured(model: BeatTCN, keep: float) -> BeatTCN:
    cfg = copy.deepcopy(model.cfg)
    S = sum(cfg["inner"])
    orig = cfg.setdefault("inner0", list(cfg["inner"]))     # widths before any pruning
    keep_idx, new_inner = [], []
    for blk, m0 in zip(model.blocks, orig):
        w = blk.c1.conv.weight.detach()
        score = w.abs().sum(dim=(1, 2))                        # L1 norm per output filter
        k = min(max(1, int(round(m0 * keep))), blk.m)
        idx = torch.sort(torch.topk(score, k).indices).values
        keep_idx.append(idx); new_inner.append(k)
    cfg["inner"] = new_inner
    new = build(cfg)
    sd_old = model.state_dict()
    sd = new.state_dict()
    for name in ("inp.weight", "inp.bias", "out.weight", "out.bias", "film_h.weight", "film_h.bias"):
        sd[name] = sd_old[name].clone()
    rows_g, rows_b, off = [], [], 0
    for i, (idx, m_old) in enumerate(zip(keep_idx, [b.m for b in model.blocks])):
        p = f"blocks.{i}."
        sd[p + "c1.conv.weight"] = sd_old[p + "c1.conv.weight"][idx].clone()
        sd[p + "c1.conv.bias"] = sd_old[p + "c1.conv.bias"][idx].clone()
        sd[p + "c2.conv.weight"] = sd_old[p + "c2.conv.weight"][:, idx].clone()
        sd[p + "c2.conv.bias"] = sd_old[p + "c2.conv.bias"].clone()
        rows_g.append(off + idx)
        rows_b.append(S + off + idx)
        off += m_old
    rows = torch.cat(rows_g + rows_b)
    sd["film_out.weight"] = sd_old["film_out.weight"][rows].clone()
    sd["film_out.bias"] = sd_old["film_out.bias"][rows].clone()
    new.load_state_dict(sd)
    return new


def unstructured_masks(model: BeatTCN, sparsity: float):
    ws = [b.c1.conv.weight for b in model.blocks] + [b.c2.conv.weight for b in model.blocks]
    allw = torch.cat([w.detach().abs().flatten() for w in ws])
    thr = torch.quantile(allw, sparsity)
    masks = {w: (w.detach().abs() > thr).float() for w in ws}
    with torch.no_grad():
        for w, m in masks.items():
            w.mul_(m)
    return masks


def sweep(model, X, A, Y, ft_epochs=4, steps_per_level=2):
    """Iterative prune + fine-tune. Returns {keep: (structured_model, unstructured_model)}."""
    out = {1.0: (copy.deepcopy(model), copy.deepcopy(model))}
    cur = copy.deepcopy(model)
    prev = 1.0
    for keep in KEEPS:
        for s in range(1, steps_per_level + 1):
            k = prev + (keep - prev) * s / steps_per_level
            cur = prune_structured(cur, k)
            train_model(cur, X, A, Y, epochs=ft_epochs, lr=5e-4, log=False)
        un = copy.deepcopy(model)
        masks = unstructured_masks(un, 1.0 - keep)
        train_model(un, X, A, Y, epochs=ft_epochs * steps_per_level, lr=5e-4, masks=masks, log=False)
        out[keep] = (copy.deepcopy(cur), un)
        prev = keep
    return out


def describe(m):
    return {"params": count_params(m), "params_nonzero": count_params(m, nonzero=True),
            "macs": count_macs(m), "inner": m.cfg["inner"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/raw")
    ap.add_argument("--ckpt", help="final model to prune (from train.py --final)")
    ap.add_argument("--folds", action="store_true", help="per-fold sweep for B1 and B2 (anchor gain vs sparsity)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--ft-epochs", type=int, default=4)
    ap.add_argument("--prior", default="../models/prior.json")
    ap.add_argument("--out", default="../models/pruned")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prior = Prior.load(args.prior) if os.path.exists(args.prior) else Prior()
    data = load_dir(args.data, hop=50)

    if args.ckpt:
        ck = torch.load(args.ckpt)
        model = build(ck["cfg"]); model.load_state_dict(ck["state"])
        v = ck["variant"]
        X, A, Y = make_arrays(list(data.values()), v)
        res = sweep(model, X, A, Y, args.ft_epochs)
        for keep, (ms, mu) in res.items():
            tag = f"{v}_keep{int(keep * 100)}"
            torch.save({"cfg": ms.cfg, "state": ms.state_dict(), "variant": v, "kind": "structured", "keep": keep},
                       os.path.join(args.out, tag + "_structured.pt"))
            if keep < 1.0:
                torch.save({"cfg": mu.cfg, "state": mu.state_dict(), "variant": v, "kind": "unstructured", "keep": keep},
                           os.path.join(args.out, tag + "_unstructured.pt"))
            print(tag, describe(ms))
        return

    if args.folds:
        days = sorted({int(d["day"]) for d in data.values()})
        table = {}
        for v in ("B1", "B2"):
            per = {}
            for day in days:
                tr = [d for d in data.values() if int(d["day"]) != day]
                te = [p for p, d in data.items() if int(d["day"]) == day]
                X, A, Y = make_arrays(tr, v)
                m = BeatTCN(use_anchor=(v == "B2"))
                train_model(m, X, A, Y, epochs=args.epochs, log=False)
                for keep, (ms, mu) in sweep(m, X, A, Y, args.ft_epochs).items():
                    for kind, mm in (("structured", ms), ("unstructured", mu)):
                        if keep == 1.0 and kind == "unstructured":
                            continue
                        for p in te:
                            r = stream_eval(mm, prepare_session(p, 100, False), v, prior)
                            per.setdefault(f"{kind}_{keep}", []).append(r)
                print(v, "day", day, "done")
            table[v] = {k: summarize(r) for k, r in per.items()}
        gain = {k: table["B2"][k]["ppv"] - table["B1"][k]["ppv"] for k in table["B2"]}
        with open(os.path.join(args.out, "anchor_gain_vs_sparsity.json"), "w") as f:
            json.dump({"table": table, "ppv_gain": gain}, f, indent=1)
        print(json.dumps(gain, indent=1))


if __name__ == "__main__":
    main()
