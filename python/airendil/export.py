"""Export checkpoints to LiteRT (.tflite) for the app, with a JSON sidecar.

    python3 -m airendil.export ../models/pruned/*.pt --out ../models/tflite
    python3 -m airendil.export ../models/pruned/*.pt --quant fp32,dyn8,int8 --calib-data ../data/raw --calib-exclude-days 2

Input names/shapes the app expects: X [1,8,800] float32, A [1,5,800] float32 -> [1,800].
Run on Linux or in Colab if AI Edge Torch fails to install on macOS (see guide).
Copy the .tflite + .json pairs to the phone:
    adb push ../models/tflite/. /sdcard/Android/data/kr.snu.airendil/files/models/
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .model import build, count_macs, count_params


def _converter():
    try:
        import litert_torch as conv          # newer name
        return conv
    except ImportError:
        import ai_edge_torch as conv
        return conv


QUANT_MODES = ("fp32", "dyn8", "int8")


def _litert_inputs(path):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path)
    sig = it.get_signature_list()
    key = next(iter(sig))
    names = sig[key]["inputs"]
    shapes = {d["name"]: d["shape"] for d in it.get_input_details()}
    return key, names, shapes


def _sig_names(path):
    """Map signature input names to (X, A) by checking the channel count."""
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path)
    key = next(iter(it.get_signature_list()))
    run = it.get_signature_runner(key)
    det = run.get_input_details()
    nx = next(n for n, d in det.items() if d["shape"][1] == 8)
    na = next(n for n, d in det.items() if d["shape"][1] == 5)
    return key, nx, na


def quantize(float_path, mode, calib=None, out_path=None):
    """Post-training quantization of a float .tflite with AI Edge Quantizer.

    dyn8: int8 weights, float activations (dynamic range). No calibration data.
    int8: int8 weights and activations (static). Needs calib = (X [N,8,800], A [N,5,800]).
    """
    try:
        from litert_quantizer import quantizer, recipe
    except ImportError:
        from ai_edge_quantizer import quantizer, recipe
    out_path = out_path or float_path.replace(".tflite", f"_{mode}.tflite")
    qt = quantizer.Quantizer(float_path)
    if mode == "dyn8":
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        res = qt.quantize()
    elif mode == "int8":
        if calib is None:
            raise ValueError("int8 needs calibration windows (--calib-data)")
        qt.load_quantization_recipe(recipe.static_wi8_ai8())
        key, nx, na = _sig_names(float_path)
        X, A = calib
        samples = [{nx: X[i:i + 1].astype(np.float32), na: A[i:i + 1].astype(np.float32)} for i in range(len(X))]
        cal = qt.calibrate({key: samples})
        res = qt.quantize(cal)
    else:
        raise ValueError(mode)
    res.export_model(out_path, overwrite=True)
    return out_path


def _qp(qp):
    return None if qp is None else {"scale": float(qp["scales"][0]), "zero_point": int(qp["zero_points"][0])}


class LiteRTModel:
    """Run a .tflite like the torch model: (X [B,8,800], A [B,5,800]) -> logits torch [B,800]."""

    def __init__(self, path, threads=1):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=path, num_threads=threads)
        key, self.nx, self.na = _sig_names(path)
        self.run = self.it.get_signature_runner(key)
        od = self.run.get_output_details()
        self.out = next(iter(od))
        ind = self.run.get_input_details()
        # static int8 models take int8 inputs and give int8 outputs; (scale, zero point) convert
        self.qx = ind[self.nx]["quantization_parameters"] if ind[self.nx]["dtype"] == np.int8 else None
        self.qa = ind[self.na]["quantization_parameters"] if ind[self.na]["dtype"] == np.int8 else None
        self.qy = od[self.out]["quantization_parameters"] if od[self.out]["dtype"] == np.int8 else None
        self.io = {"x": _qp(self.qx), "a": _qp(self.qa), "y": _qp(self.qy)}

    def eval(self):
        return self

    @staticmethod
    def _q(v, qp):
        if qp is None:
            return v.astype(np.float32)
        s, z = qp["scales"][0], qp["zero_points"][0]
        return np.clip(np.round(v / s) + z, -128, 127).astype(np.int8)

    def __call__(self, X, A):
        X = np.asarray(X, np.float32); A = np.asarray(A, np.float32)
        ys = []
        for i in range(len(X)):
            y = self.run(**{self.nx: self._q(X[i:i + 1], self.qx), self.na: self._q(A[i:i + 1], self.qa)})[self.out]
            if self.qy is not None:
                y = (y.astype(np.float32) - self.qy["zero_points"][0]) * self.qy["scales"][0]
            ys.append(y)
        return torch.tensor(np.concatenate(ys).reshape(len(X), -1))

    def latency_ms(self, n=200, warm=20):
        import time
        X = np.random.randn(1, 8, 800).astype(np.float32); A = np.random.randn(1, 5, 800).astype(np.float32)
        feed = {self.nx: self._q(X, self.qx), self.na: self._q(A, self.qa)}
        for _ in range(warm):
            self.run(**feed)
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); self.run(**feed); t.append(time.perf_counter() - t0)
        return float(np.median(t) * 1e3), float(np.percentile(t, 95) * 1e3)


def export_one(ckpt_path, out_dir, metrics=None, quant=("fp32",), calib=None):
    ck = torch.load(ckpt_path)
    m = build(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
    name = os.path.splitext(os.path.basename(ckpt_path))[0]
    X = torch.randn(1, 8, 800); A = torch.randn(1, 5, 800)
    conv = _converter()
    edge = conv.convert(m, (X, A))
    path = os.path.join(out_dir, name + ".tflite")
    edge.export(path)
    # verify with the LiteRT interpreter
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    ins = it.get_input_details()
    order = sorted(ins, key=lambda d: d["shape"][1], reverse=True)    # 8-channel first
    it.set_tensor(order[0]["index"], X.numpy()); it.set_tensor(order[1]["index"], A.numpy())
    it.invoke()
    y = it.get_tensor(it.get_output_details()[0]["index"])
    ref = m(X, A).detach().numpy()
    err = float(np.abs(y.reshape(ref.shape) - ref).max())
    side = {"name": name, "variant": ck.get("variant"), "kind": ck.get("kind", "dense"),
            "keep": ck.get("keep", 1.0), "params": count_params(m),
            "params_nonzero": count_params(m, nonzero=True), "macs": count_macs(m),
            "file_bytes": os.path.getsize(path), "max_abs_err_vs_torch": err,
            "inputs": [{"name": d["name"], "shape": d["shape"].tolist()} for d in ins],
            "quant": "fp32", "io_quant": {"x": None, "a": None, "y": None}, "metrics": metrics or {}}
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(side, f, indent=1)
    print(f"{name}: {side['file_bytes'] / 1024:.0f} KB, {side['params']} params, "
          f"{side['macs'] / 1e6:.1f} MMAC, max err {err:.2e}")
    paths = {"fp32": path}
    for q in quant:
        if q == "fp32":
            continue
        qp = quantize(path, q, calib, os.path.join(out_dir, f"{name}_{q}.tflite"))
        lm = LiteRTModel(qp)
        qy = lm(X.numpy(), A.numpy()).numpy()
        qs = dict(side, name=f"{name}_{q}", quant=q, file_bytes=os.path.getsize(qp), io_quant=lm.io,
                  max_abs_err_vs_torch=float(np.abs(qy.reshape(ref.shape) - ref).max()))
        with open(os.path.join(out_dir, f"{name}_{q}.json"), "w") as f:
            json.dump(qs, f, indent=1)
        print(f"{name}_{q}: {qs['file_bytes'] / 1024:.0f} KB, max err {qs['max_abs_err_vs_torch']:.2e}")
        paths[q] = qp
    return paths


def calib_windows(data_dir, n=200, seed=0, exclude_days=()):
    """Random training windows for static int8 calibration."""
    from .dataset import load_dir
    data = [d for d in load_dir(data_dir, hop=50).values() if int(d["day"]) not in exclude_days]
    X = np.concatenate([d["X"] for d in data]); A = np.concatenate([d["A"] for d in data])
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    return X[idx], A[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default="../models/tflite")
    ap.add_argument("--metrics", help="optional JSON {ckpt_name: {f1:..,...}} to embed")
    ap.add_argument("--quant", default="fp32", help="comma list of fp32,dyn8,int8")
    ap.add_argument("--calib-data", help="recordings dir for int8 calibration windows")
    ap.add_argument("--calib-exclude-days", default="", help="days to keep out of calibration (test days)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    met = json.load(open(args.metrics)) if args.metrics else {}
    quant = [q for q in args.quant.split(",") if q]
    assert all(q in QUANT_MODES for q in quant), quant
    calib = None
    if "int8" in quant:
        ex = tuple(int(d) for d in args.calib_exclude_days.split(",") if d)
        calib = calib_windows(args.calib_data, exclude_days=ex)
    for c in args.ckpts:
        export_one(c, args.out, met.get(os.path.splitext(os.path.basename(c))[0]), quant, calib)


if __name__ == "__main__":
    main()
