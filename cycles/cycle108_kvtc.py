"""Cycle 108, gem #39: KV-cache transform coding (KVTC idea) on the 500M, against what Rion does now
(no compression) and the plain alternative (llama.cpp-style q8_0 / q4_0 block quantization).

Method, per window of the held-out text (data/pretrain_v2 val, the 500M's own tokenizer):
  1. prefill the first 448 tokens -> the KV cache (24 layers x (k, v), each (1, 20, T, 64)).
  2. compress + decompress that cache with one method (the first 4 "sink" tokens and the last 32 stay
     exact, as KVTC does).
  3. feed the next 65 tokens against the decompressed cache and score the last 64: mean NLL.
The quality cost is the NLL increase over the exact cache; the gain is the bits per value.

KVTC as built here (simplified): keys are un-rotated (RoPE removed) first, then per layer a PCA basis
fitted on calibration windows (separate for K and V over all 1280 dims), keep the top r components, and
quantize each kept coefficient uniformly with a per-component scale from calibration. No entropy coding,
so the real KVTC ratio would be a bit better than reported here.

  python cycles/cycle108_kvtc.py --windows 48 --calib 12        (CPU, ~15 min)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rion_transformer import RionConfig, apply_rope, load_for_inference  # noqa: E402

PREFIX, SUFFIX, SINKS, RECENT = 448, 65, 4, 32


def windows(n, seed):
    data = np.memmap(os.path.join(ROOT, "data/pretrain_v2/val.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(data) - PREFIX - SUFFIX - 1, size=n)
    return [torch.from_numpy(data[i:i + PREFIX + SUFFIX].astype(np.int64))[None] for i in ix]


def unrope(k, freqs):
    return apply_rope(k, freqs[:k.shape[2]].conj())


def rerope(k, freqs):
    return apply_rope(k, freqs[:k.shape[2]])


def flat(t):          # (1,H,T,hd) -> (T, H*hd)
    return t[0].transpose(0, 1).reshape(t.shape[2], -1).float()


def unflat(x, like):
    _, H, T, hd = like.shape
    return x.reshape(T, H, hd).transpose(0, 1)[None].to(like.dtype)


def block_quant(x, bits, block=32):
    """llama.cpp-style: blocks of 32 values along the feature dim, one scale per block, symmetric ints."""
    T, D = x.shape
    xb = x.reshape(T, D // block, block)
    qmax = 2 ** (bits - 1) - 1
    s = xb.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(xb / s).clamp(-qmax - 1, qmax) * s).reshape(T, D)


class PCA:
    def __init__(self, samples, r, bits):
        X = torch.cat(samples)
        self.mu = X.mean(0)
        _, _, Vt = torch.linalg.svd(X - self.mu, full_matrices=False)
        self.P = Vt[:r].T                                   # (D, r)
        c = (X - self.mu) @ self.P
        self.qmax = 2 ** (bits - 1) - 1
        self.scale = torch.quantile(c.abs(), 0.999, dim=0).clamp_min(1e-8) / self.qmax   # per component

    def __call__(self, x):
        c = (x - self.mu) @ self.P
        c = torch.round(c / self.scale).clamp(-self.qmax - 1, self.qmax) * self.scale
        return c @ self.P.T + self.mu


def apply(past, method, freqs):
    out = []
    for li, (k, v) in enumerate(past):
        T = k.shape[2]
        mid = slice(SINKS, T - RECENT)
        kk, vv = k.clone(), v.clone()
        if method["kind"] == "block":
            kk[:, :, mid] = unflat(block_quant(flat(k[:, :, mid]), method["bits"]), k[:, :, mid])
            vv[:, :, mid] = unflat(block_quant(flat(v[:, :, mid]), method["bits"]), v[:, :, mid])
        elif method["kind"] == "pca":
            ku = unrope(k, freqs)
            ku[:, :, mid] = unflat(method["pk"][li](flat(ku[:, :, mid])), ku[:, :, mid])
            kk = rerope(ku, freqs)
            kk[:, :, :SINKS], kk[:, :, T - RECENT:] = k[:, :, :SINKS], k[:, :, T - RECENT:]
            vv[:, :, mid] = unflat(method["pv"][li](flat(v[:, :, mid])), v[:, :, mid])
        out.append((kk, vv))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--windows", type=int, default=48)
    ap.add_argument("--calib", type=int, default=12)
    ap.add_argument("--out", default="data/cycle108/kvtc.json")
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    cfg = RionConfig.rion_500m(vocab_size=32000)
    model = load_for_inference(cfg, os.path.join(ROOT, a.ckpt), torch.float32, torch.device("cpu"))
    model.eval()
    freqs = model.rope_freqs
    D = cfg.d_model

    def prefill(w):
        _, _, past = model(w[:, :PREFIX], return_cache=True)
        return past

    def score(w, past):
        lg, _, _ = model(w[:, PREFIX:-1], past_key_values=past, start_pos=PREFIX, return_cache=True)
        return F.cross_entropy(lg[0].float(), w[0, PREFIX + 1:], reduction="mean").item()

    t0 = time.time()
    ks = [[] for _ in range(cfg.n_layers)]
    vs = [[] for _ in range(cfg.n_layers)]
    for w in windows(a.calib, seed=7):
        for li, (k, v) in enumerate(prefill(w)):
            ks[li].append(flat(unrope(k, freqs)[:, :, SINKS:PREFIX - RECENT]))
            vs[li].append(flat(v[:, :, SINKS:PREFIX - RECENT]))
    print(f"calibrated on {a.calib} windows ({time.time() - t0:.0f}s)", flush=True)

    methods = [{"name": "exact (now)", "kind": "exact", "bits_per_value": 16}]
    for b in (8, 4):
        methods.append({"name": f"q{b} blocks (llama.cpp-style)", "kind": "block", "bits": b,
                        "bits_per_value": b + 16 / 32})
    for frac, b in ((2, 8), (4, 8), (4, 4), (8, 4)):
        r = D // frac
        methods.append({"name": f"KVTC r={r} {b}-bit", "kind": "pca", "bits_per_value": r * b / D,
                        "pk": [PCA(ks[li], r, b) for li in range(cfg.n_layers)],
                        "pv": [PCA(vs[li], r, b) for li in range(cfg.n_layers)]})
    del ks, vs
    print(f"bases fitted ({time.time() - t0:.0f}s)", flush=True)

    nll = {m["name"]: [] for m in methods}
    for i, w in enumerate(windows(a.windows, seed=1234)):
        past = prefill(w)
        for m in methods:
            nll[m["name"]].append(score(w, past if m["kind"] == "exact" else apply(past, m, freqs)))
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{a.windows} windows ({time.time() - t0:.0f}s)", flush=True)

    base = np.array(nll["exact (now)"])
    rows = []
    kv_bytes_tok = 2 * cfg.n_layers * D * 2                         # bf16 K+V per token
    for m in methods:
        x = np.array(nll[m["name"]])
        d = x - base
        rows.append({"method": m["name"], "bits_per_value": round(m["bits_per_value"], 2),
                     "ratio_vs_bf16": round(16 / m["bits_per_value"], 1),
                     "nll": round(float(x.mean()), 4), "delta_nll": round(float(d.mean()), 4),
                     "delta_ci95": round(float(1.96 * d.std(ddof=1) / math.sqrt(len(d))), 4) if len(d) > 1 else 0,
                     "ppl_change_pct": round(100 * (math.exp(float(d.mean())) - 1), 2),
                     "kv_mb_at_1024": round(kv_bytes_tok * 1024 * m["bits_per_value"] / 16 / 1e6, 1)})
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump({"windows": a.windows, "calib": a.calib, "rows": rows}, open(os.path.join(ROOT, a.out), "w"), indent=1)
    print(f"\n{'method':32s} {'bits':>5s} {'ratio':>6s} {'ΔNLL':>8s} {'±95%':>7s} {'ppl %':>7s} {'MB@1024':>8s}")
    for r in rows:
        print(f"{r['method']:32s} {r['bits_per_value']:5.2f} {r['ratio_vs_bf16']:6.1f} {r['delta_nll']:8.4f} "
              f"{r['delta_ci95']:7.4f} {r['ppl_change_pct']:7.2f} {r['kv_mb_at_1024']:8.1f}")


if __name__ == "__main__":
    main()
