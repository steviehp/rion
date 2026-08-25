"""
cycle62_meta_lr.py  --  "Learns to train faster as it trains" on the 5070 Ti.

CUDA-aware experiment: trains a small GPT on a self-contained synthetic char task with
three SGD variants and compares how fast each descends:

    fixed_good     SGD at a well-chosen LR (baseline ceiling)
    fixed_small    SGD at 10x-too-small LR  (baseline floor)
    hd_from_small  SGD + HYPERGRADIENT LR adaptation, started from the too-small LR

Hypergradient rule (normalized, scale-invariant, minibatch-robust via EMA):
    cos_t   = <g_t, g_{t-1}> / (||g_t|| ||g_{t-1}||)         # gradient agreement
    s_t     = 0.9*s_{t-1} + 0.1*cos_t                        # smooth the noisy signal
    lr_t    = clip( lr_{t-1} * (1 + mu * s_t), lr_min, lr_max )
Consecutive gradients agree -> LR rises (accelerate); disagree -> LR falls (stabilize).

This mirrors cycle62_meta_lr_numpy.py (CPU mechanism proof). Self-contained: no external
data/tokenizer needed. Runs in seconds on a 5070 Ti.

Usage:
    python cycles/cycle62_meta_lr.py                 # auto GPU if available
    python cycles/cycle62_meta_lr.py --gpu 0         # pin a GPU (set before torch import)
    python cycles/cycle62_meta_lr.py --steps 2000 --mu 0.10
Outputs: cycles/results/cycle62/{curves.png, results.json}
"""
import os
import sys
import json
import time
import math
import argparse
from pathlib import Path

# --- GPU pinning BEFORE importing torch (repo convention) ---
_ap = argparse.ArgumentParser()
_ap.add_argument("--gpu", default=None, help="CUDA device index to pin (e.g. 0)")
_ap.add_argument("--steps", type=int, default=1500)
_ap.add_argument("--batch", type=int, default=32)
_ap.add_argument("--block", type=int, default=64)
_ap.add_argument("--mu", type=float, default=0.10, help="hypergradient gain")
_ap.add_argument("--lr_good", type=float, default=0.5)
_ap.add_argument("--small_factor", type=float, default=10.0)
_ap.add_argument("--seed", type=int, default=0)
ARGS = _ap.parse_args()
if ARGS.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ARGS.gpu)

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(__file__).parent / "results" / "cycle62"
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(ARGS.seed)

# ---------------- self-contained synthetic char corpus ----------------
# A seeded order-2 Markov chain over a small alphabet -> learnable n-gram structure.
VOCAB = 32
def make_corpus(n_chars=120_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    # sparse-ish transition tensor T[a,b] -> distribution over next char
    T = torch.rand(VOCAB, VOCAB, VOCAB, generator=g) ** 5      # peaky -> real structure
    T = T / T.sum(-1, keepdim=True)
    data = [0, 1]
    for _ in range(n_chars):
        p = T[data[-2], data[-1]]
        data.append(int(torch.multinomial(p, 1, generator=g)))
    return torch.tensor(data, dtype=torch.long)

DATA = make_corpus(seed=ARGS.seed).to(DEVICE)
SPLIT = int(0.9 * len(DATA))
TRAIN, VAL = DATA[:SPLIT], DATA[SPLIT:]

def get_batch(src):
    ix = torch.randint(0, len(src) - ARGS.block - 1, (ARGS.batch,), device=DEVICE)
    x = torch.stack([src[i:i + ARGS.block] for i in ix])
    y = torch.stack([src[i + 1:i + 1 + ARGS.block] for i in ix])
    return x, y

# ---------------- minimal GPT ----------------
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab=VOCAB, d=128, h=4, n=3, block=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(n)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.block = block
    def forward(self, idx):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

def new_model():
    torch.manual_seed(ARGS.seed)          # identical init across runs -> fair comparison
    return GPT(block=ARGS.block).to(DEVICE)

def loss_on(model, src, iters=20):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(iters):
            x, y = get_batch(src)
            tot += F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1)).item()
    model.train()
    return tot / iters

# ---------------- training loops ----------------
def flat_grad(params):
    return torch.cat([p.grad.detach().flatten() for p in params if p.grad is not None])

def train(mode, lr0, mu=0.0, lr_min=1e-4, lr_max=10.0):
    model = new_model()
    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(lr0)
    g_prev = None
    s = 0.0
    losses, lrs = [], []
    for t in range(ARGS.steps):
        x, y = get_batch(TRAIN)
        loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1))
        model.zero_grad(set_to_none=True)
        loss.backward()
        g = flat_grad(params)
        if mode == "hd" and g_prev is not None:
            cos = float(torch.dot(g, g_prev) / (g.norm() * g_prev.norm() + 1e-12))
            s = 0.9 * s + 0.1 * cos                       # EMA-smooth the noisy signal
            lr = float(min(max(lr * (1.0 + mu * s), lr_min), lr_max))
        with torch.no_grad():
            i = 0
            for p in params:
                n = p.numel()
                p.add_(g[i:i + n].view_as(p), alpha=-lr)   # manual SGD step at current lr
                i += n
        g_prev = g
        losses.append(loss.item()); lrs.append(lr)
    return losses, lrs, loss_on(model, VAL)

if __name__ == "__main__":
    print(f"device={DEVICE}  steps={ARGS.steps}  vocab={VOCAB}  params~"
          f"{sum(p.numel() for p in new_model().parameters())/1e6:.2f}M")
    t0 = time.time()
    lr_good = ARGS.lr_good
    lr_small = ARGS.lr_good / ARGS.small_factor
    runs = {}
    runs["fixed_good"]   = train("fixed", lr_good)
    runs["fixed_small"]  = train("fixed", lr_small)
    runs["hd_from_small"] = train("hd", lr_small, mu=ARGS.mu)

    curves = {k: v[0] for k, v in runs.items()}
    lrtraj = {k: v[1] for k, v in runs.items()}
    val = {k: v[2] for k, v in runs.items()}

    def smooth(a, k=25):
        if len(a) < k: return a
        import numpy as np
        return list(np.convolve(a, np.ones(k) / k, mode="valid"))
    best = min(min(c) for c in curves.values())
    thr = best * 1.10
    def s2t(c):
        for i, v in enumerate(c):
            if v <= thr: return i
        return None
    steps_to = {k: s2t(smooth(c)) for k, c in curves.items()}
    hd = lrtraj["hd_from_small"]
    traj = {"start": hd[0], "peak": max(hd), "peak_step": int(max(range(len(hd)), key=lambda i: hd[i])),
            "end": hd[-1], "rose_x": round(max(hd) / hd[0], 2), "lr_good": lr_good}

    results = {"device": DEVICE, "steps": ARGS.steps, "mu": ARGS.mu,
               "lr_good": lr_good, "lr_small": lr_small,
               "threshold": thr, "best_train_loss": best,
               "steps_to_threshold": steps_to, "final_val_loss": val,
               "hd_lr_trajectory": traj, "wall_s": round(time.time() - t0, 1)}
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    try:
        import numpy as np, matplotlib
        matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
        col = {"fixed_good": "#2ca02c", "fixed_small": "#d62728", "hd_from_small": "#1f77b4"}
        for k, c in curves.items():
            a1.plot(smooth(c), label=k, color=col[k], lw=1.6)
        a1.axhline(thr, ls="--", c="gray", lw=1)
        a1.set_xlabel("step"); a1.set_ylabel("train CE (smoothed)"); a1.set_title("Loss curves"); a1.legend()
        a2.plot(hd, color="#1f77b4", lw=1.6); a2.axhline(lr_good, ls="--", c="#2ca02c", lw=1, label="lr_good")
        a2.axhline(lr_small, ls=":", c="#d62728", lw=1, label="lr_small (HD start)")
        a2.set_xlabel("step"); a2.set_ylabel("effective LR"); a2.set_title("HD LR trajectory"); a2.legend()
        fig.tight_layout(); fig.savefig(OUT / "curves.png", dpi=110)
    except Exception as e:
        print("plot skipped:", e)

    print("=== cycle62 meta-LR (GPT) ===")
    print("steps to threshold:", steps_to)
    print("final val loss:", {k: round(v, 4) for k, v in val.items()})
    print(f"HD lr: {traj['start']:.4f} -> peak {traj['peak']:.4f} @step {traj['peak_step']} "
          f"-> end {traj['end']:.4f}  (rose {traj['rose_x']}x; lr_good={lr_good})")
    print(f"wall {results['wall_s']}s   artifacts -> {OUT}")
