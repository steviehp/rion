"""
cycle63_meta_lr.py  --  Per-group LRs driven by microbatch-SNR, on the 5070 Ti.

Cycle 63 method (see docs/plans/cycle63_spec.md). Each top-level module (embeddings, each
transformer block, head) is a GROUP with its own learning rate. Every step uses two microbatch
halves to get, per group:
    snr_g   = max(0, cos(gradA_g, gradB_g))          # is the gradient clean? (confidence >=0)
    cstep_g = cos(grad_g, ema_grad_g)                # overshoot brake (sign), on a denoised ref
    lr_g   *= (1 + mu * snr_g * EMA(cstep_g))         # SNR scales magnitude, cstep sets direction
Compared against fixed-good, fixed-small, and scalar hypergradient (cycle 62), all from the same
init. Self-contained synthetic char task; runs in seconds on a 5070 Ti.

Usage:  python cycles/cycle63_meta_lr.py --gpu 0
Outputs: cycles/results/cycle63/{curves.png, results.json}
"""
import os, sys, json, time, argparse
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--gpu", default=None)
_ap.add_argument("--steps", type=int, default=1500)
_ap.add_argument("--batch", type=int, default=64)        # split into two halves for SNR
_ap.add_argument("--block", type=int, default=64)
_ap.add_argument("--mu", type=float, default=0.15)
_ap.add_argument("--lr_good", type=float, default=0.5)
_ap.add_argument("--small_factor", type=float, default=10.0)
_ap.add_argument("--seed", type=int, default=0)
ARGS = _ap.parse_args()
if ARGS.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ARGS.gpu)

import torch, torch.nn as nn, torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(__file__).parent / "results" / "cycle63"; OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(ARGS.seed)
VOCAB = 32


def make_corpus(n=120_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = torch.rand(VOCAB, VOCAB, VOCAB, generator=g) ** 5
    T = T / T.sum(-1, keepdim=True)
    d = [0, 1]
    for _ in range(n):
        d.append(int(torch.multinomial(T[d[-2], d[-1]], 1, generator=g)))
    return torch.tensor(d, dtype=torch.long)

DATA = make_corpus(seed=ARGS.seed).to(DEVICE)
SP = int(0.9 * len(DATA)); TRAIN, VAL = DATA[:SP], DATA[SP:]

def get_batch(src, bs):
    ix = torch.randint(0, len(src) - ARGS.block - 1, (bs,), device=DEVICE)
    x = torch.stack([src[i:i + ARGS.block] for i in ix])
    y = torch.stack([src[i + 1:i + 1 + ARGS.block] for i in ix])
    return x, y


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        T = x.size(1)
        m = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=m, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, d=128, h=4, n=3, block=64):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d); self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(n)])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, VOCAB)
    def forward(self, idx):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

def new_model():
    torch.manual_seed(ARGS.seed)
    return GPT(block=ARGS.block).to(DEVICE)

def group_of(name):
    parts = name.split(".")
    if parts[0] == "blocks":
        return f"blocks.{parts[1]}"
    return parts[0]

def loss_on(model, src, iters=20):
    model.eval(); tot = 0.0
    with torch.no_grad():
        for _ in range(iters):
            x, y = get_batch(src, ARGS.batch)
            tot += F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1)).item()
    model.train(); return tot / iters

def grads(model, x, y):
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1))
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters()}, loss.item()

def cat_group(gd, names):
    return torch.cat([gd[n].flatten() for n in names])

def train(mode, lr0, mu=0.0, lo=1e-4, hi=10.0):
    model = new_model()
    named = [(n, p) for n, p in model.named_parameters()]
    groups = {}
    for n, p in named:
        groups.setdefault(group_of(n), []).append(n)
    pmap = {n: p for n, p in named}

    lr = {g: float(lr0) for g in groups} if mode == "pergroup" else float(lr0)
    s = {g: 0.0 for g in groups}; ema = {g: None for g in groups}
    s_scalar = 0.0; g_prev = None
    losses, lr_scalar_hist = [], []
    lr_hist = {g: [] for g in groups}

    for t in range(ARGS.steps):
        if mode == "pergroup":
            h = ARGS.batch // 2
            xa, ya = get_batch(TRAIN, h); xb, yb = get_batch(TRAIN, h)
            gA, la = grads(model, xa, ya)
            gB, lb = grads(model, xb, yb)
            loss = 0.5 * (la + lb)
            with torch.no_grad():
                for g, names in groups.items():
                    a = cat_group(gA, names); b = cat_group(gB, names)
                    snr = max(0.0, float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)))
                    full = 0.5 * (a + b)
                    if ema[g] is not None:
                        cstep = float(torch.dot(full, ema[g]) / (full.norm() * ema[g].norm() + 1e-12))
                        s[g] = 0.8 * s[g] + 0.2 * cstep
                        lr[g] = float(min(max(lr[g] * (1 + mu * snr * s[g]), lo), hi))
                    ema[g] = full.clone() if ema[g] is None else 0.7 * ema[g] + 0.3 * full
                    for n in names:
                        pmap[n].add_(0.5 * (gA[n] + gB[n]), alpha=-lr[g])
                    lr_hist[g].append(lr[g])
        else:
            x, y = get_batch(TRAIN, ARGS.batch)
            gd, loss = grads(model, x, y)
            flat = torch.cat([gd[n].flatten() for n, _ in named])
            if mode == "hd" and g_prev is not None:
                cos = float(torch.dot(flat, g_prev) / (flat.norm() * g_prev.norm() + 1e-12))
                s_scalar = 0.9 * s_scalar + 0.1 * cos
                lr = float(min(max(lr * (1 + mu * s_scalar), lo), hi))
            with torch.no_grad():
                for n, p in named:
                    p.add_(gd[n], alpha=-lr)
            g_prev = flat; lr_scalar_hist.append(lr)
        losses.append(loss)
    return {"loss": losses, "lr_grp": lr_hist, "lr_scalar": lr_scalar_hist,
            "val": loss_on(model, VAL), "groups": list(groups)}


if __name__ == "__main__":
    print(f"device={DEVICE} steps={ARGS.steps} params~"
          f"{sum(p.numel() for p in new_model().parameters())/1e6:.2f}M")
    t0 = time.time()
    lg, ls = ARGS.lr_good, ARGS.lr_good / ARGS.small_factor
    R = {"fixed_good": train("fixed", lg),
         "fixed_small": train("fixed", ls),
         "scalar_hd": train("hd", ls, mu=ARGS.mu),
         "pergroup_snr": train("pergroup", ls, mu=ARGS.mu)}

    import numpy as np
    def sm(a, k=25): return np.convolve(a, np.ones(k)/k, "valid") if len(a) >= k else np.array(a)
    curves = {k: v["loss"] for k, v in R.items()}
    best = min(min(c) for c in curves.values()); thr = best * 1.10
    def s2t(c):
        cs = sm(c)
        for i, v in enumerate(cs):
            if v <= thr: return int(i)
        return None
    steps_to = {k: s2t(c) for k, c in curves.items()}
    val = {k: round(v["val"], 4) for k, v in R.items()}
    pg = R["pergroup_snr"]["lr_grp"]
    grp_final = {g: round(v[-1], 4) for g, v in pg.items()}
    div = round(max(grp_final.values()) / (min(grp_final.values()) + 1e-12), 2)

    res = {"device": DEVICE, "steps": ARGS.steps, "mu": ARGS.mu, "lr_good": lg, "lr_small": ls,
           "threshold": thr, "steps_to_threshold": steps_to, "final_val_loss": val,
           "pergroup_final_lrs": grp_final, "pergroup_divergence_x": div,
           "wall_s": round(time.time() - t0, 1)}
    (OUT / "results.json").write_text(json.dumps(res, indent=2))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
        col = {"fixed_good": "#2ca02c", "fixed_small": "#d62728", "scalar_hd": "#ff7f0e", "pergroup_snr": "#1f77b4"}
        for k, c in curves.items(): a1.plot(sm(c), label=k, color=col[k], lw=1.6)
        a1.axhline(thr, ls="--", c="gray", lw=1)
        a1.set_xlabel("step"); a1.set_ylabel("train CE (smoothed)"); a1.set_title("Loss curves"); a1.legend()
        for g, v in pg.items(): a2.plot(v, lw=1.4, label=g)
        a2.axhline(lg, ls="--", c="#2ca02c", lw=1, label="lr_good")
        a2.set_xlabel("step"); a2.set_ylabel("per-group LR"); a2.set_title("Per-group LR divergence"); a2.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(OUT / "curves.png", dpi=110)
    except Exception as e:
        print("plot skipped:", e)

    print("=== cycle63 per-group+SNR (GPT) ===")
    print("steps to threshold:", steps_to)
    print("final val loss:", val)
    print("per-group final LRs:", grp_final, f"(diverged {div}x)")
    print(f"wall {res['wall_s']}s -> {OUT}")
