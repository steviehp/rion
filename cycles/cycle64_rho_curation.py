"""
cycle64_rho_curation.py  --  RHO-loss data curation on the REAL RionTransformer (idea #1/#11).

Tests Steve's "learn which data is worth training on" at real scale, done RIGHT: select sequences
by REDUCIBLE loss = (current model loss) - (reference model loss). Noise has high loss for BOTH ->
low reducible -> skipped; genuinely-learnable data has high reducible -> trained on. (Raw "highest
loss" picks noise; that failed in the sandbox. See docs/logs/META_LR_RESEARCH_LOG.md.)

Honest metric: val loss at EQUAL trained tokens (same steps, same k seqs/step). RHO pays an extra
scoring-forward overhead (pool + reference) -> report it; the per-token win must exceed it to be a
per-FLOP win. Needs real-data redundancy (this corpus has it) + enough scale to clear the noise floor.

Run:
    python cycles/cycle64_rho_curation.py --gpu 0 --steps 3000 --ref-steps 800
Outputs: cycles/results/cycle64/results.json
"""
import os, sys, json, time, math, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default=None)
ap.add_argument("--data", default="data/pretrain_v2")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--ref-steps", type=int, default=800)
ap.add_argument("--batch-size", type=int, default=16, help="k: sequences TRAINED per step")
ap.add_argument("--pool-mult", type=int, default=2, help="pool = pool_mult * k scored per step")
ap.add_argument("--context", type=int, default=256)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--warmup", type=int, default=150)
ap.add_argument("--eval-steps", type=int, default=40)
args = ap.parse_args()
if args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import numpy as np
import torch
import torch.nn.functional as F
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
OUT = os.path.join(os.path.dirname(__file__), "results", "cycle64"); os.makedirs(OUT, exist_ok=True)

def cfg(): return RionConfig(n_layers=6, n_heads=8, d_model=512, d_ff=None,
                             context_length=args.context, vocab_size=32000)

def get_batch(mm, bs, ctx):
    ix = np.random.randint(0, len(mm) - ctx - 1, size=bs, dtype=np.int64)
    x = np.stack([np.asarray(mm[i:i+ctx], dtype=np.int64) for i in ix])
    y = np.stack([np.asarray(mm[i+1:i+ctx+1], dtype=np.int64) for i in ix])
    x = torch.from_numpy(x); y = torch.from_numpy(y)
    if DEVICE.type == "cuda":
        x = x.pin_memory().to(DEVICE, non_blocking=True); y = y.pin_memory().to(DEVICE, non_blocking=True)
    return x, y

@torch.no_grad()
def per_seq_loss(model, x, y):
    if USE_AMP:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
    else:
        logits, _ = model(x)
    B, T = y.shape
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1),
                         ignore_index=-1, reduction="none").reshape(B, T).mean(1)
    return ce

@torch.no_grad()
def estimate_val(model, val_mm):
    model.eval(); tot = 0.0
    for _ in range(args.eval_steps):
        x, y = get_batch(val_mm, args.batch_size, args.context)
        if USE_AMP:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        tot += loss.item()
    model.train(); return tot / args.eval_steps

def frac(step):
    if step < args.warmup: return (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

def build_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

def step_update(model, opt, x, y, f):
    for g in opt.param_groups: g["lr"] = args.lr * f
    opt.zero_grad(set_to_none=True)
    if USE_AMP:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
    else:
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

def train_reference(train_mm, seed):
    torch.manual_seed(seed + 777); np.random.seed(seed + 777)
    m = RionTransformer(cfg()).to(DEVICE); m.train(); opt = build_optimizer(m)
    for step in range(args.ref_steps):
        x, y = get_batch(train_mm, args.batch_size, args.context)
        step_update(m, opt, x, y, frac(step) if step < args.ref_steps else 0.1)
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m

def train(mode, train_mm, val_mm, seed, ref=None):
    torch.manual_seed(seed); np.random.seed(seed)
    model = RionTransformer(cfg()).to(DEVICE); model.train(); opt = build_optimizer(model)
    k = args.batch_size
    for step in range(args.steps):
        if mode == "uniform":
            x, y = get_batch(train_mm, k, args.context)
        else:  # rho: reducible-loss selection from a pool
            px, py = get_batch(train_mm, k * args.pool_mult, args.context)
            cur = per_seq_loss(model, px, py)
            score = cur - per_seq_loss(ref, px, py)
            sel = torch.topk(score, k).indices
            x, y = px[sel], py[sel]
        step_update(model, opt, x, y, frac(step))
    return estimate_val(model, val_mm)

if __name__ == "__main__":
    print(f"device={DEVICE} steps={args.steps} ref_steps={args.ref_steps}")
    train_mm = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_mm = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
    U, R = [], []
    for seed in range(1, args.seeds + 1):
        t0 = time.time(); ref = train_reference(train_mm, seed)
        u = train("uniform", train_mm, val_mm, seed)
        r = train("rho", train_mm, val_mm, seed, ref=ref)
        U.append(u); R.append(r)
        print(f"  seed{seed}: uniform={u:.4f}  RHO={r:.4f}  RHO<uniform={r<u}  ({time.time()-t0:.0f}s)", flush=True)
    U, R = np.array(U), np.array(R)
    summary = {"uniform_val": float(U.mean()), "uniform_std": float(U.std()),
               "rho_val": float(R.mean()), "rho_std": float(R.std()),
               "rho_wins": int((R < U).sum()), "seeds": args.seeds,
               "gap_pct": float(100 * (U.mean() - R.mean()) / U.mean()),
               "note": "RHO does extra scoring forwards (pool + reference); per-FLOP win must clear that."}
    json.dump(summary, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    print(f"\n=== RHO data curation ===")
    print(f"uniform val {U.mean():.4f} +/- {U.std():.4f}")
    print(f"RHO     val {R.mean():.4f} +/- {R.std():.4f}")
    print(f"RHO beats uniform {summary['rho_wins']}/{args.seeds} ; gap {summary['gap_pct']:+.2f}% (per trained-token; note scoring overhead)")
