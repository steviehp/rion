"""
cycle63b_muon_bakeoff.py  --  Muon vs AdamW on the REAL RionTransformer (the proven win).

Cashes in the sandbox finding (mini-RION: Muon beats AdamW+cosine 5/5 seeds, edge grows with width)
on the actual src/rion_transformer.py at real scale on the 5070 Ti. Same data, same schedule, same
budget -> whichever reaches lower val loss is more knowledge-efficient per FLOP.

Muon (Keller Jordan 2024): orthogonalize the Nesterov momentum of 2D weight MATRICES via
Newton-Schulz; AdamW for embeddings (tied head) and RMSNorm. See docs/logs/META_LR_RESEARCH_LOG.md.

Run:
    python cycles/cycle63b_muon_bakeoff.py --gpu 0 --steps 3000 --size small
    python cycles/cycle63b_muon_bakeoff.py --gpu 0 --steps 3000 --size medium   # test the scaling claim
Outputs: cycles/results/cycle63b/{results.json, curves.png}
"""
import os, sys, json, time, math, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default=None)
ap.add_argument("--data", default="data/pretrain_v2")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--context", type=int, default=256)
ap.add_argument("--size", choices=["small", "medium", "large"], default="small")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--adam-lr", type=float, default=3e-3)
ap.add_argument("--muon-lr", type=float, default=0.02)
ap.add_argument("--warmup", type=int, default=150)
ap.add_argument("--eval-interval", type=int, default=300)
ap.add_argument("--eval-steps", type=int, default=40)
args = ap.parse_args()
if args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)   # must precede `import torch`

import numpy as np
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
OUT = os.path.join(os.path.dirname(__file__), "results", "cycle63b")
os.makedirs(OUT, exist_ok=True)

SIZES = {
    "small":  dict(n_layers=6,  n_heads=8,  d_model=512),
    "medium": dict(n_layers=12, n_heads=12, d_model=768),
    "large":  dict(n_layers=12, n_heads=16, d_model=1024),
}

def make_config():
    s = SIZES[args.size]
    return RionConfig(n_layers=s["n_layers"], n_heads=s["n_heads"], d_model=s["d_model"],
                      d_ff=None, context_length=args.context, vocab_size=32000)

def get_batch(mm, bs, ctx):
    ix = np.random.randint(0, len(mm) - ctx - 1, size=bs, dtype=np.int64)
    x = np.stack([np.asarray(mm[i:i+ctx], dtype=np.int64) for i in ix])
    y = np.stack([np.asarray(mm[i+1:i+ctx+1], dtype=np.int64) for i in ix])
    x = torch.from_numpy(x); y = torch.from_numpy(y)
    if DEVICE.type == "cuda":
        x = x.pin_memory().to(DEVICE, non_blocking=True); y = y.pin_memory().to(DEVICE, non_blocking=True)
    return x, y

@torch.no_grad()
def ns5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float(); X = X / (X.norm() + eps)
    tr = G.shape[0] > G.shape[1]
    if tr: X = X.t()
    for _ in range(steps):
        A = X @ X.t(); X = a * X + (b * A + c * (A @ A)) @ X
    if tr: X = X.t()
    return X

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

def is_muon(name, p):
    return p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name

def train(mode, train_mm, val_mm, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = make_config(); model = RionTransformer(cfg).to(DEVICE); model.train()
    named = list(model.named_parameters())
    muon_ps = [p for n, p in named if is_muon(n, p)] if mode == "muon" else []
    adam_ps = [p for n, p in named if not (mode == "muon" and is_muon(n, p))]
    adam = torch.optim.AdamW(adam_ps, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.1)
    bufs = {id(p): torch.zeros_like(p) for p in muon_ps}
    curve = []
    for step in range(args.steps):
        f = frac(step)
        for g in adam.param_groups: g["lr"] = args.adam_lr * f
        adam.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            x, y = get_batch(train_mm, args.batch_size, args.context)
            if USE_AMP:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()
        if mode == "muon":
            with torch.no_grad():
                mlr = args.muon_lr * f
                for p in muon_ps:
                    if p.grad is None: continue
                    buf = bufs[id(p)]; buf.mul_(0.95).add_(p.grad)
                    gg = p.grad.add(buf, alpha=0.95)
                    O = ns5(gg)
                    scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                    p.add_(O.to(p.dtype), alpha=-mlr * scale)
        if (step + 1) % args.eval_interval == 0 or step == args.steps - 1:
            curve.append((step + 1, estimate_val(model, val_mm)))
    return curve

if __name__ == "__main__":
    print(f"device={DEVICE} size={args.size} steps={args.steps} ctx={args.context}")
    train_mm = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_mm = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
    res = {"adamw": [], "muon": []}; curves = {}
    for mode in ("adamw", "muon"):
        for seed in range(1, args.seeds + 1):
            t0 = time.time(); c = train(mode, train_mm, val_mm, seed)
            res[mode].append(c[-1][1]); curves[f"{mode}_s{seed}"] = c
            print(f"  {mode} seed{seed}: final val={c[-1][1]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    a = np.array(res["adamw"]); m = np.array(res["muon"])
    summary = {"size": args.size, "steps": args.steps,
               "adamw_val": float(a.mean()), "adamw_std": float(a.std()),
               "muon_val": float(m.mean()), "muon_std": float(m.std()),
               "muon_wins": int((m < a).sum()), "seeds": args.seeds,
               "gap_pct": float(100 * (a.mean() - m.mean()) / a.mean())}
    json.dump({"summary": summary, "curves": curves}, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        for k, c in curves.items():
            xs = [p[0] for p in c]; ys = [p[1] for p in c]
            plt.plot(xs, ys, label=k, lw=1.4, color="#1f77b4" if "muon" in k else "#d62728", alpha=0.7)
        plt.xlabel("step"); plt.ylabel("val loss"); plt.legend(fontsize=7); plt.title(f"Muon vs AdamW ({args.size})")
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "curves.png"), dpi=110)
    except Exception as e:
        print("plot skipped:", e)
    print(f"\n=== RESULT ({args.size}) ===")
    print(f"AdamW val {a.mean():.4f} +/- {a.std():.4f}")
    print(f"Muon  val {m.mean():.4f} +/- {m.std():.4f}")
    print(f"Muon beats AdamW {summary['muon_wins']}/{args.seeds} ; gap {summary['gap_pct']:+.2f}%")
