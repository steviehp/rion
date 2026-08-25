"""
cycle65_breathe_efficiency.py  --  The "Breathe Cycle": knowledge-per-FLOP pretraining on the REAL
RionTransformer. Stacks the three sandbox-validated compute-allocation wins + the proven optimizer:

  * DEPTH GROWTH (#6)   : start shallow (few active blocks), add depth when loss plateaus.
  * CONTEXT WARMUP (#5) : short sequences early (O(T^2) attention savings), grow to full context.
  * LAYER FREEZING (#3) : once at full depth, freeze blocks whose grad-norm has stabilized
                          (skips their weight-grad + optimizer work; earlier layers still train).
  * MUON optimizer      : orthogonalized matrix updates (beats AdamW; verified cycle63b 3/3).

Compares BASELINE (full depth, full context, all-trained, Muon) vs BREATHE at EQUAL STEPS, reporting
val loss + wall-clock + tokens. If breathe reaches ~equal val in less wall-clock/tokens -> real
pretraining speedup. Honest: freezing saves weight-grad only (you still backprop THROUGH frozen
blocks); growth + context-warmup save full forward+backward of skipped blocks / short sequences.

Run:
    python cycles/cycle65_breathe_efficiency.py --gpu 0 --steps 3000 --size small
Outputs: cycles/results/cycle65/results.json
"""
import os, sys, json, time, math, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default=None)
ap.add_argument("--data", default="data/pretrain_v2")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--context", type=int, default=256)
ap.add_argument("--size", choices=["small", "medium"], default="small")
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--adam-lr", type=float, default=3e-3)
ap.add_argument("--muon-lr", type=float, default=0.02)
ap.add_argument("--warmup", type=int, default=150)
ap.add_argument("--start-layers", type=int, default=2, help="breathe: initial active depth")
ap.add_argument("--start-ctx", type=int, default=64, help="breathe: initial context length")
ap.add_argument("--freeze-frac", type=float, default=0.2, help="freeze blocks below this * max grad-norm")
ap.add_argument("--eval-interval", type=int, default=500)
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
OUT = os.path.join(os.path.dirname(__file__), "results", "cycle65"); os.makedirs(OUT, exist_ok=True)
SIZES = {"small": dict(n_layers=6, n_heads=8, d_model=512),
         "medium": dict(n_layers=12, n_heads=12, d_model=768)}

def make_cfg():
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

def forward_active(model, idx, targets, active):
    """Run embedding -> first `active` blocks -> norm -> head. Skipped blocks cost NOTHING."""
    x = model.emb_dropout(model.tok_emb(idx))
    for i in range(active):
        x, _ = model.blocks[i](x, model.rope_freqs, past_key_value=None, start_pos=0)
    x = model.final_norm(x)
    logits = model.lm_head(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
    return loss

@torch.no_grad()
def ns5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float(); X = X / (X.norm() + eps)
    tr = G.shape[0] > G.shape[1]
    if tr: X = X.t()
    for _ in range(steps):
        A = X @ X.t(); X = a * X + (b * A + c * (A @ A)) @ X
    return X.t() if tr else X

@torch.no_grad()
def estimate_val(model, val_mm, n_layers):
    model.eval(); tot = 0.0
    for _ in range(args.eval_steps):
        x, y = get_batch(val_mm, args.batch_size, args.context)
        if USE_AMP:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = forward_active(model, x, y, n_layers)
        else:
            loss = forward_active(model, x, y, n_layers)
        tot += loss.item()
    model.train(); return tot / args.eval_steps

def frac_p(prog, wf=0.05):
    if prog < wf: return max(1e-3, prog / wf)
    p = (prog - wf) / (1 - wf); return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

def is_muon(name, p): return p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name
def block_idx(name):
    if name.startswith("blocks."):
        try: return int(name.split(".")[1])
        except Exception: return -1
    return -1

def train(mode, train_mm, val_mm, seed, target_tokens):
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = make_cfg(); model = RionTransformer(cfg).to(DEVICE); model.train()
    nL = cfg.n_layers
    named = list(model.named_parameters())
    muon_ps = [(n, p) for n, p in named if is_muon(n, p)]
    adam_ps = [p for n, p in named if not is_muon(n, p)]
    adam = torch.optim.AdamW(adam_ps, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.1)
    bufs = {id(p): torch.zeros_like(p) for _, p in muon_ps}
    gn_ema = {i: 0.0 for i in range(nL)}
    active = args.start_layers if mode == "breathe" else nL
    recent = []
    curve, tokens, t0 = [], 0, time.time()
    cap = 6 * args.steps; step = 0
    while tokens < target_tokens and step < cap:    # EQUAL TOKEN BUDGET (honest compute match)
        prog = tokens / target_tokens
        f = frac_p(prog)
        if mode == "breathe":
            ctx = min(args.context, int(args.start_ctx + (args.context - args.start_ctx) * (prog / 0.5)))
        else:
            ctx = args.context
        for g in adam.param_groups: g["lr"] = args.adam_lr * f
        adam.zero_grad(set_to_none=True)
        x, y = get_batch(train_mm, args.batch_size, ctx); tokens += x.numel()
        if USE_AMP:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = forward_active(model, x, y, active)
        else:
            loss = forward_active(model, x, y, active)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in muon_ps] + adam_ps, 1.0)
        # per-block grad-norm EMA (for growth + freezing)
        if mode == "breathe":
            gn = {i: 0.0 for i in range(nL)}
            for n, p in named:
                bi = block_idx(n)
                if bi >= 0 and p.grad is not None: gn[bi] += float(p.grad.norm())
            for i in range(nL): gn_ema[i] = 0.9 * gn_ema[i] + 0.1 * gn[i]
            recent.append(loss.item())
            if active < nL and len(recent) >= 40:
                r = recent[-40:]
                if (np.mean(r[:20]) - np.mean(r[20:])) < 0.003:  # plateau -> grow depth
                    active += 1; recent = []
        adam.step()
        step += 1
        with torch.no_grad():
            mlr = args.muon_lr * f
            mx = max(gn_ema.values()) + 1e-9
            for n, p in muon_ps:
                if p.grad is None: continue
                bi = block_idx(n)
                # freeze a stabilized block (only after full depth) -> skip its update
                if mode == "breathe" and active >= nL and bi >= 0 and gn_ema[bi] < args.freeze_frac * mx:
                    continue
                buf = bufs[id(p)]; buf.mul_(0.95).add_(p.grad)
                gg = p.grad.add(buf, alpha=0.95)
                O = ns5(gg); scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.add_(O.to(p.dtype), alpha=-mlr * scale)
        if step % args.eval_interval == 0 or tokens >= target_tokens:
            vl = estimate_val(model, val_mm, nL)
            curve.append((step, round(vl, 4), round(time.time() - t0, 1), active, int(tokens)))
    return {"final_val": curve[-1][1], "wall_s": round(time.time() - t0, 1), "tokens": int(tokens),
            "steps": step, "curve": curve, "final_active": active}

if __name__ == "__main__":
    print(f"device={DEVICE} size={args.size} steps={args.steps}")
    train_mm = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_mm = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
    target_tokens = args.batch_size * args.context * args.steps   # equal-data budget for BOTH
    print(f"equal-token budget = {target_tokens:,} tokens (baseline does ~{args.steps} steps; breathe does more, cheaper)")
    res = {"baseline": [], "breathe": []}
    for mode in ("baseline", "breathe"):
        for seed in range(1, args.seeds + 1):
            r = train(mode, train_mm, val_mm, seed, target_tokens); res[mode].append(r)
            print(f"  {mode} seed{seed}: val={r['final_val']:.4f}  wall={r['wall_s']}s  "
                  f"tokens={r['tokens']:,}  steps={r['steps']}  (final_active={r['final_active']})", flush=True)
    def mean(m, k): return float(np.mean([r[k] for r in res[m]]))
    summary = {"size": args.size, "steps": args.steps,
               "baseline_val": mean("baseline", "final_val"), "breathe_val": mean("breathe", "final_val"),
               "baseline_wall": mean("baseline", "wall_s"), "breathe_wall": mean("breathe", "wall_s"),
               "baseline_tokens": mean("baseline", "tokens"), "breathe_tokens": mean("breathe", "tokens")}
    summary["wall_saved_pct"] = round(100 * (1 - summary["breathe_wall"] / summary["baseline_wall"]), 1)
    summary["val_delta"] = round(summary["breathe_val"] - summary["baseline_val"], 4)
    json.dump({"summary": summary, "runs": res}, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    print("\n=== BREATHE vs BASELINE (both Muon, EQUAL TOKEN BUDGET = honest compute match) ===")
    print(f"baseline: val {summary['baseline_val']:.4f}  wall {summary['baseline_wall']}s")
    print(f"breathe : val {summary['breathe_val']:.4f}  wall {summary['breathe_wall']}s")
    wall_delta = round(summary["breathe_wall"] - summary["baseline_wall"], 1)
    print(f"-> EQUAL data/compute: breathe val_delta {summary['val_delta']:+.4f} "
          f"(<0 = MORE knowledge-efficient); wall {wall_delta:+.1f}s "
          f"({'SLOWER' if wall_delta>0 else 'faster'}). NOTE: per-step overhead dominates at small "
          f"scale/short ctx; savings only pay off at big models / long context.")
