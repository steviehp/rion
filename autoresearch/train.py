"""autoresearch/train.py — the MUTABLE file (Gem #13, karpathy/autoresearch style).

A small, self-contained Rion-shaped LM (RMSNorm + RoPE + SwiGLU + tied embeddings) trained
for a fixed WALL-CLOCK budget, then scored by the read-only evaluator in harness.py.
An agent (or a person) may change anything in this file: architecture, optimizer, schedule,
batch size. It may NOT change harness.py, the data, or the budget. Speed-ups count, because
the budget is time, not steps.

The architecture gems are built in as flags (all off = baseline):
  --canon        #8  PhysicsLM4 "Canon layers": depthwise causal conv1d (k=4) on the residual
                     input of attention and FFN, residual-added (<0.1% params)
  --gated-attn   #15 Qwen gated attention: out = SDPA(...) * sigmoid(W_g x), per head, before out_proj
  --dyt          #17 DyT: replace RMSNorm with  w * tanh(alpha * x)  (alpha learned, init 0.5)
  --doc-mask     #5  intra-document masking: no attention across EOS (id 2) boundaries
  --nope-every N #5  SmolLM3 NoPE: skip RoPE on every N-th layer (layers N-1, 2N-1, ...)

Prints exactly one line starting with RESULT_JSON: at the end (harness.py parses it).
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # read-only evaluator + data access

ap = argparse.ArgumentParser()
ap.add_argument("--budget-s", type=float, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--d-model", type=int, default=384)
ap.add_argument("--heads", type=int, default=6)
ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--batch", type=int, default=0, help="0 = auto: 4 on a <6 GB card (T2000), else 16")
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--canon", action="store_true")
ap.add_argument("--gated-attn", action="store_true")
ap.add_argument("--dyt", action="store_true")
ap.add_argument("--doc-mask", action="store_true")
ap.add_argument("--nope-every", type=int, default=0)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--loop-mid", type=int, default=1,
                help="run the middle third of the blocks this many times (weight-shared looping)")
args = ap.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = torch.device("cuda")
# bf16 where the GPU has it (Blackwell). Otherwise plain fp32: on the T2000 (TU117, no tensor
# cores) fp16 matmuls measured 0.38 TFLOPS vs 1.77 for fp32 -- fp16 autocast is 4.6x SLOWER there.
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
EOS = 2
if args.batch == 0:
    args.batch = 4 if torch.cuda.get_device_properties(0).total_memory < 6e9 else 16


# ---------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__(); self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.w


class DyT(nn.Module):
    def __init__(self, d, alpha0=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha0)); self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.w


Norm = DyT if args.dyt else RMSNorm


class Canon(nn.Module):
    """Depthwise causal conv over time, k=4, residual. Zero-init so it starts as identity."""
    def __init__(self, d, k=4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, groups=d, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):  # (B,T,D)
        h = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return x + self.conv(h).transpose(1, 2)


def rope_cache(hd, T):
    f = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    a = torch.outer(torch.arange(T).float(), f)
    return torch.polar(torch.ones_like(a), a)


def apply_rope(x, fr):  # adjacent pairs, same as Rion
    B, H, T, D = x.shape
    xc = torch.view_as_complex(x.float().reshape(B, H, T, D // 2, 2))
    return torch.view_as_real(xc * fr[:T]).reshape(B, H, T, D).type_as(x)


class Block(nn.Module):
    def __init__(self, d, h, use_rope):
        super().__init__()
        self.h, self.hd, self.use_rope = h, d // h, use_rope
        self.n1, self.n2 = Norm(d), Norm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, h, bias=False) if args.gated_attn else None
        ff = int(8 * d / 3 / 64 + 0.999) * 64
        self.w1, self.w3 = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.c1 = Canon(d) if args.canon else None
        self.c2 = Canon(d) if args.canon else None

    def forward(self, x, fr, mask):
        B, T, D = x.shape
        a = self.n1(x)
        if self.c1 is not None:
            a = self.c1(a)
        q, k, v = self.qkv(a).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if self.use_rope:
            q, k = apply_rope(q, fr), apply_rope(k, fr)
        if mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        if self.gate is not None:
            o = o * torch.sigmoid(self.gate(a)).transpose(1, 2).unsqueeze(-1)
        x = x + self.out(o.transpose(1, 2).reshape(B, T, D))
        f = self.n2(x)
        if self.c2 is not None:
            f = self.c2(f)
        return x + self.w2(F.silu(self.w1(f)) * self.w3(f))


class LM(nn.Module):
    def __init__(self, V, d, L, h, T):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        ne = args.nope_every
        self.blocks = nn.ModuleList(Block(d, h, use_rope=not (ne and (i + 1) % ne == 0)) for i in range(L))
        self.norm = Norm(d)
        self.register_buffer("fr", rope_cache(d // h, T), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.out.weight, std=0.02 / math.sqrt(2 * L))
            nn.init.normal_(b.w2.weight, std=0.02 / math.sqrt(2 * L))
            if b.gate is not None:
                nn.init.zeros_(b.gate.weight)   # sigmoid(0)=0.5 everywhere at init

    def forward(self, idx):
        mask = None
        if args.doc_mask:
            # doc id increments AFTER each EOS; attend only within the same doc, causally
            doc = torch.cumsum((idx == EOS).int(), 1) - (idx == EOS).int()
            T = idx.shape[1]
            causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
            mask = (doc[:, :, None] == doc[:, None, :]) & causal
            mask = mask[:, None]
        x = self.emb(idx)
        L = len(self.blocks)
        lo, hi = L // 3, L - L // 3          # middle third, e.g. blocks 2-3 of 6
        for b in self.blocks[:lo]:
            x = b(x, self.fr, mask)
        for _ in range(args.loop_mid):
            for b in self.blocks[lo:hi]:
                x = b(x, self.fr, mask)
        for b in self.blocks[hi:]:
            x = b(x, self.fr, mask)
        return self.norm(x) @ self.emb.weight.t()


model = LM(harness.VOCAB, args.d_model, args.layers, args.heads, args.ctx).to(dev)
n_params = sum(p.numel() for p in model.parameters())
fwd = torch.compile(model) if args.compile else model

decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=True)
scaler = torch.amp.GradScaler(enabled=False)   # bf16/fp32 need no loss scaling


def lr_at(frac, step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))   # time-based cosine


# ---------------------------------------------------------------- train (wall-clock budget)
batches = harness.train_batches(args.batch, args.ctx, seed=args.seed, device=dev)
torch.cuda.reset_peak_memory_stats()
t0 = time.time(); step = 0; tokens = 0; loss_ema = None
while True:
    el = time.time() - t0
    if el >= args.budget_s:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(el / args.budget_s, step)
    x, y = next(batches)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
        logits = fwd(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))   # fp32 accumulation inside
    if not torch.isfinite(loss):
        print("RESULT_JSON:" + json.dumps({"error": "nan", "step": step})); sys.exit(1)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    step += 1; tokens += x.numel()
    loss_ema = loss.item() if loss_ema is None else 0.98 * loss_ema + 0.02 * loss.item()
    if step % 200 == 0:
        print(f"step {step} loss {loss_ema:.4f} {tokens / (time.time() - t0):,.0f} tok/s", flush=True)
train_s = time.time() - t0

# ---------------------------------------------------------------- evaluate (read-only)
def logits_fn(x):
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
        return fwd(x)

ev = harness.evaluate(logits_fn, args.ctx, dev)
print("RESULT_JSON:" + json.dumps({
    **ev, "tokens": tokens, "steps": step, "train_s": round(train_s, 1),
    "tok_s": round(tokens / train_s), "params_m": round(n_params / 1e6, 2),
    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
