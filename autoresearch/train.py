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

Cycle 108 (the "cut" candidates, each tested against what Rion has now):
  --diff-attn    #16 Differential Transformer: (softmax(Q1K1) - lambda softmax(Q2K2)) V, per-head RMSNorm
  --ngpt         #16 nGPT: every vector on the unit sphere, normalized weights, learned step sizes
  --hc N         #17 manifold-constrained hyper-connections (mHC, static): N residual lanes mixed by a
                     doubly-stochastic (Sinkhorn) matrix
  --engram       #7  Engram: hashed 2/3-gram lookup tables added to the residual at layer 2, gated
  --titans       #18 Titans-style neural memory (linear, chunked delta rule with momentum + forgetting)
                     as a parallel branch in the middle layer
  --blt          #18 byte-level model with patches (BLT/MegaByte-style, fixed 4-byte patches): a global
                     model over patches + a small local model over bytes. Scored on the SAME val text,
                     in bits per byte, so it compares with the token models directly.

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
ap.add_argument("--diff-attn", action="store_true")
ap.add_argument("--ngpt", action="store_true")
ap.add_argument("--hc", type=int, default=0, help="mHC residual lanes (0 = off)")
ap.add_argument("--engram", action="store_true")
ap.add_argument("--engram-buckets", type=int, default=65536)
ap.add_argument("--titans", action="store_true")
ap.add_argument("--blt", action="store_true")
ap.add_argument("--blt-patch", type=int, default=4)
ap.add_argument("--device", default="cuda", help="cuda, or cpu for a smoke test")
args = ap.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = torch.device(args.device)
CUDA = dev.type == "cuda"
# bf16 where the GPU has it (Blackwell). Otherwise plain fp32: on the T2000 (TU117, no tensor
# cores) fp16 matmuls measured 0.38 TFLOPS vs 1.77 for fp32 -- fp16 autocast is 4.6x SLOWER there.
amp_dtype = (torch.bfloat16 if CUDA and torch.cuda.is_bf16_supported(including_emulation=False)
             else torch.float32)
EOS = 2
if args.batch == 0:
    args.batch = 4 if (not CUDA or torch.cuda.get_device_properties(0).total_memory < 6e9) else 16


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
if args.ngpt:
    Norm = lambda d: nn.Identity()          # noqa: E731  nGPT has no norm layers: everything is unit-length


def unit(x, dim=-1):
    return F.normalize(x.float(), dim=dim).to(x.dtype)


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


class Scale(nn.Module):
    """nGPT's learned scale vectors (simplified: a plain vector at `init`; the paper's effective-LR
    reparametrisation is left out)."""
    def __init__(self, d, init):
        super().__init__(); self.s = nn.Parameter(torch.full((d,), float(init)))

    def forward(self):
        return self.s


class TitansMemory(nn.Module):
    """Linear neural memory M (dm x dm) per sequence, written chunk by chunk with the delta rule:
    surprise G = (M k - v) k^T, momentum S = eta S - theta G, M = (1 - alpha) M + S. A chunk reads only the
    memory left by earlier chunks, so it stays causal. Output is zero-init into the residual."""
    def __init__(self, d, dm=128, chunk=64):
        super().__init__()
        self.dm, self.chunk = dm, chunk
        self.norm = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * dm, bias=False)
        self.o = nn.Linear(dm, d, bias=False)
        self.eta = nn.Parameter(torch.tensor(2.0))     # sigmoid -> momentum ~0.88
        self.theta = nn.Parameter(torch.tensor(-2.0))  # sigmoid -> step ~0.12
        self.alpha = nn.Parameter(torch.tensor(-4.0))  # sigmoid -> forget ~0.02

    def forward(self, x):  # (B,T,D)
        B, T, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).float().split(self.dm, -1)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        eta, theta, alpha = torch.sigmoid(self.eta), torch.sigmoid(self.theta), torch.sigmoid(self.alpha)
        M = torch.zeros(B, self.dm, self.dm, device=x.device)
        S = torch.zeros_like(M)
        outs = []
        for s in range(0, T, self.chunk):
            qc, kc, vc = q[:, s:s + self.chunk], k[:, s:s + self.chunk], v[:, s:s + self.chunk]
            outs.append(qc @ M.transpose(1, 2))                                      # read the past
            G = (kc @ M.transpose(1, 2) - vc).transpose(1, 2) @ kc / kc.shape[1]     # (B,dm,dm)
            S = eta * S - theta * G
            M = (1 - alpha) * M + S
        return self.o(torch.cat(outs, 1).to(x.dtype))


class Engram(nn.Module):
    """Hashed 2-gram and 3-gram embedding tables (O(1) lookups), gated by agreement with the hidden state."""
    def __init__(self, d, buckets, de=128):
        super().__init__()
        self.buckets = buckets
        self.tables = nn.ModuleList(nn.Embedding(buckets, de) for _ in (2, 3))
        self.k = nn.Linear(2 * de, d, bias=False)
        self.v = nn.Linear(2 * de, d, bias=False)
        self.nx, self.nk = RMSNorm(d), RMSNorm(d)

    def ids(self, idx, n):
        h = idx.clone()
        for j in range(1, n):
            prev = F.pad(idx, (j, 0))[:, :idx.shape[1]]
            h = (h * 1000003) ^ (prev * (7919 + 104729 * j))
        return h.remainder(self.buckets)

    def forward(self, x, idx):
        e = torch.cat([t(self.ids(idx, n)) for t, n in zip(self.tables, (2, 3))], -1).to(x.dtype)
        g = torch.sigmoid((self.nx(x) * self.nk(self.k(e))).sum(-1, keepdim=True) / math.sqrt(x.shape[-1]))
        return g * self.v(e)


class Block(nn.Module):
    def __init__(self, d, h, use_rope, layer=0):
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
        self.diff = args.diff_attn
        if self.diff:
            self.lam0 = 0.8 - 0.6 * math.exp(-0.3 * layer)
            self.lq1, self.lk1, self.lq2, self.lk2 = (nn.Parameter(torch.randn(self.hd // 2) * 0.1)
                                                      for _ in range(4))
            self.hnorm = RMSNorm(self.hd)
            self.register_buffer("fr_half", rope_cache(self.hd // 2, 4096), persistent=False)   # q1/k1 are half-width
        self.ngpt = args.ngpt
        if self.ngpt:
            self.a_attn, self.a_mlp = Scale(d, 0.05), Scale(d, 0.05)
            self.s_qk = Scale(self.hd, 1.0)
            self.s_u, self.s_v = Scale(ff, 1.0), Scale(ff, 1.0)

    def _sdpa(self, q, k, v, mask, scale=None):
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    def attn_delta(self, a, fr, mask):
        B, T, D = a.shape
        if self.c1 is not None:
            a = self.c1(a)
        q, k, v = self.qkv(a).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if self.diff:
            half = self.hd // 2
            q1, q2, k1, k2 = q[..., :half], q[..., half:], k[..., :half], k[..., half:]
            if self.use_rope:
                q1, q2, k1, k2 = (apply_rope(t, self.fr_half) for t in (q1, q2, k1, k2))
            lam = torch.exp((self.lq1 * self.lk1).sum()) - torch.exp((self.lq2 * self.lk2).sum()) + self.lam0
            o = self._sdpa(q1, k1, v, mask) - lam.to(v.dtype) * self._sdpa(q2, k2, v, mask)
            o = self.hnorm(o) * (1 - self.lam0)
        else:
            if self.use_rope:
                q, k = apply_rope(q, fr), apply_rope(k, fr)
            if self.ngpt:
                s = self.s_qk().view(1, 1, 1, -1).to(q.dtype)
                o = self._sdpa(unit(q) * s, unit(k) * s, v, mask, scale=math.sqrt(self.hd))
            else:
                o = self._sdpa(q, k, v, mask)
        if self.gate is not None:
            o = o * torch.sigmoid(self.gate(a)).transpose(1, 2).unsqueeze(-1)
        return self.out(o.transpose(1, 2).reshape(B, T, D))

    def mlp_delta(self, f):
        if self.c2 is not None:
            f = self.c2(f)
        if self.ngpt:
            u = self.w3(f) * self.s_u().to(f.dtype)
            v = self.w1(f) * (self.s_v() * math.sqrt(f.shape[-1])).to(f.dtype)
            return self.w2(F.silu(v) * u)
        return self.w2(F.silu(self.w1(f)) * self.w3(f))

    def forward(self, x, fr, mask):
        if self.ngpt:                       # h <- norm(h + alpha (norm(block(h)) - h))
            x = unit(x + self.a_attn().to(x.dtype) * (unit(self.attn_delta(x, fr, mask)) - x))
            return unit(x + self.a_mlp().to(x.dtype) * (unit(self.mlp_delta(x)) - x))
        x = x + self.attn_delta(self.n1(x), fr, mask)
        return x + self.mlp_delta(self.n2(x))


def sinkhorn(logits, iters=10):
    m = torch.exp(logits.float())
    for _ in range(iters):
        m = m / m.sum(1, keepdim=True)
        m = m / m.sum(0, keepdim=True)
    return m


class HCBlock(nn.Module):
    """mHC around one Block: n lanes; each sublayer reads a softmax mix of the lanes, writes back with
    per-lane weights, and the lanes are remixed by a doubly-stochastic matrix (so the residual's scale
    can't drift). Static weights (the paper also has input-dependent ones). Starts near a plain residual."""
    def __init__(self, block, n):
        super().__init__()
        self.b, self.n = block, n
        self.pre = nn.Parameter(torch.zeros(2, n))                 # softmax -> uniform read
        self.post = nn.Parameter(torch.ones(2, n))                 # write the full update to every lane
        self.res = nn.Parameter(torch.eye(n).repeat(2, 1, 1) * 6)  # sinkhorn(6*I) ~ identity

    def forward(self, xs, fr, mask):  # xs: (B,T,n,D)
        subs = ((self.b.n1, lambda a: self.b.attn_delta(a, fr, mask)), (self.b.n2, self.b.mlp_delta))
        for i, (norm, fn) in enumerate(subs):
            inp = (xs * torch.softmax(self.pre[i], 0).view(1, 1, -1, 1).to(xs.dtype)).sum(2)
            y = fn(norm(inp))
            xs = torch.einsum("ij,btjd->btid", sinkhorn(self.res[i]).to(xs.dtype), xs) \
                + self.post[i].view(1, 1, -1, 1).to(xs.dtype) * y.unsqueeze(2)
        return xs


class LM(nn.Module):
    def __init__(self, V, d, L, h, T):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        ne = args.nope_every
        self.blocks = nn.ModuleList(Block(d, h, use_rope=not (ne and (i + 1) % ne == 0), layer=i)
                                    for i in range(L))
        self.norm = Norm(d)
        self.register_buffer("fr", rope_cache(d // h, T), persistent=False)
        self.engram = Engram(d, args.engram_buckets) if args.engram else None
        self.titans = TitansMemory(d) if args.titans else None
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.out.weight, std=0.02 / math.sqrt(2 * L))
            nn.init.normal_(b.w2.weight, std=0.02 / math.sqrt(2 * L))
            if b.gate is not None:
                nn.init.zeros_(b.gate.weight)   # sigmoid(0)=0.5 everywhere at init
        if self.engram is not None:
            nn.init.zeros_(self.engram.v.weight)    # starts as a no-op
        if self.titans is not None:
            nn.init.zeros_(self.titans.o.weight)
        self.hc = nn.ModuleList(HCBlock(b, args.hc) for b in self.blocks) if args.hc else None
        if args.ngpt:
            self.s_z = Scale(V, 1.0)
            ngpt_normalize(self)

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
        if args.ngpt:
            x = unit(x)
        L = len(self.blocks)
        lo, hi = L // 3, L - L // 3          # middle third, e.g. blocks 2-3 of 6
        order = list(range(lo)) + list(range(lo, hi)) * args.loop_mid + list(range(hi, L))
        if self.hc is not None:
            xs = x.unsqueeze(2).expand(-1, -1, args.hc, -1).contiguous()
            for i in order:
                xs = self.hc[i](xs, self.fr, mask)
            x = xs.mean(2)
        else:
            for i in order:
                if self.engram is not None and i == 1:
                    x = x + self.engram(x, idx)
                if self.titans is not None and i == L // 2:
                    x = x + self.titans(x)
                x = self.blocks[i](x, self.fr, mask)
        if args.ngpt:
            return (unit(x) @ unit(self.emb.weight).t()) * self.s_z().to(x.dtype)
        return self.norm(x) @ self.emb.weight.t()


@torch.no_grad()
def ngpt_normalize(model):
    """nGPT keeps every weight vector on the unit sphere along the model dimension (after each step)."""
    d = args.d_model
    for name, p in model.named_parameters():
        if p.dim() != 2:
            continue
        if p.shape[1] == d and p.shape[0] != d:          # (out, d): emb, qkv, w1, w3, gate
            p.copy_(F.normalize(p.float(), dim=1).to(p.dtype))
        elif p.shape[0] == d:                            # (d, in): out, w2 -> columns live in d-space
            p.copy_(F.normalize(p.float(), dim=0).to(p.dtype))


# ---------------------------------------------------------------- BLT-style byte model
_PIECE_BYTES = None


def piece_bytes():
    """token id -> its UTF-8 bytes, matching harness._token_bytes() byte counts exactly."""
    global _PIECE_BYTES
    if _PIECE_BYTES is None:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(); sp.Load(harness.TOKENIZER)
        out = []
        for i in range(harness.VOCAB):
            if sp.IsControl(i) or sp.IsUnknown(i):
                out.append(b"")
            elif sp.IsByte(i):
                out.append(bytes([int(sp.IdToPiece(i)[3:5], 16)]))
            else:
                out.append(sp.IdToPiece(i).replace("▁", " ").encode("utf-8"))
        _PIECE_BYTES = out
    return _PIECE_BYTES


class ByteLM(nn.Module):
    """MegaByte / BLT-space style: patches of P bytes. A global model (the same Block, L-1 layers) over
    patch embeddings, shifted one patch so patch j only sees earlier patches, then per-byte conditioning
    into a 2-layer local model over the bytes inside each patch. Predicts every byte."""
    def __init__(self, d, L, h, P, n_patches, dl=192):
        super().__init__()
        self.P, self.dl = P, dl
        self.ge = nn.Embedding(257, 64)                        # 256 bytes + pad
        self.patch_in = nn.Linear(P * 64, d, bias=False)
        self.start = nn.Parameter(torch.zeros(d))
        self.glob = nn.ModuleList(Block(d, h, True, layer=i) for i in range(max(1, L - 1)))
        self.gnorm = RMSNorm(d)
        self.to_local = nn.Linear(d, P * dl, bias=False)
        self.le = nn.Embedding(257, dl)
        self.loc = nn.ModuleList(Block(dl, 4, True, layer=i) for i in range(2))
        self.lnorm = RMSNorm(dl)
        self.head = nn.Linear(dl, 256, bias=False)
        self.register_buffer("gfr", rope_cache(d // h, n_patches), persistent=False)
        self.register_buffer("lfr", rope_cache(dl // 4, P), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, xb):  # (B, N) bytes, N % P == 0 -> logits (B, N, 256) predicting xb itself
        B, N = xb.shape
        K, P = N // self.P, self.P
        pe = self.patch_in(self.ge(xb).view(B, K, P * 64))
        g = torch.cat([self.start.view(1, 1, -1).expand(B, 1, -1).to(pe.dtype), pe[:, :-1]], 1)
        for b in self.glob:
            g = b(g, self.gfr, None)
        g = self.to_local(self.gnorm(g)).reshape(B * K, P, self.dl)
        prev = torch.cat([torch.full_like(xb[:, :1], 256), xb[:, :-1]], 1).reshape(B * K, P)
        h = g + self.le(prev)
        for b in self.loc:
            h = b(h, self.lfr, None)
        return self.head(self.lnorm(h)).view(B, N, 256)


def byte_batches(batch, nbytes, seed):
    """Byte windows cut from the same token stream (decoded), so data and mix match the token runs."""
    pb = piece_bytes()
    data = harness._mm("train")
    rng = np.random.default_rng(seed)
    span = nbytes // 2 + 64                                     # tokens are ~4 bytes; plenty
    while True:
        rows = []
        for i in rng.integers(0, len(data) - span - 1, size=batch):
            s = b"".join(pb[t] for t in data[i:i + span])
            while len(s) < nbytes:
                s += s
            rows.append(np.frombuffer(s[:nbytes], dtype=np.uint8))
        yield torch.from_numpy(np.stack(rows).astype(np.int64)).to(dev, non_blocking=True)


def evaluate_bytes(model):
    """Bits per byte on harness.eval_windows(): the bytes of token 0 are context, the bytes of tokens
    1..512 are scored -- the same bytes the token models are scored on (harness n_bytes)."""
    pb = piece_bytes()
    w = harness.eval_windows()
    nll, n_bytes, P = 0.0, 0, args.blt_patch
    model.eval()
    with torch.no_grad():
        for row in w:
            ctx_b = pb[row[0]]
            s = ctx_b + b"".join(pb[t] for t in row[1:])
            n = len(s)
            xb = torch.tensor(list(s) + [0] * ((-n) % P), dtype=torch.long, device=dev)[None]
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                lg = model(xb).float()[0, :n]
            ce = F.cross_entropy(lg, xb[0, :n], reduction="none")
            nll += ce[len(ctx_b):].sum().item()
            n_bytes += n - len(ctx_b)
    return {"val_loss": round(nll / n_bytes, 5), "val_bpb": round(nll / math.log(2) / n_bytes, 5),
            "eval_bytes": n_bytes}


# ---------------------------------------------------------------- build
if args.blt:
    BYTES_PER_SEQ = args.ctx * args.blt_patch                  # 512 patches = 2048 bytes
    model = ByteLM(args.d_model, args.layers, args.heads, args.blt_patch, n_patches=2048).to(dev)
else:
    model = LM(harness.VOCAB, args.d_model, args.layers, args.heads, args.ctx).to(dev)
n_params = sum(p.numel() for p in model.parameters())
fwd = torch.compile(model) if args.compile else model

decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
wd = 0.0 if args.ngpt else 0.1                              # nGPT: the sphere replaces weight decay
opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=CUDA)
scaler = torch.amp.GradScaler(enabled=False)   # bf16/fp32 need no loss scaling


def lr_at(frac, step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))   # time-based cosine


# ---------------------------------------------------------------- train (wall-clock budget)
if args.blt:
    batches = ((t, t) for t in byte_batches(args.batch, BYTES_PER_SEQ, args.seed))   # shift is inside ByteLM
else:
    batches = harness.train_batches(args.batch, args.ctx, seed=args.seed, device=dev)
if CUDA:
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
    if args.ngpt:
        ngpt_normalize(model)
    step += 1; tokens += x.numel()
    loss_ema = loss.item() if loss_ema is None else 0.98 * loss_ema + 0.02 * loss.item()
    if step % 200 == 0:
        print(f"step {step} loss {loss_ema:.4f} {tokens / (time.time() - t0):,.0f} tok/s", flush=True)
train_s = time.time() - t0

# ---------------------------------------------------------------- evaluate (read-only)
def logits_fn(x):
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
        return fwd(x)

ev = evaluate_bytes(model) if args.blt else harness.evaluate(logits_fn, args.ctx, dev)
if args.blt:
    # the counter above counted BYTES (~4.6 per token): report them as such, and tokens/tok_s as
    # token-equivalents so the arm's throughput compares with the token models
    _w = harness.eval_windows()
    _bpt = float(harness._token_bytes()[_w[:, 1:]].sum()) / _w[:, 1:].size
    ev["bytes"] = tokens
    tokens = round(tokens / _bpt)
print("RESULT_JSON:" + json.dumps({
    **ev, "tokens": tokens, "steps": step, "train_s": round(train_s, 1),
    "tok_s": round(tokens / train_s), "params_m": round(n_params / 1e6, 2),
    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if CUDA else 0.0}))
