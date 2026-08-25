# Rion-4B Growth + SOAP-in-BAdam Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Retargeted 2026-08-25:** original target was 2B (66L×1536); user bumped to 4B
> (66L×2048, 32 heads). File name kept for continuity; all content below is 4B.

**Goal:** Grow rion-500m (24L×1280) into rion-4b (66L×2048, 32 heads, 3.457B params) with function-preserving expansion, fine-tune it on 16 GB via SOAP wrapped in BAdam's BlockOptimizer, and measure responses with the cycle79 harness.

**Architecture:** Widen by small-noise padding (+RMSNorm rescale ×√(1280/2048)≈0.7906, +head-aware qkv expansion), deepen by interleaving 42 zero-`out_proj` identity blocks (LLaMA-Pro style). Optimizer = `BlockOptimizer(base_optimizer=SOAP(...))` with an explicit per-block prefix list (`blocks.{i}.`), model in bf16.

**Tech Stack:** PyTorch 2.12.1+cu130 (already installed), sentencepiece, vendored `soap.py` (nikhilvyas/SOAP, MIT) and `block_optim.py` (Ledzy/BAdam, Apache-2.0). No HF/transformers dependency in rion code paths.

**Spec:** `docs/superpowers/specs/2026-08-20-rion-2b-growth-design.md` (retitled Rion-4B inside)

**Conventions:** This repo has no pytest; tests are `--selftest` modes inside tools (see `cycles/cycle79_error_taxonomy.py`). Follow that idiom. All commands run from `C:\Programs\rion` with `.venv\Scripts\python.exe`.

> **EXECUTION STATUS (2026-08-25):** The session's shell was blocked by a broken
> auto-mode safety classifier, so all FILE changes were applied via the editor
> tools (Tasks 1, 2, 3, 5.1–5.5, 6.1–6.2 done — including the vendored
> `src/optim/soap.py` and `src/optim/block_optim.py`, transcribed from the
> scratchpad clones; `BlockOptimizerRatio` (upstream lines 545–842, unused) was
> intentionally not vendored). A `rion_8b` preset appeared in
> `src/rion_transformer.py` mid-session from another tool — left untouched;
> `rion_4b` inserted before it. **ALL run/verify steps are still pending**:
> Task 0, 1.1/1.3, 2.3, 3.2, 4, 5.6–5.7, 6.3, 7, 8, and all commits. Run them
> in plan order as soon as the shell works.

**Critical environment facts (verified 2026-08-20):**
- GPU 0 = RTX 5070 Ti (~14 GB free) — the training card. GPU 1 = "RTX PRO 2000 Blackwell" (~1 GB free). `--gpu blackwell` matches the PRO 2000 because only ITS name contains "Blackwell" — **always pass `--gpu 5070`**.
- BAdam's `infer_param_groups` regex matches `layers.N.` only; rion params are `blocks.N.…` → **must pass explicit `block_prefix_list`**.
- BAdam clears base-optimizer state at every block switch; SOAP burns its first step per visit re-initializing the preconditioner → keep `switch_block_every ≥ 50`.
- **head_dim must stay 64**: rion_4b is 2048/32 heads, NOT the rion_1b preset's 2048/16 (head_dim 128 would break RoPE carry-over).
- `git status` failed earlier in this environment ("not a git repository" despite `.git/` existing). Task 0 re-checks; if still broken, **skip every commit step** and say so in the final report.

---

### Task 0: Environment verification

**Files:** none (checks only)

- [ ] **Step 0.1: Verify CUDA torch**

Run:
```bash
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```
Expected: `2.12.1+cu130 True 2`. If `False`, stop and report — nothing downstream works.

- [ ] **Step 0.2: Verify git**

Run: `git status`
Expected: branch + clean/dirty listing. If it errors with "not a git repository", run `git rev-parse --git-dir` for diagnosis, report the output, and **skip all commit steps in later tasks** (do not `git init` without asking the user).

- [ ] **Step 0.3: Verify source checkpoints, data, and free RAM**

Run:
```bash
ls checkpoints/rion-500m-rag-mt2/best.pt data/rag_sft_v2_mt16_think3/train.pt data/tokenizer_v2/tokenizer.model
```
Expected: all three listed. Also check free system RAM (growth verification holds two fp32 models ≈ 18 GB):
```bash
powershell -Command "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory"
```
Expected: ≥ 20,000,000 (KB). If lower, report before Task 4.

---

### Task 1: `rion_4b` preset

**Files:**
- Modify: `src/rion_transformer.py` (insert after the `rion_1b` staticmethod, which ends at line 96)

- [ ] **Step 1.1: Write the failing check**

Run:
```bash
.venv/Scripts/python.exe -c "from src.rion_transformer import RionConfig; c = RionConfig.rion_4b(); print(c.n_layers, c.d_model, c.n_heads, c.d_ff)"
```
Expected: FAIL with `AttributeError: ... has no attribute 'rion_4b'`.

- [ ] **Step 1.2: Add the preset**

In `src/rion_transformer.py`, directly after the `rion_1b` method body (after its `return cfg`, before the blank lines at 97–98), insert:

```python
    @staticmethod
    def rion_4b(**overrides):
        """~3.4B params: rion-500m depth+width grown (66L x 2048, 32 heads).

        NOTE: 32 heads (head_dim 64), unlike rion_1b's 16 heads at the same
        width -- head_dim must match the 500m for RoPE carry-over in growth.
        """
        cfg = RionConfig(
            n_layers=66, n_heads=32, d_model=2048, d_ff=5632,
            context_length=1024, vocab_size=32000,
            use_gradient_checkpointing=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg
```

- [ ] **Step 1.3: Verify the check passes and param count is right**

Run:
```bash
.venv/Scripts/python.exe -c "
import torch
from src.rion_transformer import RionTransformer, RionConfig
c = RionConfig.rion_4b()
print(c.n_layers, c.d_model, c.n_heads, c.d_ff)
with torch.device('meta'):
    m = RionTransformer(c)
"
```
Expected: `66 2048 32 5632` and the constructor prints `RionTransformer: 3391.4M parameters (66L, 2048D, 32H, 5632FFN)`.

- [ ] **Step 1.4: Commit**

```bash
git add src/rion_transformer.py
git commit -m "feat: add rion_4b preset (66L x 2048 x 32H, 3.4B params)"
```

---

### Task 2: Vendor SOAP and BAdam into `src/optim/`

**Files:**
- Create: `src/optim/__init__.py`
- Create: `src/optim/soap.py` (verbatim copy from nikhilvyas/SOAP)
- Create: `src/optim/block_optim.py` (Ledzy/BAdam `block_optim.py` with a 2-line import patch)

Both repos are already cloned at
`C:\Users\YEEZYS~1\AppData\Local\Temp\claude\C--Programs-rion\d5d0faaf-aa4c-4820-b6fa-90e84be3494c\scratchpad\` (`SOAP\soap.py`, `BAdam\src\badam\block_optim.py`). If that scratchpad is gone, re-clone: `git clone --depth 1 https://github.com/nikhilvyas/SOAP.git` and `git clone --depth 1 https://github.com/Ledzy/BAdam.git`.

- [ ] **Step 2.1: Create the package and copy the files**

```bash
mkdir -p src/optim
cp "C:/Users/YEEZYS~1/AppData/Local/Temp/claude/C--Programs-rion/d5d0faaf-aa4c-4820-b6fa-90e84be3494c/scratchpad/SOAP/soap.py" src/optim/soap.py
cp "C:/Users/YEEZYS~1/AppData/Local/Temp/claude/C--Programs-rion/d5d0faaf-aa4c-4820-b6fa-90e84be3494c/scratchpad/BAdam/src/badam/block_optim.py" src/optim/block_optim.py
```

Create `src/optim/__init__.py` with exactly:

```python
"""Vendored optimizers.

soap.py        -- SOAP (https://github.com/nikhilvyas/SOAP, MIT license, arXiv:2409.11321)
block_optim.py -- BAdam BlockOptimizer (https://github.com/Ledzy/BAdam, Apache-2.0,
                  NeurIPS 2024, arXiv:2404.02827), transformers import made optional.
"""
from .soap import SOAP
from .block_optim import BlockOptimizer
```

- [ ] **Step 2.2: Patch the transformers imports in `block_optim.py`**

In `src/optim/block_optim.py`, replace the two lines:

```python
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.integrations import is_deepspeed_zero3_enabled
```

with:

```python
# rion vendoring: transformers is optional (only used for layernorm classification
# and deepspeed detection; rion uses neither).
try:
    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
except Exception:
    ALL_LAYERNORM_LAYERS = [torch.nn.LayerNorm]
try:
    from transformers.integrations import is_deepspeed_zero3_enabled
except Exception:
    def is_deepspeed_zero3_enabled():
        return False
```

Make no other edits to either vendored file.

- [ ] **Step 2.3: Verify imports**

Run:
```bash
.venv/Scripts/python.exe -c "from src.optim import SOAP, BlockOptimizer; print('ok')"
```
Expected: `ok` (a BAdam deprecation/logging line is acceptable; an ImportError is not).

- [ ] **Step 2.4: Commit**

```bash
git add src/optim/
git commit -m "feat: vendor SOAP and BAdam BlockOptimizer into src/optim"
```

---

### Task 3: `cycles/grow_rion.py` — selftest first, then implementation

**Files:**
- Create: `cycles/grow_rion.py`

- [ ] **Step 3.1: Write the full tool (selftest included)**

Create `cycles/grow_rion.py` with exactly this content:

```python
"""
grow_rion.py -- depth+width up-scaling: rion-500m (24L x 1280) -> rion-4b (66L x 2048).

Spec: docs/superpowers/specs/2026-08-20-rion-2b-growth-design.md (Rion-4B)

Widen (function-preserving to ~1e-2 logit drift):
  * 2D weights: old block top-left, new rows/cols = N(0, 2e-3) noise
    (exact-zero padding would make new-capacity grads identically zero -> dead).
  * qkv is FUSED (3*d, d): split into Q,K,V, expand each independently, re-fuse.
    head_dim stays 64, new heads append after old ones -> RoPE unchanged.
  * RMSNorm weights: multiply by sqrt(d_old/d_new) (=0.7906 for 1280->2048),
    new entries = that same scale; compensates rms() averaging over more dims.
Deepen (exact identity at init):
  * 42 fresh blocks interleaved among the 24 old ones (LLaMA-Pro); each new
    block's attn.out_proj.weight and ffn.down_proj.weight zeroed -> pre-norm
    residual branches emit exactly 0 -> bitwise-identical logits.

Verification gate: max |logit diff| <= 0.05 on real vault text, else no output
checkpoint and nonzero exit. Verification runs on CPU by default: two fp32
models (2 GB + 13.8 GB) don't reliably fit GPU 0, and 8x256 tokens on CPU
takes only minutes.

Usage:
  python cycles/grow_rion.py --selftest                     # CPU, tiny configs
  python cycles/grow_rion.py \
      --ckpt checkpoints/rion-500m-rag-mt2/best.pt \
      --out checkpoints/rion-4b/grown.pt
"""
import os
import sys
import math
import json
import glob
import argparse

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

NOISE_STD = 2e-3
DRIFT_GATE = 5e-2

BLOCK_TENSORS = [
    "attn_norm.weight", "attn.qkv.weight", "attn.out_proj.weight",
    "ffn_norm.weight", "ffn.gate_proj.weight", "ffn.up_proj.weight",
    "ffn.down_proj.weight",
]


def widen_2d(old, rows, cols, gen):
    new = torch.randn(rows, cols, generator=gen, dtype=old.dtype) * NOISE_STD
    new[:old.shape[0], :old.shape[1]] = old
    return new


def widen_qkv(old, d_old, d_new, gen):
    q, k, v = old.split(d_old, dim=0)
    return torch.cat([widen_2d(m, d_new, d_new, gen) for m in (q, k, v)], dim=0)


def widen_norm(old, d_new):
    scale = math.sqrt(old.shape[0] / d_new)
    new = torch.full((d_new,), scale, dtype=old.dtype)
    new[:old.shape[0]] = old * scale
    return new


def interleave_layout(n_old, n_add):
    """Positions of old blocks with n_add fresh blocks evenly interleaved."""
    layout, inserted = [], 0
    for i in range(n_old):
        layout.append(("old", i))
        target = math.ceil(n_add * (i + 1) / n_old)
        layout.extend([("new", None)] * (target - inserted))
        inserted = target
    assert len(layout) == n_old + n_add
    return layout


def build_grown_state_dict(sd_old, cfg_old, cfg_new, seed):
    assert cfg_new.d_model % cfg_new.n_heads == 0
    assert cfg_old.d_model // cfg_old.n_heads == cfg_new.d_model // cfg_new.n_heads, \
        "head_dim must not change (RoPE tables depend on it)"
    gen = torch.Generator().manual_seed(seed)
    d_o, d_n, f_n = cfg_old.d_model, cfg_new.d_model, cfg_new.d_ff

    wide = {
        "tok_emb.weight": widen_2d(sd_old["tok_emb.weight"], cfg_new.vocab_size, d_n, gen),
        "final_norm.weight": widen_norm(sd_old["final_norm.weight"], d_n),
    }
    for i in range(cfg_old.n_layers):
        p = f"blocks.{i}."
        wide[p + "attn_norm.weight"] = widen_norm(sd_old[p + "attn_norm.weight"], d_n)
        wide[p + "attn.qkv.weight"] = widen_qkv(sd_old[p + "attn.qkv.weight"], d_o, d_n, gen)
        wide[p + "attn.out_proj.weight"] = widen_2d(sd_old[p + "attn.out_proj.weight"], d_n, d_n, gen)
        wide[p + "ffn_norm.weight"] = widen_norm(sd_old[p + "ffn_norm.weight"], d_n)
        wide[p + "ffn.gate_proj.weight"] = widen_2d(sd_old[p + "ffn.gate_proj.weight"], f_n, d_n, gen)
        wide[p + "ffn.up_proj.weight"] = widen_2d(sd_old[p + "ffn.up_proj.weight"], f_n, d_n, gen)
        wide[p + "ffn.down_proj.weight"] = widen_2d(sd_old[p + "ffn.down_proj.weight"], d_n, f_n, gen)

    torch.manual_seed(seed)  # deterministic fresh init for the new blocks
    model_new = RionTransformer(cfg_new)
    sd_new = model_new.state_dict()

    layout = interleave_layout(cfg_old.n_layers, cfg_new.n_layers - cfg_old.n_layers)
    for j, (kind, i) in enumerate(layout):
        pj = f"blocks.{j}."
        if kind == "old":
            for t in BLOCK_TENSORS:
                sd_new[pj + t] = wide[f"blocks.{i}." + t]
        else:
            sd_new[pj + "attn.out_proj.weight"] = torch.zeros_like(sd_new[pj + "attn.out_proj.weight"])
            sd_new[pj + "ffn.down_proj.weight"] = torch.zeros_like(sd_new[pj + "ffn.down_proj.weight"])
    sd_new["tok_emb.weight"] = wide["tok_emb.weight"]
    sd_new["lm_head.weight"] = wide["tok_emb.weight"]  # tied
    sd_new["final_norm.weight"] = wide["final_norm.weight"]

    model_new.load_state_dict(sd_new)  # strict: any shape mistake fails here
    return model_new, layout


@torch.no_grad()
def compare_models(model_a, model_b, seqs, device):
    """Two-pass compare: run A over all seqs, then B, so only one model's
    activations are live at a time. Returns (max |logit diff|, mean KL(a||b),
    argmax agreement fraction)."""
    logits_a = []
    model_a.eval().to(device)
    for ids in seqs:
        la, _ = model_a(ids.unsqueeze(0).to(device))
        logits_a.append(la.float().cpu())
    model_a.cpu()

    max_diff, kls, agree, total = 0.0, [], 0, 0
    model_b.eval().to(device)
    for ids, la in zip(seqs, logits_a):
        lb, _ = model_b(ids.unsqueeze(0).to(device))
        lb = lb.float().cpu()
        max_diff = max(max_diff, (la - lb).abs().max().item())
        pa = torch.softmax(la, dim=-1)
        kls.append((pa * (torch.log_softmax(la, -1) - torch.log_softmax(lb, -1))).sum(-1).mean().item())
        agree += (la.argmax(-1) == lb.argmax(-1)).sum().item()
        total += la.shape[1]
    model_b.cpu()
    return max_diff, sum(kls) / len(kls), agree / total


def load_vault_seqs(tokenizer_path, n_seqs, seq_len):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(tokenizer_path)
    files = sorted(glob.glob("rion_memory/**/*.md", recursive=True))
    files = [f for f in files if os.sep + "_" not in f][:40]
    text = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files)
    ids = sp.Encode(text)
    seqs = [torch.tensor(ids[i * seq_len:(i + 1) * seq_len], dtype=torch.long)
            for i in range(n_seqs)]
    assert all(len(s) == seq_len for s in seqs), "not enough vault text to build verify seqs"
    return seqs


def selftest():
    torch.manual_seed(0)
    tiny = dict(vocab_size=128, context_length=64)
    cfg_a = RionConfig(n_layers=4, n_heads=4, d_model=64, d_ff=256, **tiny)
    model_a = RionTransformer(cfg_a)
    sd_a = model_a.state_dict()
    seqs = [torch.randint(0, 128, (32,)) for _ in range(4)]

    # 1) deepen only (same width): must be EXACT
    cfg_c = RionConfig(n_layers=11, n_heads=4, d_model=64, d_ff=256, **tiny)
    model_c, layout = build_grown_state_dict(sd_a, cfg_a, cfg_c, seed=1234)
    d, kl, ag = compare_models(model_a, model_c, seqs, "cpu")
    assert d == 0.0, f"deepen-only must be exact, got max diff {d}"
    print(f"[selftest] deepen-only: exact (layout {[k for k, _ in layout]})")

    # 2) widen only (same depth): small drift
    cfg_b = RionConfig(n_layers=4, n_heads=6, d_model=96, d_ff=320, **tiny)
    model_b, _ = build_grown_state_dict(sd_a, cfg_a, cfg_b, seed=1234)
    d, kl, ag = compare_models(model_a, model_b, seqs, "cpu")
    assert d < DRIFT_GATE, f"widen drift {d} >= {DRIFT_GATE}"
    print(f"[selftest] widen-only: max diff {d:.2e}, KL {kl:.2e}, argmax agree {ag:.3f}")

    # 3) full grow: small drift
    cfg_d = RionConfig(n_layers=11, n_heads=6, d_model=96, d_ff=320, **tiny)
    model_d, _ = build_grown_state_dict(sd_a, cfg_a, cfg_d, seed=1234)
    d, kl, ag = compare_models(model_a, model_d, seqs, "cpu")
    assert d < DRIFT_GATE, f"full-grow drift {d} >= {DRIFT_GATE}"
    print(f"[selftest] full grow: max diff {d:.2e}, KL {kl:.2e}, argmax agree {ag:.3f}")
    print("[selftest] ALL PASS")


def main():
    ap = argparse.ArgumentParser(description="Grow rion-500m into rion-4b")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--out", default="checkpoints/rion-4b/grown.pt")
    ap.add_argument("--model-in", default="500m")
    ap.add_argument("--model-out", default="4b")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--verify-seqs", type=int, default=8)
    ap.add_argument("--verify-len", type=int, default=256)
    ap.add_argument("--device", default="cpu",
                    help="verification device; cpu default (4B fp32 barely fits GPU 0)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if os.path.exists(args.out) and not args.force:
        sys.exit(f"{args.out} exists; pass --force to overwrite")

    print(f"Loading {args.ckpt}")
    # weights_only load: the ckpt dict carries a pickled RionConfig + args,
    # so allowlist RionConfig instead of disabling the safety check entirely.
    torch.serialization.add_safe_globals([RionConfig])
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd_old = ckpt["model"] if "model" in ckpt else ckpt
    vocab = sd_old["tok_emb.weight"].shape[0]
    cfg_old = getattr(RionConfig, f"rion_{args.model_in}")(vocab_size=vocab)
    cfg_new = getattr(RionConfig, f"rion_{args.model_out}")(vocab_size=vocab)

    model_old = RionTransformer(cfg_old)
    model_old.load_state_dict(sd_old)

    print(f"Growing {cfg_old.n_layers}L x {cfg_old.d_model} -> {cfg_new.n_layers}L x {cfg_new.d_model}")
    model_new, layout = build_grown_state_dict(sd_old, cfg_old, cfg_new, args.seed)

    print(f"Verifying on {args.verify_seqs} vault sequences ({args.device})...")
    seqs = load_vault_seqs(args.tokenizer, args.verify_seqs, args.verify_len)
    max_diff, mean_kl, agree = compare_models(model_old, model_new, seqs, args.device)
    report = {
        "grown_from": args.ckpt, "seed": args.seed, "noise_std": NOISE_STD,
        "layout": [k for k, _ in layout],
        "max_abs_logit_diff": max_diff, "mean_kl": mean_kl, "argmax_agreement": agree,
    }
    print(json.dumps(report, indent=2))
    if max_diff > DRIFT_GATE:
        sys.exit(f"FAIL: max logit drift {max_diff:.4f} > {DRIFT_GATE}; checkpoint NOT saved")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model_new.cpu().state_dict(), "config": cfg_new,
                "grown_from": args.ckpt, "report": report}, args.out)
    print(f"PASS. Saved {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3.2: Run the selftest**

Run: `.venv/Scripts/python.exe cycles/grow_rion.py --selftest`
Expected: three `[selftest]` lines then `ALL PASS`. The deepen-only line must say `exact`. If the exactness assert fires, the identity construction is broken — fix before proceeding (check that pre-norm residual branches really end in the zeroed matrices; do not loosen the assert).

- [ ] **Step 3.3: Commit**

```bash
git add cycles/grow_rion.py
git commit -m "feat: grow_rion tool - widen+deepen with identity init and drift gate"
```

---

### Task 4: Real growth run (500M → 4B)

**Files:**
- Output: `checkpoints/rion-4b/grown.pt` (~13.8 GB fp32, not committed; `checkpoints/` is data)

- [ ] **Step 4.1: Run the growth**

Run (needs ~18 GB free CPU RAM; verification on CPU takes a few minutes):
```bash
.venv/Scripts/python.exe cycles/grow_rion.py --ckpt checkpoints/rion-500m-rag-mt2/best.pt --out checkpoints/rion-4b/grown.pt
```
Expected: the constructor prints `3391.4M parameters (66L, 2048D, 32H, 5632FFN)`, a JSON report with `max_abs_logit_diff` ≲ 0.02, `argmax_agreement` ≥ 0.99, then `PASS. Saved checkpoints/rion-4b/grown.pt`. If it FAILs the drift gate, stop and debug (widen math), don't loosen the gate.

- [ ] **Step 4.2: Record the report**

Copy the printed JSON report into the Task 9 TRAINING_LOG entry (keep the terminal output).

---

### Task 5: Optimizer wiring in `cycles/finetune_rag.py`

**Files:**
- Modify: `cycles/finetune_rag.py` (argparse ~line 186–203, model setup ~line 222–233, eval print ~line 280)

- [ ] **Step 5.1: Add "4b" to the model choices**

Replace:
```python
    parser.add_argument("--model", default="125m",
                        choices=["125m", "350m", "500m", "1b"],
                        help="RionConfig size preset (must match --ckpt)")
```
with:
```python
    parser.add_argument("--model", default="125m",
                        choices=["125m", "350m", "500m", "1b", "4b"],
                        help="RionConfig size preset (must match --ckpt)")
```

- [ ] **Step 5.2: Add optimizer flags**

After the line `parser.add_argument("--gpu", type=str, default=None, help="(consumed pre-torch)")` insert:
```python
    parser.add_argument("--optim", default="adamw", choices=["adamw", "soap"],
                        help="base optimizer (soap = second-order, arXiv:2409.11321)")
    parser.add_argument("--badam", action="store_true",
                        help="block-coordinate training: optimizer state for ONE "
                             "transformer block at a time (BAdam, arXiv:2404.02827)")
    parser.add_argument("--switch-block-every", type=int, default=None,
                        help="BAdam K; default n_train/(batch*accum*n_layers), min 50")
    parser.add_argument("--precond-freq", type=int, default=10,
                        help="SOAP preconditioner eigendecomposition interval")
```

- [ ] **Step 5.3: bf16 conversion for BAdam**

After `model = model.to(device)` and before `model.train()`, insert:
```python
    if args.badam:
        # BAdam holds fp32 master copies of only the active block; the resident
        # model should be bf16 (3.46B fp32 alone is 13.8 GB).
        model = model.to(torch.bfloat16)
        print("[badam] model converted to bfloat16")
```

- [ ] **Step 5.4: Replace the optimizer construction**

Replace:
```python
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr,
                                  betas=(0.9, 0.95), weight_decay=0.1)
```
with:
```python
    if args.optim == "soap":
        from src.optim import SOAP
        base_opt = SOAP(model.parameters(), lr=args.max_lr, betas=(0.95, 0.95),
                        weight_decay=0.01, precondition_frequency=args.precond_freq)
    else:
        base_opt = torch.optim.AdamW(model.parameters(), lr=args.max_lr,
                                     betas=(0.9, 0.95), weight_decay=0.1)
    if args.badam:
        from src.optim import BlockOptimizer
        # rion params are named blocks.N.*; BAdam's auto-detection only knows
        # HF's layers.N.*, so the block list must be explicit.
        switch_every = args.switch_block_every
        if switch_every is None:
            switch_every = max(50, len(train_ds) // (args.batch_size * args.accum * cfg.n_layers))
        optimizer = BlockOptimizer(
            base_optimizer=base_opt,
            named_parameters_list=list(model.named_parameters()),
            block_prefix_list=[[f"blocks.{i}."] for i in range(cfg.n_layers)],
            switch_block_every=switch_every,
            switch_mode="random",
            active_modules=["final_norm."],
            verbose=1,
        )
        print(f"[badam] {cfg.n_layers} blocks | switch every {switch_every} steps "
              f"| base={args.optim} | embedding+lm_head frozen")
    else:
        optimizer = base_opt
```

- [ ] **Step 5.5: Peak-VRAM print at eval**

Directly after the line `print(f"[eval] step {step} | val_loss {val_loss:.4f} | "` … `f"val_ppl {math.exp(min(val_loss, 20)):.2f}")`, insert:
```python
            if use_amp:
                print(f"[mem] peak allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
```

- [ ] **Step 5.6: CPU wiring check (tiny model, real optimizer stack)**

Run:
```bash
.venv/Scripts/python.exe -c "
import sys, torch
sys.path.insert(0, '.')
from src.rion_transformer import RionTransformer, RionConfig
from src.optim import SOAP, BlockOptimizer
torch.manual_seed(0)
cfg = RionConfig(n_layers=4, n_heads=4, d_model=64, d_ff=256, vocab_size=128, context_length=64)
m = RionTransformer(cfg).to(torch.bfloat16)
base = SOAP(m.parameters(), lr=1e-3, betas=(0.95, 0.95), weight_decay=0.01, precondition_frequency=2)
opt = BlockOptimizer(base_optimizer=base, named_parameters_list=list(m.named_parameters()),
                     block_prefix_list=[[f'blocks.{i}.'] for i in range(4)],
                     switch_block_every=3, switch_mode='ascending',
                     active_modules=['final_norm.'], verbose=1)
x = torch.randint(0, 128, (2, 32)); y = x.clone()
losses = []
for step in range(12):
    opt.zero_grad(set_to_none=True)
    _, loss = m(x, y)
    loss.backward()
    opt.step()
    losses.append(loss.item())
print('first', round(losses[0], 3), 'last', round(losses[-1], 3))
assert losses[-1] < losses[0], 'loss did not decrease'
print('OK: SOAP-in-BAdam steps, switches blocks, loss decreases')
"
```
Expected: block-switch messages (`Parameters with the following prefix will be trainable: ['blocks.0.', 'final_norm.']` …), then `OK: SOAP-in-BAdam steps, switches blocks, loss decreases`.

- [ ] **Step 5.7: Regression check — default path untouched**

Run:
```bash
.venv/Scripts/python.exe -c "
import subprocess, sys
out = subprocess.run([sys.executable, 'cycles/finetune_rag.py', '--help'], capture_output=True, text=True).stdout
assert '--optim' in out and '--badam' in out and '4b' in out
print('OK: flags present, help renders')
"
```
Expected: `OK: flags present, help renders`.

- [ ] **Step 5.8: Commit**

```bash
git add cycles/finetune_rag.py
git commit -m "feat: SOAP and BAdam block-wise training options in finetune_rag"
```

---

### Task 6: "4b" choices in serving + eval harness

**Files:**
- Modify: `run_rag.py:275`
- Modify: `cycles/cycle79_error_taxonomy.py:267`

- [ ] **Step 6.1: run_rag.py**

Replace:
```python
    parser.add_argument("--model", default="500m",
                        choices=["125m", "350m", "500m", "1b"],
                        help="RionConfig size preset (must match --ckpt)")
```
with:
```python
    parser.add_argument("--model", default="500m",
                        choices=["125m", "350m", "500m", "1b", "4b"],
                        help="RionConfig size preset (must match --ckpt)")
```

- [ ] **Step 6.2: cycle79_error_taxonomy.py**

Replace:
```python
    ap.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b"])
```
with:
```python
    ap.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b", "4b"])
```

- [ ] **Step 6.3: Verify both parse**

Run:
```bash
.venv/Scripts/python.exe cycles/cycle79_error_taxonomy.py --selftest
```
Expected: the existing selftest passes (exercises the file end-to-end on CPU).

- [ ] **Step 6.4: Commit**

```bash
git add run_rag.py cycles/cycle79_error_taxonomy.py
git commit -m "feat: accept --model 4b in run_rag and cycle79 harness"
```

---

### Task 7: GPU smoke fine-tune (50 steps)

**Files:**
- Output: `checkpoints/rion-4b/best.pt` + `training_log.json` (data, not committed)

- [ ] **Step 7.1: Run 50 SFT steps with SOAP-in-BAdam**

Run (**`--gpu 5070`, never `blackwell` — see environment facts**):
```bash
.venv/Scripts/python.exe cycles/finetune_rag.py --model 4b --ckpt checkpoints/rion-4b/grown.pt --out checkpoints/rion-4b --data data/rag_sft_v2_mt16_think3 --optim soap --badam --steps 50 --batch-size 2 --accum 8 --max-lr 5e-5 --warmup 10 --eval-interval 25 --eval-steps 10 --ckpt-interval 1000 --gpu 5070
```
Expected:
- `[gpu-select] pinned to NVIDIA GeForce RTX 5070 Ti`
- `[badam] model converted to bfloat16`, `[badam] 66 blocks | switch every 50 steps | base=soap …` (switch-every floor kicks in: 50)
- Loss at step 1 in the same ballpark as the mt2 val loss (~0.3–1.5, since the grown model is function-preserving); **decreasing trend by step 50**; no NaN.
- `[mem] peak allocated:` **< 15 GiB** (budget: bf16 weights 6.9 + SOAP block ~1.6 + fp32 masters 0.4 + checkpointed activations 2–3). If OOM: retry `--batch-size 1 --accum 16`; if still OOM, add `--precond-freq 20` and report.
- A `best.pt` written on the step-25 or step-50 eval.

- [ ] **Step 7.2: Record numbers**

Note step-1 loss, step-50 loss, tok/s, peak GiB for the Task 9 log entry.

---

### Task 8: Response testing

**Files:** none modified (results recorded in Task 9)

- [ ] **Step 8.1: cycle79 live harness on the 4B**

Run:
```bash
.venv/Scripts/python.exe cycles/cycle79_error_taxonomy.py --live --model 4b --ckpt checkpoints/rion-4b/best.pt --gpu 5070
```
(If the script lacks `--gpu`, prefix with `CUDA_VISIBLE_DEVICES=0` instead.)
Expected: completes end-to-end, prints bucket counts (correct/distraction/retrieval-miss/format/extraction-fail) + echo/contamination/followup probes. **Success = the harness runs and numbers are recorded.** The smoke-tuned 4B is NOT expected to beat mt2's B=86.8% — the new layers are empty until the healing pretrain (out of scope, spec §Component 4).

- [ ] **Step 8.2: run_rag spot checks**

Run:
```bash
.venv/Scripts/python.exe run_rag.py --model 4b --ckpt checkpoints/rion-4b/best.pt --gpu 5070 --query "How many parameters does Rion have?" --show-sources
```
and one more with a company question, e.g. `--query "When was Ford founded?"`. Expected: coherent grounded answers (quality comparable to the 500M is a pass at this stage); record latency per turn vs the 500M's ~0.18 s.

---

### Task 9: Documentation + final commit

**Files:**
- Modify: `docs/logs/TRAINING_LOG.md` (append entry)
- Modify: `docs/PROJECT_STATUS.md` (Next steps section)

- [ ] **Step 9.1: TRAINING_LOG entry**

Append to `docs/logs/TRAINING_LOG.md` (fill the bracketed fields with the measured numbers recorded in Tasks 4, 7, 8):

```markdown
## 2026-08-25 — rion-4b growth (24L×1280 → 66L×2048×32H) + SOAP-in-BAdam

- Grew `rion-500m-rag-mt2/best.pt` → `checkpoints/rion-4b/grown.pt` with
  `cycles/grow_rion.py` (seed 1234, noise 2e-3, interleaved identity blocks).
  Verification: max |Δlogit| [measured], KL [measured], argmax agree [measured].
- Optimizer: SOAP (betas .95/.95, wd .01, precond every 10) inside BAdam
  BlockOptimizer (66 blocks, switch every 50, random order, embedding+lm_head
  frozen, final_norm always active). Model bf16; fp32 master per active block.
- Smoke (50 steps, batch 2×8, lr 5e-5): loss [step1] → [step50], [tok/s] tok/s,
  peak [GiB] GiB on the 5070 Ti.
- cycle79 --live on the smoke checkpoint: buckets [c/d/rm/f/ef], echo [n/72],
  contam [n/72], follow-up [n/36]. Baseline mt2: 47/3/1/0/2, 0/72, 0/72, 33/36.
  NOT expected to beat mt2 yet — new layers are empty until the healing
  pretrain on data/pretrain_v2 (~1.5 months at ~2.5-3k tok/s for 10B tokens,
  separately scheduled).
- Size rationale: 4B (66L×2048×32H, head_dim 64) is the largest rion that
  trains AND serves on the 5070 Ti alone; 8B bf16 (16.6 GB) exceeds the card.
- Gotchas encoded in code/plan: BAdam needs explicit `blocks.{i}.` prefixes
  (its regex only knows HF `layers.`); `--gpu 5070` (NOT `blackwell`, which
  matches the PRO 2000's name); SOAP re-inits per block visit → keep K ≥ 50.
```

- [ ] **Step 9.2: PROJECT_STATUS next-steps note**

In `docs/PROJECT_STATUS.md`, add to the top of "Next steps":

```markdown
0. **rion-4b track** (2026-08-25): grown 66L×2048×32H checkpoint at
   `checkpoints/rion-4b/grown.pt`; SOAP-in-BAdam wiring in `finetune_rag.py`
   (`--optim soap --badam`). NEXT: healing pretrain on `data/pretrain_v2`
   (~1.5 months), then re-run cycle79 vs mt2 baseline, then Breathe-Cycle
   pruning to slim back down.
```

- [ ] **Step 9.3: Commit**

```bash
git add docs/logs/TRAINING_LOG.md docs/PROJECT_STATUS.md
git commit -m "docs: rion-4b growth run log and status"
```

---

## Self-review notes (already applied)

- Spec coverage: preset (T1), grow tool + verification (T3–4), vendored optimizers + wiring (T2, T5), 4b plumbing (T6), smoke (T7), response testing (T8), docs (T9). Healing pretrain and pruning are explicitly out of scope in the spec.
- Retarget consistency (2B→4B): all sizes are 66L×2048×32H/5632; expected constructor print 3391.4M; grown.pt ~13.8 GB; verification moved to CPU two-pass because two fp32 models no longer fit GPU 0.
- Type/name consistency: `SOAP`/`BlockOptimizer` exported from `src/optim/__init__.py` (T2) and imported exactly so in T5; `blocks.{i}.` prefixes match `RionTransformer.blocks` (`src/rion_transformer.py:319`); `rion_4b` name matches the `getattr(RionConfig, f"rion_{args.model}")` pattern used by all three CLIs.
- grow_rion saves `config` in the checkpoint dict like finetune_rag does, so downstream `--ckpt` loading is uniform.
