# Rion-4B Depth+Width Growth with Block-wise SOAP — Design Spec

**Date:** 2026-08-20 (retargeted 2026-08-25: 2B → 4B per user decision)
**Status:** approved
**Owner:** steviehp

## Goal

Grow rion-500m (24L × 1280d, 475.9M non-emb params) into **rion-4b**
(66L × 2048d, 32 heads, d_ff 5632 — **3.457B total / 3391M non-emb**)
without losing what the 500M already knows, then fine-tune it on a 16 GB
GPU using **SOAP wrapped in BAdam's BlockOptimizer** (block-wise
second-order optimization), and measure response quality against the mt2
baseline. "Slim down later" is the existing Breathe Cycle (grow → prune)
applied after training — out of scope here, but the growth design must
not preclude it.

This is the project thesis (C_learn ≫ C_store, docs/PROJECT.md) applied
along the depth axis. 4B was chosen as the largest size that both trains
AND serves on the 5070 Ti alone (bf16 weights 6.9 GB; an 8B's 16.6 GB
exceeds the card, forcing dual-GPU pipeline splits forever).

## Why these pieces

- **66 layers**: user target, mirroring Qwen3.8-27B's depth (64L).
- **Width 2048 / 32 heads**: head_dim stays 64 (1280/20 = 2048/32), so
  RoPE frequency tables are unchanged — the single biggest widening risk
  removed by construction. (Note: NOT the rion_1b preset's 2048/16 —
  that head_dim is 128 and would break RoPE carry-over.)
- **BAdam** (Ledzy/BAdam, NeurIPS 2024): full fine-tune of the 3.46B
  needs ~55 GB for AdamW state — impossible on 16 GB. Block coordinate
  descent holds optimizer state for ONE transformer block at a time:
  `2M + 16M/D ≈ 7.8 GB` resident. This is the enabling technology.
- **SOAP** (nikhilvyas/SOAP, arXiv 2409.11321): Shampoo's preconditioner
  applied in Adam's eigenbasis; ~40% fewer iterations to a given loss.
  SOAP costs MORE memory than Adam (GG + Q matrices per weight), which is
  why it rides *inside* BAdam: block-wise SOAP state ≈ 1.6 GB fp32 for
  one 2048-wide block.
- **Not Unsloth**: its Triton fast-paths attach only to HF model classes;
  RionTransformer is a custom nn.Module. Out of scope.

## Component 1 — `rion_4b` preset

`RionConfig.rion_4b()` in `src/rion_transformer.py`:
n_layers=66, d_model=2048, n_heads=32, d_ff=5632, context_length=1024,
vocab_size=32000, use_gradient_checkpointing=True.
Expected: 3456.9M total / 3391.4M non-emb (constructor prints the
non-emb figure). Presets are how `finetune_rag.py --model` and
`run_rag.py` construct models, so serving and training pick the 4B up
with `--model 4b`.

## Component 2 — `cycles/grow_rion.py`

One-shot expansion tool. Input: `checkpoints/rion-500m-rag-mt2/best.pt`
(or `--ckpt`). Output: `checkpoints/rion-4b/grown.pt` (~13.8 GB fp32;
same dict format: `{"model": state_dict, "config": cfg,
"grown_from": ..., "report": ...}`) plus a printed verification report.

### Phase A — widen 1280 → 2048 (all 24 original blocks)

Strategy: **small-noise padding** (std 2e-3), NOT Net2Wider duplication
(duplication fights RMSNorm statistics) and NOT exact-zero padding
(zero padding makes all new-capacity gradients identically zero → dead
params forever; small noise + Adam/SOAP per-coordinate normalization
keeps them live from step 1).

Per tensor:
- `tok_emb.weight` (32000×1280 → ×2048): new cols = noise. lm_head is
  tied, so this also handles the head; new-channel logit drift is
  noise × noise ≈ negligible.
- `qkv.weight` (3·1280×1280 → 3·2048×2048): **split into Q,K,V, expand
  each independently, re-fuse.** Within each: rows are heads×64; old
  heads 0–19 copied, new heads 20–31 = noise rows. New input cols = noise.
  Expanding the fused matrix naively would scramble the head layout.
- `out_proj`, `gate_proj`, `up_proj`, `down_proj`: old block top-left,
  new rows/cols = noise. d_ff 3456 → 5632 handled the same way.
- **RMSNorm weights (attn_norm, ffn_norm ×24, final_norm): old entries
  × √(1280/2048) ≈ 0.7906; new entries = 0.7906.** RMSNorm averages
  over d_model; without this every layer output scales up ×1.265 at
  step 0.
- RoPE buffer: non-persistent, recomputed from config; head_dim
  unchanged → identical values. No action.

Function preservation: **near-exact** (drift from noise energy + the
eps term, expected max |Δlogit| ≲ 2e-2).

### Phase B — deepen 24 → 66, interleaved (LLaMA-Pro style)

42 new blocks constructed at 2048 wide with normal init, then
`attn.out_proj.weight` and `ffn.down_proj.weight` **zeroed** → in
pre-norm both branches emit exactly 0 → each new block is an **exact
identity** at init. Zero-out_proj blocks still receive gradients
(their inputs are nonzero), so they train — this is why LLaMA-Pro works.

Placement: after original block i (0-indexed), insert
`ceil(42·(i+1)/24) − ceil(42·i/24)` new blocks → 1–2 new blocks after
each original, evenly interleaved. Deterministic; recorded in the
report.

### Verification (built into the tool, `--verify`)

1. Strict `load_state_dict` (any shape mistake fails loudly); param
   count printed and recorded.
2. Max |Δlogit| and KL between 500M and grown model on ≥8 real
   sequences tokenized from `rion_memory/` text; threshold 5e-2 on
   max |Δlogit| (fail → nonzero exit, no checkpoint saved).
   **Runs on CPU in fp32** — the 3.46B fp32 model (13.8 GB) plus the
   500M does not reliably fit GPU 0's free VRAM, and CPU fp32 for
   8×256 tokens takes only minutes.
3. Greedy/argmax agreement reported (informational; the hard gate is
   the logit-drift threshold).

## Component 3 — optimizer wiring in `cycles/finetune_rag.py`

Vendor into `src/optim/`:
- `soap.py` (from nikhilvyas/SOAP, MIT-licensed, single file)
- `block_optim.py` (+ minimal patch) from Ledzy/BAdam (Apache-2.0)
  — vendoring keeps rion's zero-HF-dependency property; the vendored
  copy makes its `transformers` imports optional fallbacks.

New flags:
- `--optim {adamw,soap}` (default adamw — existing behavior untouched)
- `--badam` (off by default) + `--switch-block-every N` (default:
  computed as n_train/(batch·accum·D), floor 50 — BAdam clears the base
  optimizer's state at every switch, and SOAP burns its first step per
  visit re-initializing the preconditioner, so K must stay large)
- `--model 4b` works via the preset.

Composition when both set:
`BlockOptimizer(base_optimizer=SOAP(...), named_parameters_list=...,
block_prefix_list=[[f"blocks.{i}."] for i in range(cfg.n_layers)],
switch_block_every=K, switch_mode="random",
active_modules=["final_norm."])`.
The explicit prefix list is REQUIRED: BAdam's auto-detection regex only
matches HF-style `layers.N.` names, and rion uses `blocks.N.`.

Details:
- SOAP fine-tune LR stays in the current 5e-5 regime (3e-3 is the
  repo's from-scratch default), betas (0.95, 0.95), wd 0.01,
  precondition_frequency 10.
- The existing manual `get_lr` loop writes `param_groups[i]["lr"]`
  each step — works unchanged for both wrappers.
- With `--badam` the model converts to bf16 (BAdam keeps fp32 masters
  for the active block only; 3.46B fp32 resident would be 13.8 GB).
- `include_embedding=False, include_lm_head=False` (BAdam default)
  keeps the tied embedding frozen during block-wise passes;
  `final_norm.` rides in active_modules so the output scale can adapt.
- Grad clipping and checkpoint saving unchanged.

## Component 4 — training & testing protocol

1. **Smoke** (this session, GPU 0 / 5070 Ti — pass `--gpu 5070`; the
   string "blackwell" matches the PRO 2000's name!): 50 SFT steps on
   `data/rag_sft_v2_mt16_think3` with `--model 4b --optim soap --badam`;
   assert loss decreases, VRAM peak < 15 GB, no NaN. Expected budget:
   bf16 weights 6.9 + SOAP block ~1.6 + fp32 masters 0.4 + activations
   (checkpointed) ~2–3 GB ≈ 11–12 GB.
2. **Healing** (user-launched, ~1.5 months at ~2.5–3k tok/s for 10B
   tokens): the ~2.98B new params contain nothing; SFT alone teaches
   format, not capability. Continued pretraining on `data/pretrain_v2`
   is required before quality is expected. This spec sets it up; it
   does not run it.
3. **Response testing**: `cycles/cycle79_error_taxonomy.py --live
   --model 4b --ckpt checkpoints/rion-4b/best.pt` vs the standing mt2
   baseline (B = 86.8%, buckets 47/3/1/0/2, echo 0/72), plus
   interactive `run_rag.py` spot checks. Expectation management: the
   smoke-tuned 4B will NOT beat mt2 — the pass/fail for this session
   is "grows correctly, trains within memory, no regression vs the
   grown checkpoint's starting quality."

## Environment prerequisites

- `.venv` torch: **2.12.1+cu130 installed** (verified via dist-info;
  live `cuda.is_available()` check pending shell access).
- GPU 1 (RTX PRO 2000, external OCuLink) is ~15 GB occupied by other
  processes; all runs pin GPU 0 via `--gpu 5070` or
  `CUDA_VISIBLE_DEVICES=0`.
- Growth-tool verification needs ~18 GB free system RAM (two fp32
  models on CPU).

## Error handling

- grow_rion refuses to overwrite an existing `grown.pt` without
  `--force`.
- Verification failure → nonzero exit, no checkpoint emitted.
- finetune_rag: `--badam` without `--model 4b` is allowed (works for
  500M too); OOM guidance points at `--batch-size`/`--accum`, then
  `--precond-freq 20`.

## Out of scope

- The multi-week healing pretrain run itself.
- Pruning/slimming (existing Breathe machinery, applied post-training).
- Unsloth, HF porting, Qwen weights, multi-GPU/ZeRO-3, 8B-scale
  pipeline-parallel serving.
- kNN/vault changes (retrieval stack is model-size-agnostic).

## Success criteria

1. `grow_rion.py --verify` passes: strict state-dict load, max |Δlogit|
   ≤ 5e-2, argmax agreement reported.
2. 4B smoke fine-tune runs on the 5070 Ti under 15 GB with
   SOAP-in-BAdam; loss decreases over 50 steps.
3. cycle79 harness runs end-to-end against the 4B checkpoint and
   reports buckets (numbers recorded, not expected to beat mt2 yet).
4. Existing 500M paths (`--model 500m`, default adamw) behave
   identically to before the change.
