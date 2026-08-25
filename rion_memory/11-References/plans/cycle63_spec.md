---
type: reference
source: docs/plans/cycle63_spec.md
---

# Cycle 63 Spec — Per-Group Learning Rates Driven by Microbatch Gradient SNR

**Status: SPEC + NumPy validation done (2026-06-15). Builds directly on cycle 62. GPU run on the
5070 Ti pending. Touches only `cycles/cycle63_*` — no training pipeline, no Blackwell pretrain.**

## Why this cycle exists

Cycle 62 showed scalar hypergradient LR adaptation only *matches* a tuned LR — it's throttled by
the worst-conditioned direction (one global knob). Two cheap, RION-native upgrades were proposed:
(#1) give each parameter **group** its own LR, and (#3) drive adaptation with the **gradient SNR**
that grad-accum already produces for free. Cycle 63 fuses them and asks: does per-group adaptation
convert the premise (layers want different rates) into a real win?

## Method

For each parameter group `g` (a layer / gate), each step:
```
gA_g, gB_g  = gradients of the two microbatch halves restricted to group g
snr_g       = max(0, cos(gA_g, gB_g))                 # confidence: is the gradient clean? (>=0)
ema_g       = 0.7*ema_g + 0.3*mean(gA_g,gB_g)          # denoised running gradient
cstep_g     = cos(mean(gA_g,gB_g), ema_g_prev)         # braking sign: am I overshooting?
s_g         = 0.8*s_g + 0.2*cstep_g
lr_g        = clip( lr_g * (1 + mu * snr_g * s_g), lo, hi )   # SNR scales magnitude, cstep sets sign
update group g with lr_g using the full (mean) gradient
```
Design rationale (learned the hard way in validation): SNR alone has **no brake** (half-batch
agreement is almost always positive → LR runs to the cap → divergence). The consecutive-step
cosine provides the brake, but on minibatches it is **biased negative** by noise → systematic
shrink. So the brake is computed against a **denoised EMA gradient**, and SNR only scales the
magnitude. Both fixes were necessary.

## Pre-registered predictions vs. NumPy result (2-layer MLP, ill-conditioned, batch 256)

| # | Prediction | Outcome |
|---|-----------|---------|
| P1 | per-group+SNR **beats** the grid-best fixed LR | **MISS** — 0.800 vs 0.614. Backs off when the global LR is already optimal; can't find a faster regime. No free lunch. |
| P2 | the groups' learned LRs **diverge** (layers want different rates) | **HIT** — 4.3× (layer1 0.43 vs layer2 0.10). |
| P3 | per-group+SNR **>= scalar HD** | **HIT, strongly** — in the recovery regime (all from a 10× too-small LR): per-group 0.800 vs scalar-HD 0.996 vs fixed-small 1.000 vs tuned 0.614. Per-group recovers ~half the gap; scalar HD stalls. |

**Honest summary:** the win is **robustness** — per-group + SNR rescues a mis-specified LR far
better than scalar HD, and the per-layer divergence is real. It does **not** beat a perfectly tuned
LR. Two failure modes were found and fixed in the method (SNR needs a brake; the brake needs
denoising) — these directly motivate the improvements below.

## Files
- `cycles/cycle63_pergroup_numpy.py` — CPU mechanism validation (run; results in `results/cycle63_numpy/`).
- `cycles/cycle63_meta_lr.py` — CUDA, small GPT, per-layer groups, for the 5070 Ti. Run:
  `python cycles/cycle63_meta_lr.py --gpu 0`.

## Verification
NumPy validation reproduces P2/P3; GPU script `py_compile`-clean; identical model init across the
4 runs (fair); pre-registered predictions judged above (a miss counts as a miss).
