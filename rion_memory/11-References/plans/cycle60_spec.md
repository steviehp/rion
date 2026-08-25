---
type: reference
source: docs/plans/cycle60_spec.md
---

# Cycle 60 Spec — The Gating Bridge: Eq.3 on the Real 125M with Real kNN Confidences

**Status: SPEC (2026-06-11). Pre-registered before any code is run. Runs on the 5070 Ti; Blackwell pretrain untouched.**

## Why this cycle exists

The 2026-06-10 audit found a structural skew: every systems/retrieval result ran on
real models or hardware, but the Eq.3 gating thread (Cycles 51, 53, 54) has only ever
been validated on numpy MLPs (h<=128, V=20, synthetic facts, oracle or synthetic
confidences). Cycle 60 tests all three cycles' claims at once on the only substrate
that matters before the 500M era. **The predictions below are registered in advance;
post-hoc reinterpretation of a miss counts as a miss.**

## Substrate

- Model: [[Rion]]-125M (`best.pt`, step 42000, v1 tokenizer) — continued training
  (fine-tune regime), AdamW, bf16 autocast, eff. batch 64, repo conventions
  (ignore_index=-1, pre-shifted targets, `_select_gpu` pre-torch).
- Structure data: TinyStories train split (model's native distribution). Val
  structure CE measured on held-out TinyStories, verified fact-free.
- Facts: N synthetic template facts ("The <relation> of <entityA> is <entityB>",
  random entity strings, sanitized via `rion_text.sanitize()` to avoid v1-tokenizer
  UNK confounds). Each fact also indexed in a [[FAISS-Obsidian-Integration]] store (MiniLM embeddings, same
  machinery as the vault index).
- Mixing: fact sentences interleaved into the training stream at a controlled
  presentations-per-fact rate.

## The real confidence signal (the point of the cycle)

For every training token, compute retrieval confidence w offline at data-prep time:
max cosine similarity of the token's context window embedding against the fact store.
Store w alongside the token stream (fp16 sidecar array). Training reads (token, w)
pairs — no retrieval in the hot loop.

Report the empirical confidence distributions: mean/sigma of w on fact tokens vs
structure tokens, and their overlap. **Cycle 51's crossover claim hinges on noise
sigma; we finally measure the real sigma.** Gate value: lambda_i = alpha * curve(w_i),
alpha = 0.85 (the documented ceiling — its long-horizon leak is a known, separate issue
per Cycle 53 finding 4).

## Arms (pre-registered, no additions mid-cycle)

Gating implemented as per-token loss weighting `(1 - lambda_i)` (= naive gradient
discounting). Strict variant: two backward passes per step — gated loss populates
Adam's m, ungated populates v (Cycle 53 "decoupled", which matched strict within
noise and is implementable at 125M without per-sample gradients).

| Arm | Curve | Optimizer gating |
|---|---|---|
| A no-gate | — | — |
| B naive-linear | 1-w | loss weights only |
| C naive-hard | hard @ w>0.5 | loss weights only |
| D decoupled-linear | 1-w | m gated / v ungated |

Repetition levels: **HIGH** (~24 presentations/fact — leakage measurable, Cycle 53/54
regime) and **LOW** (~3 presentations/fact — realistic pretrain regime, Cycle 54's
noise-filter claim). 4 arms x 2 reps x 2 seeds = 16 runs, 3,000 steps each,
identical batch order per (rep, seed). Budget: ~16 GPU-hours on the 5070 Ti;
checkpoint metrics at steps 1,000 / 2,000 / 3,000 for the erosion test.

## Metrics

1. **Structure CE**: val loss on held-out fact-free TinyStories (core quality).
2. **Fact leakage**: model-only (retrieval OFF) exact-match accuracy on fact
   completions; chance level reported from a scrambled-entity control.
3. **Retrieval-ON fact accuracy**: sanity check that the store answers what the
   weights refuse (the division of labor actually working end-to-end).

## Pre-registered predictions and falsification thresholds

| # | Source | Prediction at 125M | Falsified if |
|---|---|---|---|
| P1 | Cycle 54 | At LOW rep, best gated arm beats A on structure CE by >= 0.02 nats, with effect > seed spread | gated - ungated < 0.01 nats or inside seed spread |
| P2 | Cycle 51 | At 125M capacity, B (linear) beats C (hard) on structure CE; C beats B on leakage | hard wins CE at this scale (would mean the toy crossover doesn't transfer or real sigma is small) |
| P3 | Cycle 53 | In HIGH rep, B's leakage suppression erodes between step-1k and step-3k checkpoints; D retains more | B's retention flat/improving, or D <= B |
| P4 | Cycles 51/53 | At HIGH rep, C and D hold leakage <= 2x chance while A approaches ceiling | gated leakage tracks A |

## Decision rule (written now, executed later)

- **P1 holds** -> Eq.3-as-noise-filter is real at transformer scale; wire naive
  per-token gating into the 500M-era [[Concept-Supervised-Fine-Tuning|SFT]]/continued-pretrain path, and the toy-MLP
  method is retroactively validated as a cheap research substrate.
- **P1 fails** -> the gating thread is PARKED for training purposes (retrieval keeps
  its serving role; Eq.3 keeps no training role). Rho-1-style data-level filtering
  (Cycle 58 thread) becomes the only surviving "filter the gradient noise" mechanism —
  the two are tested independently on purpose.
- **P2/P3/P4 outcomes** update curve choice and optimizer variant in Model_Rion.md
  section 3A but do not by themselves park the thread.

## Confound checklist

- [ ] Val structure set verified to contain zero injected facts (string + embedding scan)
- [ ] Fact sentences pass v1-tokenizer round-trip with 0 UNKs (else the v1 OOV bug
      contaminates fact gradients — the exact failure mode that sank the [[Concept-Retrieval-Augmented-Generation|RAG]] v1 fine-tune)
- [ ] Identical batch order across arms within each (rep, seed) pair
- [ ] Scrambled-entity chance baseline measured, not assumed
- [ ] Confidence sidecar built once and shared by all arms (no per-arm retrieval variance)
- [ ] Report real w distributions (mean/sigma/overlap) before any training result

## Artifacts (planned)

- `cycles/cycle60_real_gating_bridge.py` (data prep + training + eval)
- `data/cycle60_confidence_sidecar.npz`, `data/cycle60_results.json`
- TRAINING_LOG entry win or lose; predictions table scored explicitly P1-P4
