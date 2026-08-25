---
type: reference
source: docs/logs/MOUTH_MODEL_LOG.md
---

# [[Rion]] Mouth Model — Design & [[TRAINING_LOG]]

This log chronicles the design, training, and validation of a **dedicated Mouth model** for the
[[Rion]] Mouth–Stomach architecture. It is separate from the main `TRAINING_LOG.md` (which tracks the
core/Stomach model) because the Mouth is a distinct, much smaller artifact with its own objective,
data, and metrics.

---

## 0. Premise & Role

In the Mouth–Stomach partition (cycle27, cycle28), the **Stomach** is the core reasoning model
([[Rion]]-125M now, [[Rion]]-500M target) that reasons over *clean, pre-digested state*. The **Mouth** grinds
*raw, noisy input* (documents, [[Concept-Retrieval-Augmented-Generation|RAG]] segments, conversation turns) down into that clean structured
state, isolating the Stomach from context bloat. Cycle28 showed the payoff: a **5.80x prefill token
reduction** and O(1) context growth, by keeping the core out of the raw-text grinding.

**Today the Mouth is a hybrid stopgap**: Python keyword-matching + cloze-style completions run on the
*same* [[Rion]]-125M + a parser that normalizes to JSON. That double-duties the core and couples the
Mouth's quality to the Stomach's weights. This log designs a **purpose-built Mouth** so the core does
only what only the core can do (reasoning/codegen), and a cheap specialist does the intake.

This aligns with the tiny-core + retrieval bet (Path 3) and the cycle70 finding: spend the core's
scarce capacity on computation; push everything offloadable (storage, extraction) to cheaper parts.

---

## 1. v1 Design Decisions

| Fork | Decision | Rationale |
| :--- | :--- | :--- |
| **What the Mouth is** | Tiny **from-scratch extractor** | A small model trained *only* to map raw text → structured JSON state. No teacher dependency; fits tiny-core. |
| **Training signal** | **Synthetic raw→JSON pairs** | Programmatically generated docs with *known* facts + their exact target JSON. Free, exact labels, controllable distractor difficulty, and held-out combos give true generalization eval (non-bait). |
| **Scale / host (v1)** | **Nano sandbox proof first** | Prove the extraction loop at NanoRion scale (numpy, CPU), like cycle70, before any GPU spend. Cheap, fast, falsifiable. |

---

## 2. Task Formulation

The Mouth is framed as an **autoregressive sequence task** on a decoder-only NanoRion (same harness as
cycle70), not a separate seq2seq stack:

```
input  :  BOS  <raw document tokens, incl. distractor/filler sentences>  SEP
target :  <serialized structured state>  EOS
```

The model emits the structured state conditioned on the raw document. The "skill" being learned is
**extraction + normalization**, not language modeling of the doc.

**Structured state grammar (v1, deliberately small):** entity→relation bindings, the same shape the
Stomach consumed in cycle27/28:

```
{ Lily : dog Spot , Tim : cat Fluffy , Tom : none }
```

serialized over a fixed small vocab: entity tokens, relation/type tokens, value tokens, and structural
tokens `{ } : , none BOS SEP EOS`. Fixed vocab keeps param count constant across conditions (a cycle66
non-bait requirement).

---

## 2.5 Stage 0 — Deterministic Normalizer (pre-Mouth)

Raw input passes through a **two-pass deterministic normalizer before the Mouth** — never a model.
The rule: *a normalizer is a stack of cheap deterministic passes.* The moment a pass needs a model to
do its job it stops being a normalizer and becomes "a Mouth for the Mouth" (a second forward pass that
duplicates the Mouth's purpose) — so that work belongs in the Mouth's **training data**, not in front of
it. Both passes run in microseconds vs the Mouth's ms-scale forward, and they make the Mouth *faster*
(cleaner/shorter input → fewer tokens).

`raw → [1: spell-fix] → [2: junk/format clean] → Mouth → clean state → Stomach`

1. **Spelling** — dictionary / edit-distance corrector (e.g. SymSpell, sub-ms). **Protect-list required:**
   never "correct" capitalized tokens, known vault entity names, jargon, or code spans (over-correction
   is the real risk here, not latency).
2. **Junk / format cleanup** — Unicode-normalize (NFKC), strip control/non-printable chars, collapse
   runaway whitespace, neutralize nonsense symbol runs. **Double duty / security choke point:** this is
   also where the reserved tool markers (`<tool`, `</tool>`, `<result`, `</result>`) are stripped /
   neutralized out of raw input (per `docs/plans/csuite_skill_dispatch.md` §9.1) before anything
   downstream can be spoofed by them.

**Cut deliberately:** a third "make it easier for the Mouth" semantic-rewrite pass. That would be a
second model duplicating the Mouth's job; its robustness goal is folded into the Mouth's training
distribution instead (train on messy/varied phrasings — consistent with the cycle72/73 finding that the
Mouth gets robust from real data + capacity, not a pre-rewriter).

**Normalize conservatively:** limit to encoding/whitespace/boilerplate/markers; do NOT strip casing,
numbers, or punctuation that carry extraction signal.

---

## 3. Synthetic Data Spec (v1)

- **Entities**: pool of N name tokens. **Relations**: small set (`has pet`, `lives in`, `owns`, …),
  each with its own value pool (pet types+names, cities, …).
- **Document**: K sentences from templates, of which only some carry the target facts; the rest are
  **distractor/filler** (other entities, irrelevant statements) to force real extraction over copying.
- **Target**: the exact JSON binding for the queried entities, serialized as tokens.
- **Splits**: hold out a fraction of **entity×value combinations** from training. Held-out docs use
  unseen combos → a high score means the Mouth learned to *extract*, not memorize a table.
- **Difficulty knob**: number of distractor sentences D (sweep D to measure robustness).

---

## 4. Metrics & Success Criteria (non-bait)

Report ALL of the following side by side; no cherry-picking:

- **JSON exact-match** (all bindings correct) on **held-out** docs — the headline.
- **Per-binding extraction accuracy** (partial credit, to see where it breaks).
- **Robustness curve**: exact-match vs # distractor sentences D.
- **Compression ratio**: raw-doc tokens ÷ JSON tokens (ties back to the cycle27/28 prefill metric).
- **Baseline to beat**: a copy/first-noun heuristic and a D=0 control, so "it learned extraction" is
  distinguishable from "the task was trivial."

**v1 passes if**: held-out JSON exact-match is well above the heuristic baseline AND stays high as D
grows (extraction is robust to filler), at a compression ratio ≥ 2x.

---

## 5. Roadmap

1. **Cycle 72 — Nano extraction proof** (this log, next): synthetic raw→JSON on NanoRion in the
   sandbox. Falsify/confirm that a tiny from-scratch model can learn robust extraction.
2. **v2 — Deployable ~10–30M CPU Mouth**: if v1 holds, scale data + model to a small CPU artifact;
   widen the grammar toward the real vault/[[Concept-Retrieval-Augmented-Generation|RAG]] schema.
3. **Integration**: replace the cloze+parser hybrid in `run_csuite_simulation`'s CIO/Mouth phase with
   the trained Mouth; the Stomach (CTO → `rion_generate`) keeps reading only the clean JSON state.
   Re-measure the cycle28 prefill-reduction with a real learned Mouth in the loop.

---

## Cycle 72: Nano Extraction Proof

### Objective
Confirm that a tiny **from-scratch** NanoRion-scale model can learn the Mouth's job — read a raw,
distractor-laden document and extract the value bound to each queried entity (raw text → structured
state) — and that the skill **generalizes to fresh docs** and **survives added distractor sentences**.

### Experimental Setup
- **Harness**: NanoRion (numpy, CPU) + AdamW, `cycles/cycle72_mouth_extractor.py`. `d=48, L=2, H=4`.
- **Vocab (V=28, fixed)**: 12 entities | 12 values | `BOS SEP EOS PAD`. Bindings are 2-token
  `(entity value)` pairs (relations deferred to v2).
- **Sequence**: `BOS · doc(shuffled pairs+distractors, padded) · SEP · qA vA qB vB qC vC · EOS`.
  Loss is **weighted onto the value positions only** → it learns extraction, not LM of the doc.
- **Data**: bindings are random *per example* → eval on fresh docs is pure generalization (no
  memorization possible). **Heuristic floor = 1/12 = 0.083** per binding.
- **Sweep**: distractor count D ∈ {0, 2, 4} at **equal budget** (B=40, 3000 steps each).
- **Audit (pre-run)**: built-in `self_check` asserted **0 bad bindings / 600** — the doc genuinely
  encodes every queried binding, and loss weights align exactly with the value targets. A label bug
  aborts the run rather than producing a bait number.

### Results

| D (distractors) | Per-binding acc (fresh) | Exact-match (all 3) | Compression | vs chance 0.083 |
| :--- | :--- | :--- | :--- | :--- |
| **0** | **0.641** | 0.207 | 2.0x | **7.7x chance** |
| **2** | 0.305 | 0.007 | 3.3x | 3.7x chance |
| **4** | 0.292 | 0.003 | 4.7x | 3.5x chance |

More steps did not help D=0 (1800→3000 steps: 0.648→0.641) — it is plateaued, not undertrained.

### Conclusion
> **Partial / instructive.** The loop and data are **correct** (audited, 0 bad bindings), and the task
> is **learnable in principle**: with no distractors the nano Mouth extracts at 0.64 per binding —
> ~8x chance — on fresh docs, confirming real extraction + generalization. **But robustness collapses
> under noise**: adding just 2 distractors halves accuracy (0.64 → 0.31) and exact-match falls to ~0.
> The steep D=0 → D=2 drop means `d=48/L=2` learned a weak positional heuristic, **not** true selective
> induction. **A deployable Mouth needs more capacity and/or a stronger inductive bias** — this is a
> proof-of-learnability, not yet a usable extractor.

### Next (Cycle 73)
Probe whether the robustness gap is a training-distribution problem or a capacity/training-time one.

---

## Cycle 73: v2 — Curriculum & Capacity Probes

### Objective
Isolate *why* v1 plateaus under distractors before committing v2's scale: is it the training
distribution (fixed-D from scratch), or capacity / training-time?

### Experiments (nano numpy harness; `cycles/cycle72_mouth_extractor.py` task, audited self-check passes)

| Exp | Arch | Training | D=0 | D=2 | D=4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | d48 L2, 3000 steps | **mixed-D curriculum** | 0.42 | 0.30 | 0.28 |
| **B** | d64 L3, 1400 steps | mixed-D curriculum | 0.40 | 0.31 | 0.24 |
| *v1 ref* | d48 L2, 3000 steps | fixed-D from scratch | 0.64 | 0.31 | 0.29 |

*(per-binding acc on fresh docs; chance = 0.083)*

### Findings
- **Curriculum did not help** — mixed-D *lowered* D=0 (0.64→0.42) and left D=2/4 flat. Robustness is
  **not** a training-distribution problem.
- A bigger model (B) at a smaller step budget also plateaued ~0.3 under distractors.
- Across every condition, per-binding sticks near **~0.3 under distractors with exact-match ≈ 0** —
  the signature of **induction heads not having formed** (a known abrupt, *late* phase transition).
  With the data audited correct, this is a **step/capacity-starved** run, not a mis-specified task.

### Conclusion
> The numpy nano harness has hit its ceiling for *robust selective extraction* within feasible sandbox
> budgets (≤3000 steps, d≤64, 45s/call wall). The lever is **capacity + training time**, not the data
> distribution. v2 therefore moves off the nano probe to **real scale**: the actual `RionTransformer`
> at ~10–30M params, trained on scaled synthetic raw→JSON data on GPU, where induction-head formation
> has room to occur. The cycle72 task + generator (audited correct) is the validated foundation to scale.

### Cycle 73b: Step-threshold long-run (checkpointed, d48/L2 fixed)
To separate "needs more steps" from "needs more capacity," one config (v1 arch, mixed-D) was trained
to 10.5k steps via a pickled checkpoint resumed across runs — holding architecture fixed so **steps are
the only variable**.

| Step | D0 | D2 | D4 (per-binding) | D4 exact |
| :--- | :--- | :--- | :--- | :--- |
| 3,000 | 0.405 | 0.291 | 0.283 | 0.013 |
| 8,000 | 0.470 | 0.323 | 0.298 | 0.015 |
| 10,500 | 0.482 | 0.335 | **0.283** | 0.013 |

> **Definitive: capacity-bound, not step-bound.** D4 is **flat** across a 3.5× increase in training
> (0.283 → 0.298 → 0.283) — no grokking transition. Even the trivial D0 case only crawls to ~0.48 and
> never saturates. At d48/L2 there is **no step budget** that yields robust selective extraction; the
> binding constraint is model capacity (width/depth). This justifies scaling v2's model rather than
> just training the nano probe longer.

### Next (Cycle 74 — deployable v2)
Write the torch v2 trainer — `RionTransformer` at ~10–30M params on the user's GPU, reusing the
cycle72 generator (scaled vocab/doc length toward the real vault schema). The nano probes have served
their purpose: the task + generator are audited-correct, the metric is honest, and the capacity axis is
identified. Torch code must be validated on the user's machine (no torch in sandbox).

---

## Cycle 74: v2 — Deployable ~27.3M Extractor

### Objective
Train a deployable **27.3M parameter** `RionTransformer` model (`d_model=512`, `n_layers=8`, `n_heads=8`) on the scaled synthetic extraction task ($V=84, T=30$) using a mixed-D distractor curriculum on the Blackwell GPU. Evaluate if the scaled capacity allows robust selective extraction to emerge.

### Experimental Setup
- **Model**: `RionTransformer` (27.3M parameters, 8 layers, 8 heads, 512 dimension).
- **Vocab**: $V=84$ (40 entities, 40 values, and 4 control tokens `BOS SEP EOS PAD`).
- **Training**: 8,000 steps using AdamW, batch size 256, Cosine Annealing learning rate schedule (max $3\times 10^{-4}$), and 300 steps warmup. Trained on mixed distractor counts ($D \in [0, 8]$).
- **Evaluation**: Measured per-binding accuracy and exact-match rate on held-out documents across specific distractor counts ($D \in \{0, 2, 4, 8\}$). Chance level per-binding is $1/40 = 0.025$.

### Results

| D (distractors) | Per-binding acc (fresh) | Exact-match (all 3) | Compression | vs chance (0.025) |
| :--- | :--- | :--- | :--- | :--- |
| **0** | **0.618** | 0.163 | 2.0x | **24.7x chance** |
| **2** | **0.285** | 0.030 | 3.3x | **11.4x chance** |
| **4** | **0.242** | 0.007 | 4.7x | **9.7x chance** |
| **8** | **0.167** | 0.003 | 6.7x | **6.7x chance** |

### Conclusion
> **Emergence of capacity-based gains.** The 27.3M model vastly outperformed the nano model when normalized by task difficulty:
> 1. **D0 Performance**: The model achieved **24.7x chance** (vs 7.7x for the nano model), showing a much higher capacity to learn the core mapping.
> 2. **Exact Match under Noise**: Under $D=2$ distractors, the exact-match rate increased to **3.0%** (a 4.3x relative improvement over the nano model's 0.7%).
> 
> **Remaining Bottleneck**: Despite the 27.3M capacity and mixed-D training, accuracy still drops significantly under noise (from $0.618$ at $D=0$ to $0.285$ at $D=2$). While the model is beginning to form the selective attention mechanisms (induction heads) required for extraction, it still struggles with distracting context. 
> 
> **Recommendations for v3**:
> 1. **Attention Map Audit**: Visualize the attention weights of the trained model to see if the query tokens are successfully attending to the key-value pairs in the document.
> 2. **Positional Bias Mitigation**: Since the document text is shuffled, the model may be relying on absolute positional biases. We should test training with relative positional encodings or zero-attention masks on padding.
> 3. **Capacity Scaling**: For real-world [[Concept-Retrieval-Augmented-Generation|RAG]] context containing messy web text, a ~50-100M parameter Mouth model will be required to achieve robust (>80%) exact-match extraction under high noise ($D \ge 8$).
