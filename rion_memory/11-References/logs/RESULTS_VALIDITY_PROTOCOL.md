---
type: reference
source: docs/logs/RESULTS_VALIDITY_PROTOCOL.md
---

# RION Results Validity Protocol — "the bullshit detector"

The most durable output of the meta-LR / knowledge-efficiency arc isn't a method — it's this checklist.
Every rule was bought with a specific failed experiment. Run ANY RION result through it before believing it.
Core principle learned the hard way: **a claim survives only if your instrument can actually check it.**
[[Concept-Muon-Optimizer|Muon]] survived because its claim (Δloss at equal compute) is measurable; everything else required measuring
"capability/knowledge/representation," which collapses — so it all got retracted.

## The checklist (each rule ← the failure that taught it)

1. **Convergence control.** Train until the metric stops moving before reading it.
   ← *capability/param scoreboard*: d24 "saturated" at recall 0.814 @500 steps → 1.000 @1000 steps. The
   "capacity wall" was undertraining. If a wall moves when you train longer, it isn't a wall.

2. **Compute-matched, not step-matched.** Compare at equal FLOPs/tokens, never equal steps.
   ← *Breathe cycle*: −24% wall at equal *steps* looked like a win; at equal *compute* it was +0.16 worse
   AND slower. Cheaper-per-step always flatters itself at equal steps.

3. **Pre-declare the metric and the denominator.** No post-hoc choice of what to divide by.
   ← *bits/param*: "1.2 ≈ Allen-Zhu 2" used block-params; on total-params it was 0.18. Denominator games.

4. **Paired seeds; report effect size vs its variance.** A mean diff smaller than its own std is noise.
   ← *adam_snr*: "+5%" on seed 1 → +1.0% (3/6) across seeds. *noise-aware vs schedule*: +0.18% (4/5) = noise.
   Use paired runs (same seed) so the difference isolates the change.

5. **Held-out, same-distribution eval.** Validate on unseen data from the SAME distribution.
   ← *selective-token*: a +3.6% "win" was a val set from a *different* Markov chain (measuring drift, not
   knowledge). Loss above random (>ln V) is the tell that your val set is wrong.

6. **Necessity / anti-tautology test.** The task must REQUIRE the mechanism you credit. Add a control that
   removes/trivializes the mechanism and confirm performance breaks.
   ← *KV-memory "proof"*: a dict recalling facts at 0 params is the *premise*, not a finding. Pure lookup
   can't distinguish "memory helps" from "memory IS lookup." ← *selective-token*: an "easy" anti-control
   showed informativeness mattered a little; without it you can't tell selection from luck.

7. **Pre-register the prediction.** Decide what counts as a hit before running; a post-hoc reinterpretation
   of a miss is a miss. ← *cycle 62* used this and it held up.

8. **State the most boring explanation first.** Before claiming a result, name the dullest cause (overhead,
   undertraining, noise, tautology, leakage) and rule it out. ← *hd_adam*: "perfectly robust across LRs"
   was "uniformly broken at loss 2.46." Flat-but-bad reads as robust to a careless metric.

If a result can't pass 1–8, it is not a result. Most of this arc's "wins" died at one of these gates.

## Track B benchmark spec — first benchmark built TO the protocol

Goal: measure **capability-per-parameter** in a way that is NOT a storage tautology — i.e., storage + computation.

Design:
- **Facts (storage):** lookup pairs that vary per run, e.g. `A→x`, `B→y` over a fixed small vocab
  (multi-token entities so param count does NOT grow with #facts — Rule 3 / measurement hygiene).
- **Reasoning (computation):** target `D = f(x, y)` where `f` is a FIXED operation (e.g. `(x+y) mod K`,
  or a fixed composition) that must be learned ONCE and applied to NOVEL `(A,B)` pairs.
- **Generalization split:** train on a subset of `(A,B)` combinations, test on HELD-OUT combinations
  (Rule 5). Passing requires having learned `f`, not memorized `D`.
- **Anti-tautology controls (Rule 6):**
  - *memory-only* (no parametric compute) → must FAIL held-out reasoning (proves the task needs computation).
  - *facts-in-context* (facts given in the prompt) → isolates how much gain is pure storage offload.
- **The comparison:** dense core (varying size) vs small-core + external memory(holding the facts), all
  trained to convergence (Rule 1), compared at equal compute (Rule 2), paired seeds (Rule 4).
- **Falsifiable RION claim:** small-core + memory matches big-dense on **held-out reasoning** at far fewer
  parameters. If true → a capability/param win that is NOT a lookup tautology. If false → memory only buys
  storage, and reasoning stays parametric (also a real, publishable answer).

## Two-track plan (from the synthesis)
- **Track A — bank the one real win:** [[Concept-Muon-Optimizer|Muon]] into the biggest pretrain you can afford; test persistence at
  100M / 500M, across widths/datasets. It's the only thing that survived contact with reality. (Scripts:
  cycle63b bake-off; integrate into pretrain_500m.py.)
- **Track B — build the instrument:** the benchmark above. Until it exists, every architecture idea is
  unfalsifiable. The benchmark outlives every individual experiment — that's the actual moat.
