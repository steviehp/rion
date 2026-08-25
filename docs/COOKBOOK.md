# COOKBOOK.md — ship probes, not theories 🍳

The philosophy is done. The detector is built. Time to feed it.

**Rule of the kitchen:** a probe is a *1-day* experiment that ends in **KILL or KEEP**, run through
`docs/logs/RESULTS_VALIDITY_PROTOCOL.md`. No month-long programs. No new ASSUMPTIONS.md pages until a
probe earns them. Theories are cheap now; *surprise* is the scarce resource.

> Build the cheapest experiment that could change your belief, gradient-check the instrument, run it to
> convergence, state the boring explanation first, then KILL or KEEP. Repeat.

---

## The three layers (the lab notebook is literally these directories)

```
ASSUMPTION  ──probe──▶  DETECTOR-APPROVED  ──▶  ASSET
 (attack)               (passes protocol)       (deployable)
```

- **Assets** — things that survived contact with reality. Deployable.
  - `Muon` (`cycles/cycle63b_muon_bakeoff.py`) — +0.83–2.46% vs AdamW, edge grows with width. The survivor.
- **Detectors** — things that prevent self-deception. Underrated; most labs never build this layer.
  - `docs/logs/RESULTS_VALIDITY_PROTOCOL.md` — 8 rules, each bought with a specific failed experiment.
- **Assumptions** — things the field treats as obvious. Where breakthroughs come from.
  - `docs/ASSUMPTIONS.md` — one trunk ("intelligence must be compressed into static weights"), four branches.

Ideas only graduate **upward**, and only through the detector. Nothing skips a layer.

---

## The trunk has two sides — and only ONE has been explored

```
            "Intelligence must be compressed into static weights"
                    /                              \
            KNOWLEDGE side                    COMPUTATION side
       (where it lives / storage)         (iterations / think longer)
       crowded with survivors             ← ONE expedition so far (Probe B)
```

Do **not** build a worldview on one branch. Research gets interesting when two *independent* branches
point at the same conclusion. Keep at least one live probe on each side.

---

## Week 1 — the cheap probes (rapid fire)

### Probe A — Online Editing  ·  attacks `Train = Freeze`  ·  STATUS: ✅ RUN — KEEP (scoped)
**Result (`cycles/cycle68_online_editing.py`, gradcheck PASS):** state one fact (a count), tell nobody the
derived tax, query the derived quantity, zero retraining. **C** fact-store+rule → NEW 1.000 / OLD 0.000
(propagates, old dies); **B** answer-cache → 0.000 / 1.000 (stale); **S** static-weights fine-tuned on the
new count → 0.000 / 0.633 (ripple-edit failure). No-fact control = 0.100 = chance → non-tautological.
*Honest:* dropped my collateral-damage prediction (got 0.000); C propagating is partly by-construction —
the content is the contrast with B/S (= how real LMs store derived facts). Scope: 1-hop, single rule/seed.
**v1 RUN — multi-hop ripple (`cycle68b`, gradcheck PASS):** edit count, query `total` 2 hops down. Cr
recompute-from-root 1.000/0.000; **Cc fact-store that *caches the intermediate* 0.000/1.000 (stale!)**; B
& S stale; no-fact = chance. **Finding: the magic is RECOMPUTE-FROM-ROOT, not "store facts" — a cache of an
intermediate is as stale as a dumb cache.** Cross-branch symmetry w/ cycle67: cache-intermediate ==
continuous-latent == carry drift → fail; recompute == re-discretize → survive. *Scope:* single-var chain,
composition still memorizable → not yet deep reasoning. **v2 deep smoke (`cycle68c`):** held-out decays
0.99→0.65 with depth → one-shot recompute is real but SHALLOW (erodes toward memorization). **MERGE TEST
(`cycle69`) — FALSIFIED:** does cycle67 iteration+re-discretization lift that ceiling? Param-matched A/B/C,
held-out depth4 A 0.620, C(iter) 0.723, **B(plain deep) 0.770** → C<B, the ceiling is lifted by DEPTH not
re-discretization. The depth-control (B) prevented a false positive. 67 and 68 stay TWO findings, not one.

(original spec below)
### Probe A — Online Editing (original spec)  ·  attacks `Train = Freeze`
**Question:** can the model learn a new fact *after* training and use it in **reasoning** (not lookup)?

```
Train:  "the moon of planet X is blue"   → Q: color? → blue
Edit :  "...is now red"                  → Q: color? → red
Reason: "X's flag matches its moon"      → Q: flag color? → red   ← THE benchmark
```

**Design:** rule `D = f(x,y)` learned once + held-out (x,y) split (R5). At test time, zero gradient steps,
inject `A→x` into memory; query something needing it *via the rule* (downstream reasoning, R6 — not raw
recall). Then edit `A→x'`; the answer must flip and the stale one must die.
**Controls (R6):** (a) no-fact-in-memory must FAIL (capability came from the injection, not priors);
(b) raw-recall excluded as the metric; (c) post-edit, old answer must drop (real edit, not accumulation);
(d) dense baseline gets the fact only via fine-tuning → measure its collateral damage.
**KEEP if:** memory-native scores high on post-edit *reasoning* with zero weight updates; dense scores
~chance or damages itself. **KILL if:** memory only buys raw recall, not reasoning.
Full spec: `docs/ASSUMPTIONS.md` → "The killer-question probe".

### Probe B — Variable Compute  ·  attacks `Inference = Fixed Compute`  ·  STATUS: ✅ RUN — KEEP (scoped)
**Question (as tested):** does a learned per-step operator *compose* to specified depths, and what governs
robustness? **NOT tested (framing bait, caught):** adaptive compute — N was always handed in = the
ground-truth hop count, so the model never *chose* to think longer. "Smarter by thinking longer" remains
unproven; that needs a halting/ponder mechanism. Next-probe material.
**Result (2026-06-15, `cycles/cycle67_iterative_compute.py`, gradcheck PASS @ 4.9e-6):** a weight-shared
cell trained on k≤6 compositions runs correctly to k=14 — past training depth, zero new params; the
non-composable shuffle-control sits at chance. **The axis exists and is non-trivial.**
**v1+v2 KILL-TEST — RUN (`cycles/cycle67b_iterative_compute_noise.py`, gradcheck PASS):** made the step
lossy (per-step noise). With a softmax re-discretization between steps, robust even at σ=3.0 (no
compounding). Remove the bottleneck (continuous latent), and at σ=0.4 deep-k 0.866 vs shallow-k 0.956 — a
depth-dependent gap = **error compounding, boundary located.** Paired-seed verified (R4): gap 0.106±0.020
@σ=0.4 (5.3×std), 0.122±0.009 @σ=0.6 (13.8×std), monotone — signal, not seed-noise.
**MECHANISM (the real result):** *iteration extends computation past training depth for free only if each
step re-projects to a clean state manifold — the error-correction lives in the discretization, not the
iteration.* RION rule: looped inference adds robust depth **iff** there's a re-discretization between
passes (discrete tokens / quantized memory read); continuous-latent looping accumulates error.

---

## Week 2 — build the scoreboard (the moat)

Not capability/param. Not loss. An instrument that evaluates **Storage · Editing · Reasoning ·
Generalization** *without* collapsing into "a dictionary wins." Spec already drafted as **Track B** in
`RESULTS_VALIDITY_PROTOCOL.md` (storage+computation, held-out reasoning, anti-tautology controls).

Why it's the moat (the one non-obvious bet worth taking seriously): *World A* — you invent online editing,
copied in 6 months. *World B* — you invent the **benchmark that proves** online editing works; every future
paper has to pass through it. Benchmarks outlive architectures. Build the instrument, own the question.

---

## Week 3+ — bank the asset

Wire **Muon** into `pretrain_500m.py` behind `--optimizer muon` (AdamW stays default), launch a real 125M
run, confirm the edge holds at scale. **Deliberately last:** Muon isn't going anywhere — it's already the
survivor. The uncertainty (and the surprise) lives in the probes, so spend scarce attention there first.

---

## The loop, every time (don't skip a gate)

1. **Convergence** — train until the metric stops moving.
2. **Compute-matched** — compare at equal FLOPs, never equal steps.
3. **Pre-declared denominator** — decide what you divide by *before* running.
4. **Paired seeds** — effect size must exceed its own variance.
5. **Held-out, same-distribution** — eval on unseen data from the same distribution.
6. **Anti-tautology** — a control that removes the mechanism must break performance.
7. **Pre-register** — a post-hoc reinterpretation of a miss is a miss.
8. **Boring explanation first** — name the dullest cause (overhead, undertraining, noise, leakage) and
   rule it out before claiming anything.

If a result can't pass 1–8, it is not a result. (Probe B's v0 died at the gradient check; v1 is built to
die at #8 if error accumulates. That's the point.)
