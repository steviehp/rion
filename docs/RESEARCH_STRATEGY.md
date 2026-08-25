# RESEARCH_STRATEGY.md — what the whole arc actually concluded

**Thesis in one line:** the goal was never "make SGD run 5× faster." It's "stop paying SGD to memorize
things that don't need to live in the weights." Every time the detector shot down a *training-learns-to-train*
idea and kept a *what-must-live-in-the-weights* idea, it was pointing here.

This doc is the strategic synthesis sitting above the three operational docs:
`docs/COOKBOOK.md` (how to run probes), `docs/RESULTS_VALIDITY_PROTOCOL.md` (the bullshit detector),
`docs/ASSUMPTIONS.md` (the explore queue). Read this for *direction*; read those for *method*.

---

## The reframe

The arc started with a throughput dream: ~11k tok/s → "model learns how to train itself" → 50k tok/s. A
dozen experiments later, almost every speedup idea is in the graveyard. The boring reading is "training
can't be sped up." The accurate reading is sharper:

> **Most of the speedups being chased were speedups of the *wrong thing*.** They all quietly assumed
> *training is the bottleneck*. The experiments kept finding the bottleneck somewhere else.

SGD is not optimal — it's just annoyingly hard to beat, for a structural reason this notebook re-derived
many times (it's Rule 2 of the protocol in disguise): **every "skip this / train this less / adapt this
schedule" trick saves work by removing signal, and the removed signal has to come back somehow.** You can
move the cost around. You rarely delete it. That's why "make learning smarter" keeps netting to ~zero.

Note the category error baked into the original dream: "make training smarter" ≠ "make training faster."
The arc mostly tested the former and concluded things about the latter.

---

## Three categories the problem actually splits into

**1. Better Learning** — change how the weights get updated (optimizers, curricula, objectives, schedules).
*Status: mostly graveyard.* **Muon survived** (orthogonalized momentum; edge grows with width → real win at
RION's d_model). Everything else — adaptive curriculum, data selection, learning-gain prediction, update
suppression, adaptive context, capacity growth, toy-MTP, the self-improvement controller, the 67+68 merge —
died under convergence / compute-matched / anti-tautology controls. This category is *picked over*. Treat
new ideas here as guilty until proven; the prior is "it's signal-shuffling."

**2. Better Utilization** — same math, more of the GPU. Kernel fusion, FlashAttention, fused optimizers,
activation checkpointing, better dataloaders, async prefetch, sequence packing, mixed precision, CUDA
graphs. *Status: untouched in this arc, and almost certainly where the literal tok/s lives.* Nobody writes
manifestos about these and whole companies get 2–5× from them. **If the actual goal is "stop waiting on the
5070 Ti," this is the category — not Category 1.** It was never tested because it isn't glamorous, not
because it doesn't work.

**3. Stop Training So Much** — don't train faster, train *less*: externalize what doesn't need to be in the
weights. "Need 7B params" → "can a 500M core + external knowledge do the job?" *Status: the only exploratory
category that returned positive, non-artifact signal.* **This is where RION actually lives.**

These are genuinely different problems. The dream conflated all three into "go faster."

---

## The honest ledger

**Survived audit (deployable / real signal):**
- **Muon** — Category 1's lone survivor. Bank it: `--optimizer muon` into `pretrain_500m.py`, AdamW default.
- **Online editing → derived-answer propagation (cycle68)** — Category 3. Actual positive signal: editing a
  stored *premise* updates *derived* answers with zero retraining, where weight-memorized and answer-cached
  models go stale. Scoped honestly: one-shot recompute is *shallow* (cycle68c: held-out decays with depth).
- **Iteration + re-discretization (cycle67)** — Category 1/3 border. Real, but narrow: homogeneous repeated
  composition under noise. **Does not transfer** to heterogeneous chain recompute (cycle69 falsified the
  merge: plain depth beat re-discretization). Two findings, not one.

**Graveyard (killed, with the control that killed each in the protocol doc):** adaptive curriculum, data
selection, learning-gain prediction, update suppression, adaptive context, capacity growth, toy-MTP,
self-improvement controller, capability/param scoreboard v0, KV-memory "proof", the 67↔68 merge.

**The pattern in the ledger is the actual finding:** every *training-learns-to-train* bet died; every
*what-must-live-in-the-weights* bet either survived or left an open, non-artifact question. That's not proof.
It's where the chips go.

---

## The bet

Reframe the founding question:

> Not: *"How do I make SGD run 5× faster?"*
> But: **"Why am I paying SGD to memorize this at all?"**

If 80% of what the weights currently memorize can move into retrieval / editing / external structured
memory, then 11k tok/s stops being oppressive — because you're training a 500M reasoning core, not a 7B
memorizer. The throughput problem partly *dissolves* instead of getting solved. That makes the strongest
surviving exploratory thread — **`Train = Freeze` is false; knowledge can live outside the weights** — not a
side quest but the main line.

**Where to actually spend the next sessions, in priority order:**
1. **Category 3, deepen the survivor.** The editing signal is real but shallow. The open question is *what
   class of knowledge cleanly externalizes vs. what must stay parametric* — and the moat is the benchmark
   that measures it non-tautologically (storage + computation, held-out reasoning; spec in the protocol doc).
2. **Category 2, if the literal goal is speed.** Profile the real RION training step; claim the boring 2–5×.
   This is the honest answer to "I refuse to believe we can't speed up training" — you haven't *tried* the
   category where the speed actually is.
3. **Category 1: stop mining.** It's picked over. Bank Muon, run it at 125M/500M, and stop opening new
   optimizer/curriculum probes unless something forces it.

---

## Discipline (so this doc doesn't become the next dead theory)

This is a **bet placed after evidence**, not a proven worldview — the same caution that killed the merge an
hour ago applies to this synthesis. The only things with receipts are Muon and the (shallow) editing signal.
The three-category frame is a *map*, not a result. When a Category-3 idea gets exciting, it goes through the
exact protocol that buried everything in the graveyard: convergence, compute-matched, pre-declared
denominator, paired seeds, held-out, anti-tautology, pre-registration, boring-explanation-first. The method
is the asset. The directions are just where the method has been pointing.
