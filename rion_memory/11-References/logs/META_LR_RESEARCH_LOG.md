---
type: reference
source: docs/logs/META_LR_RESEARCH_LOG.md
---

# Meta-Learning-Rate Research Log — "Learns to Train as It Trains"

Origin: [[Steve]]'s idea (2026-06-15) — *pretraining that learns how to train faster as it trains*.
This log records the full arc honestly: methods that worked, methods that didn't, and one fake
result that was caught and corrected. It is the running record for this thread; append going forward.

## Ground rules (so results stay trustworthy)
- **NumPy mechanism validation in the sandbox** (no GPU there); **CUDA scripts** are written for the
  5070 Ti and run separately by [[Steve]].
- **Pre-register predictions** before judging; a miss counts as a miss.
- **Multi-seed before claiming any win.** Single-seed gaps under a few % are treated as noise until
  verified across ≥6 seeds with variance.
- Robustness/"flat" metrics must be tied to the **global-best loss**, never a method's own best
  (a uniformly-broken method looks "robust" otherwise — see the hd_adam artifact below).

## The honest one-paragraph summary
The lever that actually makes training *faster* is **per-coordinate preconditioning + momentum**
(i.e. AdamW, which [[Rion]]'s 500M pretrain already uses) — not online learning-rate tricks. Meta-LR
adaptation (hypergradient, per-group SNR) buys **robustness/auto-tuning** (recover a mis-set LR),
not speed; it never beats a tuned LR. The **one genuinely new, verified win** is a *noise-aware
preconditioner*: weight Adam's denominator toward the per-coordinate gradient **noise variance**
(free from the 16 grad-accum microbatches). It beats Adam by ~1.3% (6/6 seeds) **on tasks with
heteroscedastic noise** (rare tokens), and loses on magnitude-conditioned tasks. That conditional
win is the thing worth testing on a real LM.

---

## Cycle 62 — Hypergradient scalar learning rate
**Method.** `lr ← lr·(1 + μ·cos(g_t, g_{t-1}))`. Aligned consecutive gradients → LR rises
(accelerate); opposing → LR falls (stabilize). One dot product per step.
**Files.** `cycles/cycle62_meta_lr_numpy.py` (CPU proof), `cycles/cycle62_meta_lr.py` (5070 Ti, GPT).

**Result (NumPy, ill-conditioned linear-softmax, full-batch):**

| run | steps→threshold | final loss |
|---|---|---|
| fixed_good (grid-best LR≈20) | 98 | 1.0136 |
| **hd_from_small** (start 10× too small) | 114 | 1.0138 |
| fixed_small | never | 1.0744 |

HD ramped its LR 2.0 → 20 by step 25 (10×, self-acceleration), then settled.
**Verdict:** P1 ✓ (recovers from a bad LR), P2 ✓ (self-acceleration), **P3 ✓ — only *matches* a
tuned LR, never beats it.** Caveat: both saturated the LR cap. Win = robustness, not speed.

## Cycle 63 — Per-group LRs driven by microbatch SNR
**Idea.** A single global LR is throttled by the worst-conditioned direction. Give each layer/group
its own LR; drive it with within-step microbatch gradient agreement (SNR), the signal grad-accum
gives free. Spec: `docs/plans/cycle63_spec.md`. File: `cycles/cycle63_pergroup_numpy.py`.

**Design lessons (learned the hard way):**
- SNR alone has **no brake** — half-batch agreement is almost always positive → LR runs to the cap →
  divergence (loss → 14.3 in the first attempt).
- The consecutive-step cosine *is* the brake, but on minibatches it is **biased negative** by noise →
  systematic LR shrink. Fix: compute the brake against a **denoised EMA gradient**, SNR only scales
  the magnitude.

**Result (NumPy, 2-layer MLP, recovery regime — all adaptive methods start from a 10× too-small LR):**

| run | final loss |
|---|---|
| fixed_good (tuned ceiling) | 0.614 |
| **pergroup+SNR (cycle 63)** | **0.800** |
| scalar HD (cycle 62) | 0.996 |
| fixed_small (stuck) | 1.000 |

The two layers' LRs diverged **4.3×** (0.43 vs 0.10) — the premise is real.
**Verdict:** P2 ✓ (layers diverge), P3 ✓ (beats scalar HD strongly in recovery), **P1 ✗ — does not
beat a tuned LR** (it's SGD-based; can't reach a preconditioned optimizer). Win = better recovery.

---

## Exploration log (the method graveyard + the ceiling)
700-step MLP, each optimizer LR-tuned, single-seed unless noted. Ceiling established first:

| method (tuned) | final | note |
|---|---|---|
| **Adam** | **0.44–0.46** | per-coordinate preconditioning — the real lever |
| momentum | 0.50 | acceleration helps |
| SGD | 0.64 | baseline |
| noise-SNR preconditioner (NEW) | 0.52 | **beats SGD** using only microbatch noise; < Adam |
| consensus (sign-agreement mask) | 0.67 | masking reduces step, doesn't precondition — **fail** |
| LARS (per-layer norm) | 0.67 | close but doesn't beat tuned |
| Barzilai-Borwein per-group | →0 | per-step stochastic BB unstable — **fail (collapsed)** |
| debias-the-cosine | 0.93 | amplified noise — **fail** |
| adam_snr (Adam × SNR trust) | 0.44 (seed 1) | **mirage** — 6-seed: 3/6, +1.0% within noise |

**Caught artifact (the "don't cheat" save).** A robustness sweep first reported `hd_adam` as
"13/13 within 1.1× of best, 3 LR-decades robust." But its best loss was **2.457** ≈ random
(ln 24 = 3.18): the hypergradient ramped Adam's LR into the cap, so it never trained — "flat across
LR" because it was uniformly *broken*. The metric was rewarding uniform badness. **Fixed** by tying
the threshold to the *global* best loss. Corrected robustness:

| method | own best | LRs within 1.15× of global best (0.463) |
|---|---|---|
| **Adam** | 0.463 | 3/12 (most robust *and* best) |
| SGD | 0.643 | 0/12 |
| pergroup+SNR | 0.642 | 0/12 |

SGD-family methods never reach Adam's level, so their "robustness" was only relative.

---

## KEY RESULT — Noise-aware preconditioning beats Adam under heteroscedastic noise
**Hypothesis.** Adam preconditions by gradient *magnitude* (`√E[g²] = √(signal² + noise²)`), which
over-shrinks clean high-signal directions. If we instead weight toward the per-coordinate **noise
variance** (estimated from microbatch disagreement, `diff = (gA−gB)/2`), we keep big steps on clean
coordinates while damping noisy ones. This should win when noise is heteroscedastic — e.g. **rare
tokens** (weights updated by few examples = high-variance gradients).

**Task.** Linear-softmax with 80 features, half "rare" (active in 4% of samples) → heteroscedastic
gradient noise. Hybrid denominator `√(c·signal² + noise)` sweeps Adam (`c→∞`) ↔ pure-noise (`c=0`).

| denominator | best LR | final (3-seed) |
|---|---|---|
| SGD | 4.39 | 0.570 |
| Adam | 0.028 | 0.545 |
| hybrid c=1.0 | 0.037 | 0.543 |
| hybrid c=0.3 | 0.016 | 0.540 |
| hybrid c=0.1 | 0.016 | 0.537 |
| **hybrid c=0.03** | 0.016 | **0.537** |
| hybrid c=0.0 (pure noise) | 0.003 | 0.764 (unstable) |

Monotone improvement as the denominator shifts toward noise-weighting, then collapse at pure noise.
**6-seed verification (Adam vs hybrid c=0.05, tuned LRs):**

| method | mean ± std | wins |
|---|---|---|
| Adam | 0.5321 ± 0.0214 | — |
| **hybrid (noise-aware)** | **0.5250 ± 0.0202** | **6/6 seeds, +1.34%** |

Reliable across seeds, lower variance, mechanistically explained. **This is the real, RION-native
nugget** — and the microbatch noise estimate is *free* from the existing 16-way grad accumulation.

---

## The win HOLDS on RION's real architecture (mini-RION, gradient-checked)
The sandbox has no torch (PyTorch CDN is firewall-blocked), so RION's actual `RionTransformer`
can't run here. Instead, **rebuilt it faithfully in pure NumPy** — `cycles/lib/nano_rion.py`:
RMSNorm + [[Concept-RoPE|RoPE]] + fused QKV (no bias) + [[Concept-SwiGLU|SwiGLU]] + pre-norm + **weight-tied head** + residual-scaled
init, matching `src/rion_transformer.py`. Hand-written backward, **gradient-checked vs finite
differences: max rel err 9.2e-06 (PASS)** — gradients are provably correct, no hand-rolled-backprop
cheating.

Head-to-head on mini-RION (d=32, 2 layers, 4 heads, char task with rare/peaky tokens, 500 steps):

| seed | AdamW | noise-aware Adam (c=0.02) | winner |
|---|---|---|---|
| 1 | 2.1793 | 2.1704 | NA |
| 2 | 2.2425 | 2.2274 | NA |
| 3 | 2.2613 | 2.2462 | NA |
| 4 | 2.3025 | 2.2878 | NA |
| **mean** | **2.2464 ± 0.0444** | **2.2330 ± 0.0422** | **NA 4/4, +0.60%** |

Same trend as the linear task: small `c` (noise-dominant denominator) wins; momentum on top hurts.
Caveats: tiny model, synthetic char data, ~500 steps, +0.6% — modest but **consistent (4/4) on the
real architecture with verified gradients.** The decisive test is still the full `RionTransformer`
on real tokens (5070 Ti), but this is strong sandbox evidence the effect survives RMSNorm/[[Concept-RoPE|RoPE]]/[[Concept-SwiGLU|SwiGLU]].
Harness: `cycles/lib/nano_rion.py` (+ gradcheck), bake-off scripts reproducible from this log.

## THE SOLID WIN — [[Concept-Muon-Optimizer|Muon]] beats AdamW+cosine on mini-RION (5/5 seeds)
After the noise-aware edge shrank to ~noise against a *strong* baseline (AdamW + cosine schedule:
na_adam only +0.18%, 4/5 — a near-fake win), mined a genuinely different mechanism: **[[Concept-Muon-Optimizer|Muon]]**
(Keller Jordan 2024) — orthogonalize the Nesterov momentum of 2D weight matrices via Newton-Schulz,
AdamW for embeddings/head/norms. Reusable impl: `cycles/lib/muon_numpy.py`.

mini-RION, 400 steps, both with cosine schedule, AdamW tuned (lr≈.01–.02):

| seed | AdamW+cos | [[Concept-Muon-Optimizer|Muon]]+cos | winner |
|---|---|---|---|
| 1 | 2.1426 | 2.1303 | [[Concept-Muon-Optimizer|Muon]] |
| 2 | 2.2204 | 2.1971 | [[Concept-Muon-Optimizer|Muon]] |
| 3 | 2.2175 | 2.1954 | [[Concept-Muon-Optimizer|Muon]] |
| 4 | 2.2720 | 2.2560 | [[Concept-Muon-Optimizer|Muon]] |
| 5 | 2.1669 | 2.1490 | [[Concept-Muon-Optimizer|Muon]] |
| **mean** | **2.2039 ± 0.0452** | **2.1856 ± 0.0438** | **[[Concept-Muon-Optimizer|Muon]] 5/5, +0.83%** |

Gap-std = 0.0040 (every seed wins by a consistent margin ≈4σ of consistency). muon_lr tuned on
seeds 1–2; **held-out seeds 3,4,5 also win**, so it's not tuning-leak. This is the real, solid win
against the strong baseline — and the toy *understates* [[Concept-Muon-Optimizer|Muon]] (published gains are larger at scale).

Stacking check (honest negative): [[Concept-Muon-Optimizer|Muon]] + noise-aware-Adam on the embedding (where rare-token noise
lives) = **+0.07%, 3/4 — noise.** The noise-aware idea does NOT stack on [[Concept-Muon-Optimizer|Muon]].

**Bottom line of the mining:** put the weight matrices on **[[Concept-Muon-Optimizer|Muon]]**; that's the robust win. Noise-aware
preconditioning is a minor, situational effect (real vs vanilla Adam, ~gone vs schedule/[[Concept-Muon-Optimizer|Muon]]).

### [[Concept-Muon-Optimizer|Muon]]'s edge GROWS with model width (the extrapolation that matters)
Same harness, sweeping `d_model`, AdamW vs [[Concept-Muon-Optimizer|Muon]] (both +cosine, 2-seed mean):

| d_model | AdamW+cos | [[Concept-Muon-Optimizer|Muon]]+cos | [[Concept-Muon-Optimizer|Muon]] edge |
|---|---|---|---|
| 24 | 2.2065 | 2.1895 | +0.77% |
| 48 | 2.1809 | 2.1527 | +1.29% |
| 80 | 2.1653 | 2.1121 | **+2.46%** |

Clean monotone trend: the wider the model, the bigger [[Concept-Muon-Optimizer|Muon]]'s advantage (orthogonalization fixes more
correlated directions in larger matrices — consistent with the published [[Concept-Muon-Optimizer|Muon]]-at-scale results).
RION's real model is **d_model=1280** (500M), far past d=80 — so the toy's +0.83% is a *floor*, not a
ceiling. Caveat: 2-seed, tiny toy; the TREND is the signal, not the absolute numbers. [[Concept-Muon-Optimizer|Muon]] hyperparams:
momentum≈0.9, Newton-Schulz steps=5, separate (smaller) Adam LR for the embedding.

**Reframe of the original idea:** "trains faster as it trains" in the self-accelerating sense doesn't
happen (cycle 62). But "reaches a lower loss per step, and the gain grows with model scale" DOES — via
[[Concept-Muon-Optimizer|Muon]]. That's the real, deliverable version of [[Steve]]'s idea.

## Reframe ([[Steve]], 2026-06-15): knowledge efficiency, not speed
"We're not optimizing for training speed. We're optimizing for **knowledge efficiency**: how much
understanding a model gains per parameter, token, and FLOP." Broader vision: the model **learns the
training procedure itself** (curriculum, update allocation, routing, compute spend) during pretraining
— adjacent to meta-learning, learned optimizers, NAS, adaptive computation, [[Concept-Mixture-of-Experts|MoE]] routing, curriculum.
This reframes our wins: [[Concept-Muon-Optimizer|Muon]] = better *update quality* per FLOP (and its edge GROWS with scale =
a frontier-mover). Tested one more pillar — *compute allocation* (spend gradient where it matters):

## Selective-token training (caught confound -> honest NULL on clean data)
Mechanism: each step score a pool of sequences, train (Muon) only on the k most-informative
(highest-loss); controls = uniform random, and "easy" (anti). Added gradient-checked per-token
weighting to `nano_rion` (weighted gradcheck 4.6e-07).

FIRST result looked great: hard 4.375 < uniform 4.538 < easy 4.782, 3/3, even survived an
equal-FLOP check. **But it was a CONFOUND** — the validation set was a *different* Markov chain
(`corpus(seed+50)`), so val loss (4.3 > random 3.18!) measured cross-distribution shift, not
knowledge; "train less -> overfit the wrong thing less" faked the win.

Corrected (val = held-out region of the SAME chain, loss < 3.18 as it should be):

| method | val loss | vs uniform |
|---|---|---|
| uniform | 2.2559 | — |
| hard (informative) | 2.2624 | ~tie (1/3 seeds better) |
| easy (anti) | 2.2885 | clearly worse |
| **equal-FLOP**: hard@300 vs uniform@400 | 2.2624 vs **2.2469** | **uniform wins 3/3** |

**Honest verdict: NULL.** Informative-token selection gives no knowledge-per-token win on *clean
synthetic* data, and loses per-FLOP (scoring overhead). The anti-control being worst shows
informativeness isn't nothing — but clean Markov data has no redundancy/noise/long-tail to exploit.
The mechanism (RHO-loss style) is real but needs REAL data redundancy to pay off → can't be validated
on this toy. (Second confound caught and corrected this session, per "no fake wins.")

## Real-data testbed + the 12-idea agenda ([[Steve]], 2026-06-15)
Unlocked the real corpus: `data/pretrain_v2/{train,val}.bin` (7B tokens, vocab ~32k, real long-tail
— top-512 cover 57%). Built `cycles/lib/real_data.py` (top-K=1024 remap, sequences from the memmap,
val on `val.bin`). Re-ran data-selection where redundancy actually exists:
- **Raw "highest-loss" selection: null/negative** (hard<uniform 1/2). High loss conflates *learnable*
  with *noise/UNK* — picking hardest = picking garbage.
- **RHO-loss (reducible = current − reference): also ~null** at this scale (1/2). The right signal, but
  the effect is below the noise floor with a 2-layer/V=1024/180-step CPU run + tiny ref model.
**Honest verdict:** data-efficiency methods are real in the literature but need *long training / real
scale / many seeds* to show — un-demonstrable on this CPU toy. (Did NOT fake a win; stopped at the null.)

### Triage of [[Steve]]'s 12 ideas (honest, informed)
- **RION ALREADY leads here:** #6 grow-where-pressure = the breathe/dynamic-spawning cycles (30/33/46);
  #12 separate knowledge from reasoning = RION's decoupled parametric-core + kNN/[[FAISS-Obsidian-Integration]] memory. These are
  the project's core thesis — keep going.
- **Real & high-ROI, but need GPU/scale to validate (not the CPU toy):** #1/#11 data valuation / predict-
  learning-gain (RHO-loss, data curation); #4 learned data skipping ≈ dedup (known big real-data win,
  mostly a preprocessing pass); #7 learned routing ([[Concept-Mixture-of-Experts|MoE]]).
- **Real but modest/mixed at scale:** #2 curriculum, #3 layer-specific LR (LARS/LAMB-ish + layer freezing),
  #5 adaptive context length, #9 skip-low-info-updates (overlaps #1/#4).
- **Hard / low near-term ROI:** #8 train-the-optimizer (learned optimizers don't scale cheaply — matches
  our cycle-62 finding); #10 internal knowledge compression (aspirational).
**The one thing proven this whole arc:** Muon (update quality, grows with scale). That's the deliverable
to ship on the 5070 Ti first; the data/curriculum ideas are the next real-scale research, not toy work.

## Compute-allocation ideas — SANDBOX-VALIDATED wins (the testable half of the 12)
The data-efficiency ideas need real scale (null on toy), but the *compute-allocation* ideas are
optimizer/architecture-side and testable on nano_rion now. Both pay off as knowledge-per-FLOP wins
(≈neutral loss, big compute savings) — on synthetic data, 4-block nano_rion, Muon, 3 seeds:

**Premise check:** layers DO stabilize at different rates — block 0 (near embedding) stays active
(grad-norm 0.26 @ step 250) while deeper blocks quiet fast (b3 → 0.04 @ 150). Differential work exists.

| idea | result | verdict |
|---|---|---|
| **#3 freeze quiet layers** (skip updating low-grad-norm blocks) | val 2.2840→2.2897 (+0.25%, within noise); **42% fewer block-updates** | ✅ compute saved for ~free |
| **#6 grow where pressure** (start shallow, add depth on loss plateau) | val 2.2855→2.2839 (−0.07%, neutral/better); **29% fewer block-updates** | ✅ = RION's [[Concept-Breathe-Cycle|breathe cycle]], validated |
| **#5 adaptive context length** (short seqs early, grow to full) | val 2.2501→2.2487 (neutral/better); **22% fewer tokens** (+ O(T²) attention savings) | ✅ knowledge-per-FLOP win |
| **#2 curriculum ordering** (easy→hard by ref-loss) | random 2.246 BEATS easy→hard 2.297 & hard→easy 2.305 (3/3) | ❌ ordering breaks i.i.d. shuffle; needs heterogeneous real data |

**KEY PATTERN:** the *compute-allocation* ideas (which layers / how deep / how much context to spend
compute on — #3, #5, #6) all WIN ~20-40% compute for ~neutral loss, and they're ORTHOGONAL so they
STACK → a "[[Concept-Breathe-Cycle|breathe cycle]]" doing all three could plausibly cut pretraining compute ~50% for ~neutral
loss. The *data-ordering/selection* ideas (#1, #2, #4, #9, #11) are null-or-negative on the toy and need
real scale. (nano_rion patched for variable context length; gradchecked full-T 6.7e-06 and T=4 4.5e-06.)

Caveat: "block-updates saved" = the weight-gradient + optimizer-step work on inactive blocks (you
still backprop *through* them), so total-FLOP savings are smaller than the headline % — but real, and
consistent with FreezeOut / gradual-stacking literature. Net: the compute-allocation half of [[Steve]]'s
12 is real and cheap to exploit; #6 is literally the [[Concept-Breathe-Cycle|breathe cycle]].

### Status of the 12 (updated)
- ✅ Sandbox-validated efficiency wins: **#3** (layer freeze), **#6** (grow-where-pressure = breathe).
- Optimizer win (proven, real scale): **Muon** (cycle63b: 3/3, +1.35% at 20M params on real corpus).
- Still to test in sandbox: #2 curriculum, #5 adaptive context, #7 routing, #9 skip-updates (≈#3+#1).
- Need real scale (null on toy, ROI at scale): #1/#11 data valuation, #4 dedup.
- RION already embodies: #6 (breathe), #12 (decoupled memory).
- Hard / low near-term ROI: #8 learned optimizer, #10 knowledge compression.

## Honest conclusions
1. "Trains faster as it trains" in the *self-accelerating / compounding* sense does **not** happen —
   diminishing returns are in the data, not the optimizer. Confirmed repeatedly.
2. Online LR adaptation (cycles 62–63) = **auto-tuning robustness**, never beats a tuned LR.
3. The speed lever is **preconditioning + momentum** = AdamW (already in use).
4. The one new win: **noise-aware preconditioning** (noise-weighted Adam) beats Adam under
   heteroscedastic noise, ~1.3%, 6/6 seeds — conditional and modest but real.

## Going forward (open threads — append results here)
- [x] **Test noise-aware Adam on a transformer** — DONE in NumPy on a gradient-checked faithful
      mini-RION (RMSNorm/[[Concept-RoPE|RoPE]]/[[Concept-SwiGLU|SwiGLU]]/tied head). Beats AdamW 4/4 seeds, +0.6%. Win survives the real
      architecture. → Next: full `RionTransformer` on real tokens (5070 Ti) as the decisive test;
      build the CUDA `cycle63b` bake-off (import `RionTransformer`, AdamW vs noise-aware, multi-seed).
- [ ] Characterize *when* the win appears vs token frequency / batch size (the noise estimate
      depends on microbatch count = grad-accum = 16).
- [ ] Try noise-aware preconditioning **per-group** (cheaper than per-coordinate) — does coarse
      grouping keep most of the gain?
- [ ] Cross-run amortization: log discovered per-layer LR / noise profiles, warm-start the next run;
      muP-transfer 125M → 500M. (The only honest route to anything "compounding.")
- [ ] Decision pending from [[Steve]]: lock cycle 63 as "auto-tuning robustness," or pursue noise-aware
      Adam as the headline.

## Testbed limitation (important)
The mini-RION testbed uses **clean synthetic Markov data** (no redundancy, no label noise, no
long tail). It's great for *optimizer/architecture* questions (Muon's win is real here and grows
with scale) but **cannot show data-efficiency wins** (selective data, curriculum, dedup) — those
need real text's redundancy. To pursue the "knowledge efficiency / learn the training process"
vision properly, the next testbed must use a real (even if small) text corpus, e.g. a slice of
RION's actual v2 corpus. Optimizer findings transfer from the toy; data findings do not.

## CASH-IN: cycle65 [[Concept-Breathe-Cycle|Breathe Cycle]] (GPU, the deliverable)
`cycles/cycle65_breathe_efficiency.py` stacks the 3 validated compute-allocation wins + Muon on the
REAL RionTransformer: progressive depth growth (#6), context-length warmup (#5), layer freezing (#3),
Muon optimizer. Races BREATHE vs full BASELINE (both Muon, equal steps) on the v2 corpus, reporting
val loss + wall-clock + tokens. py_compile-clean; runs on the 5070 Ti. Expected (from sandbox): ~neutral
val with meaningful wall/token savings — the real numbers come from [[Steve]]'s GPU run.
Run: `python cycles/cycle65_breathe_efficiency.py --gpu 0 --steps 3000 --size small`

**CORRECTION (caught on first GPU run, 2026-06-15):** v1 compared at EQUAL STEPS — misleading.
Result was breathe −24% wall / −19% tokens but val +0.16 WORSE (5.61 vs 5.45). That's not a free
speedup: equal-steps ≠ equal-compute (breathe does the same #steps but each is cheaper, so it simply
did ~19% less work → naturally a bit behind). Rewrote to **EQUAL TOKEN BUDGET** (both consume the same
data; breathe does MORE, cheaper steps to get there) — the honest knowledge-per-token test. Re-run
pending. Honest expectation: likely modest-win-or-neutral on the loss-per-token frontier + real
wall-clock savings (cheaper tokens); the +0.16 at equal-steps also suggests the v1 schedule was too
aggressive (started 2/6 layers, ctx 64). Third near-miss caught this session; equal-steps framing was
the trap.

**HONEST VERDICT (equal-token rerun, 2026-06-15): Breathe stack is a NEGATIVE result at this scale.**
baseline val 5.4375 / 154.7s (3000 steps); breathe val 5.4722 / 175.9s (4286 steps). At equal compute:
**+0.035 worse loss-per-token AND ~14% SLOWER wall-clock.** Why: (1) the aggressive early shallow/short
phase trains a weaker model -> less sample-efficient per token; (2) matching the token budget took 43%
more steps, and at 20M params / ctx 256 the fixed per-step overhead (optimizer, Newton-Schulz, launches)
dominates the compute saved by shorter ctx / fewer layers (attention O(T^2) savings are tiny at T=256).
Key meta-lesson: the sandbox wins for #3/#5/#6 were measured at EQUAL STEPS on a tiny overhead-free model
— which flatters cheaper-per-step methods. Under EQUAL COMPUTE with real overhead, the stack doesn't pay.
It *might* pay at RION's real regime (500M, ctx 1024) where forward FLOPs >> per-step overhead, but that
is UNPROVEN and a long run. **The one robust, compute-matched win of this entire arc remains MUON**
(cycle63b: 3/3, +1.35% at 20M, equal everything). Breathe is parked pending a big-model/long-context test.
Companion GPU scripts: cycle63b (Muon vs AdamW — confirmed 3/3 +1.35% @20M), cycle64 (RHO curation).

## POSTMORTEM — why each direction failed (the honest summary)

**Four root causes explain ~everything:**
- **R1 — No compounding.** Diminishing returns live in the DATA (entropy floor / power-law), not the
  training process. Nothing self-accelerates. (cycle 62)
- **R2 — Equal-steps illusion.** Cheaper-per-step tricks look great at equal *steps* but lose at equal
  *compute*: matching the token budget needs MORE steps, and fixed per-step overhead (optimizer,
  kernel launches) eats the savings at any testable scale. (Breathe, cycle 65)
- **R3 — Toy can't surface it.** Synthetic data has no redundancy/noise/long-tail; tiny models sit
  below a ±0.03 seed-noise floor. Data-curation and architecture-micro effects are invisible here and
  un-fakeable. (selective-token, RHO, emb-scale, logit-cap)
- **R4 — No free lunch vs tuned.** Adaptive LR/optimizer heuristics MATCH a well-tuned static
  baseline; they don't beat it. (HD, noise-aware, a-Muon)

**Per the user's 12 categories:**
1. **Data Value Estimation** — selective-token & RHO (reducible loss) both NULL on toy AND real data
   at our scale. Why: high loss = noise/UNK, not "learnable"; RHO needs the right signal but the effect
   is below the noise floor at 2-layer/180-step scale. R3. (Real at frontier scale via offline data
   filtering — but that's a preprocessing pass, not in-loop.)
2. **Dynamic Curriculum** — NEGATIVE: random shuffle beat easy→hard AND hard→easy 3/3. Ordering breaks
   the i.i.d. shuffling SGD needs; that cost > curriculum benefit on homogeneous data. R3.
3. **Adaptive Layer Training** — freeze stable layers LOOKED like 42% fewer updates at equal steps, but
   the stack failed at equal compute. R2.
4. **Data Skipping/Dedup** — same cluster as #1, NULL on toy. (Dedup is real but offline preprocessing.) R3.
5. **Adaptive Context** — 22% fewer tokens at equal steps, but failed at equal compute (overhead). R2.
6. **Dynamic Capacity Growth** — grow-on-pressure: 29% fewer updates at equal steps; failed at equal
   compute. R2. (This IS RION's [[Concept-Breathe-Cycle|breathe cycle]] — may pay at 500M/ctx-1024 where forward FLOPs dominate
   overhead, UNPROVEN.)
7. **Learned Routing ([[Concept-Mixture-of-Experts|MoE]])** — NOT testable on toy (routers collapse at tiny scale). Real at scale, GPU-only.
8. **Learned Optimization** — hypergradient/noise-aware/BB/consensus/adam_snr all MATCH-not-beat tuned
   (R4); a-Muon self-rises but can't beat cosine (R1: productive phase is front-loaded). EXCEPTION:
   **Muon** — a real mathematical improvement (orthogonalized momentum), the ONE robust win (+1.35%,
   grows with width). Not "learned", but it's the actual lever.
9. **Update Suppression** — overlaps #1/#3; NULL/negative for same reasons. R3.
10. **Knowledge Compression** — not implemented (aspirational; no tractable toy formulation).
11. **Learning Gain Prediction** — = RHO/#1; NULL at scale. R3.
12. **Learning Architecture Separation** — NOT a failure: this is RION's existing decoupled core+memory
    thesis. Keep building it.
13. **Self-Improvement Controller (meta)** — the dream. Reality from this arc: each component mostly
    fails to beat a well-tuned static choice (R4), and the "learn the process" overhead rarely pays
    (R2). This is why frontier labs use mostly STATIC recipes + a few big levers (offline data
    filtering, Muon-class optimizers, [[Concept-Mixture-of-Experts|MoE]]). The controller has little signal to act on once the static
    recipe is tuned.

**Bottom line:** the win isn't "make training adaptive"; it's "find the few big static levers." For RION
that's **Muon** (proven) + good **offline data curation** + (at real scale) **[[Concept-Mixture-of-Experts|MoE]]**. The adaptive/
self-optimizing ideas are real research but mostly don't clear the bar against a tuned baseline at the
scales we can test — and two of the most promising (breathe #6, separation #12) RION already owns.

## Changelog
- 2026-06-15: Created. Cycles 62–63 + full exploration + caught hd_adam artifact + noise-aware-Adam
  win (6/6 seeds). Scratch experiments in `/tmp` (not committed); reproducible from the cycle files
  and the method descriptions above.
