# ASSUMPTIONS.md — the protected 30% (Explore mode)

Companion to `docs/logs/RESULTS_VALIDITY_PROTOCOL.md`. That doc is the Exploit-mode bar (kill unproven
wins). THIS doc is the Explore-mode bar — and it is a *different* bar on purpose:

> An idea earns a slot here if it (a) attacks an assumption the field treats as obvious, AND
> (b) has a **cheap falsifiable probe** — an experiment runnable in < ~1 day on the 5070 Ti that could
> change your belief. No probe = it's philosophy, not a research direction. Move it out.

Process: when you notice something everyone treats as sacred, add a row. Ask "what if the opposite were
true?" Then design the cheapest experiment that would move your belief — and run it under the validity
protocol so the *result* (not the idea) gets the rigor.

## The trunk (this list isn't a pile — it has one root)

```
                 "Intelligence must be compressed into static weights."
                                       |
        ----------------------------------------------------------------
        |                    |                    |                     |
  Knowledge ≠ Weights   Memory ≠ Compute    Learning ≠ Freeze    Compute ≠ Fixed
   (where it lives)     (storage vs reason)  (lifecycle)         (iterations as an axis)
```

Every RION-defining row below is a branch of that one root. So the organizing question is NOT
"does memory beat parameters?" (engineering win: *same capability, fewer params*). It's:

> **THE KILLER QUESTION: what capability becomes possible *only* when knowledge is not in the weights?**

If the answer is "fewer params," it's a nice optimization. If the answer is *continual learning /
knowledge editing / post-deployment growth* — capabilities a static-weights model literally cannot do —
then you're not shrinking a transformer, you're attacking the static-pretraining paradigm. That's the
RION-sized prize. Note the trap: those capability-KINDS are the *hardest to measure*, so the real moat is
**the first benchmark that proves online knowledge editing works** (non-tautologically). Measure it first,
own it.

Second axis (from #4): capability may scale with **Parameters × Iterations**, not parameters alone —
"think longer" as a substitute for "be bigger." A genuinely different worldview if it holds.

### The killer-question probe (cheapest test of capability-KIND, not capability/param)
Goal: measure a capability a **static-weights model literally cannot do** — so the result can't be
"fewer params for the same thing." Online knowledge **acquisition + editing**, zero gradient steps:
- Train a model + memory on a fixed rule (e.g. `D = f(x,y)`), held-out generalization (Protocol R5).
- At **test time, no training**, inject a NOVEL fact `A→x` into memory and query something requiring it
  via the *rule* (downstream reasoning, NOT raw recall — that's the tautology guard, R6).
- Then **edit** it: `A→x` becomes `A→x'`; confirm the answer flips and the stale one dies.
- **Controls (R6):** (a) no-fact-in-memory must FAIL → capability came from injected knowledge, not priors;
  (b) raw-recall-only is excluded as the metric; (c) post-edit, old answer must drop → real edit, not
  accumulation. (d) a dense baseline gets the fact only via fine-tuning → measure its collateral damage.
- **Falsifiable claim:** memory-native scores high on post-injection / post-edit *reasoning* with zero
  weight updates; the static model scores ~chance (can't acquire) or damages itself (must fine-tune). If
  true → a capability **kind**, cleanly measured — the thing nobody has a clean benchmark for. If false →
  memory only buys storage, and you've learned that too. Either way the *instrument* is the moat.

Status legend: **RION** = RION already attacks this · **FIELD** = field already broke it (proof the
assumption was optional) · **OPEN** = unexplored / your slot.

| # | Sacred assumption | If the opposite were true | Status | Cheapest falsifiable probe (< ~1 day) |
|---|---|---|---|---|
| 1 | **Knowledge lives in weights** | knowledge lives in an external store; weights only compute | RION | Track B benchmark: small core + memory vs big dense on *held-out reasoning* (storage+compute, not lookup). Spec in the protocol doc. |
| 2 | **Parameter count must scale with knowledge** | knowledge decoupled; params ≈ constant, memory grows | RION | Same as #1 — the capability/param curve with a memory arm. The one RION must win. |
| 3 | **One network does both storage AND computation** | separate substrates: a reasoning core + a knowledge store | RION | Ablate: freeze "knowledge" params vs "compute" params separately on a storage+compute task; measure which carries capability. |
| 4 | **Inference = fixed compute per token** | variable / iterative compute; think longer on hard tokens | FIELD (reasoning models) | Loop a tiny transformer N times on an algorithmic task (parity, sorting); does accuracy rise with N at fixed params? |
| 5 | **The model is frozen at inference (train, then stop)** | continual test-time writes into memory; never stops learning | OPEN (RION-adjacent) | Toy: stream facts at "test time" into a KV store the model reads; measure recall of facts it was never *trained* on. |
| 6 | **Memory = passive retrieval** | memory writes itself — stores only novel/useful/reused items | OPEN | Toy "what deserves memory": a gate that writes an item to store iff it lowers future loss; vs store-everything / store-nothing controls. |
| 7 | **The objective is next-token prediction** | predict latent cause / abstraction / k-ahead / compression | partial (MTP=null on toy) | MTP at *real* scale + the latent-probe (built; toy was too weak — needs the GPU). |
| 8 | **Learning = one-way accumulation** | periodic consolidation: rewrite knowledge into fewer representations ("sleep") | OPEN | Train → freeze data → run a consolidation phase (distill model into itself at lower rank) → does capability/param rise? |
| 9 | **Tokens are the atomic unit (fixed tokenizer)** | byte/patch-level; learned granularity | FIELD (byte-latent) | Mostly orthogonal to RION; low priority unless it interacts with memory. |
| 10 | **Sequence mixing must be O(T²) attention** | linear-time state (SSM) | FIELD (Mamba) | Proof the substrate was optional; useful prior, not a RION probe. |
| 11 | **Representations are dense continuous vectors** | sparse / discrete / concept-bottleneck codes | OPEN (hard) | Hardest to measure — needs the Track B instrument first; park until it exists. |

## Notes
- **The two RION-defining bets are #1/#2/#3** (knowledge ≠ weights; params ≠ knowledge; storage ≠ compute).
  They're all *the same falsifiable claim* measured by Track B. Build that instrument and you can test the
  entire top of this table at once.
- **#4 and #5 are the highest-upside OPEN rows** and both have genuinely cheap probes (looped inference;
  test-time memory writes). Good candidates for the 30%.
- The original "ramp tokens/sec" obsession was assumption-attack #?: *"training throughput must be fixed."*
  The experiments said "not this way" — NOT "it can't be attacked." Leave it on the table; the substrate
  version (continual/test-time learning, #5) is the un-killed form of that same instinct.
- Discipline: an idea sits here only with a probe. When you run a probe, the **result** goes through the
  validity protocol. Explore freely; believe slowly.
