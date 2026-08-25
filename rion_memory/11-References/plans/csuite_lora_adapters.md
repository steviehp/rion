---
type: reference
source: docs/plans/csuite_lora_adapters.md
---

# [[Concept-C-Suite-Architecture|C-Suite]] via Shared-Base [[Concept-Low-Rank-Adaptation|LoRA]] Adapters — Design

**Status:** design (2026-06-29). Prereq for TIER 1 of `todo_list.md`.
**One-liner:** one frozen 500M base + small swappable per-role adapters, instead of one generalist
or N separate models. Specialization without N pretrains; fits one GPU; on-philosophy (tiny
specialized cores + offload).

---

## 1. Why this, not the alternatives

**Not one generalist 500M.** A 475M can't be good at extraction *and* code *and* formatting *and*
research at once — it's capacity-bound (cycle70/73). The live model already shows this: it retrieves
the right note but emits only one fact of a two-part question (the **multi-fact synthesis gap**).

**Not N separate models** (the tempting version). Six full models = 6× the multi-hour pretrain grind;
they won't co-fit VRAM on the RTX PRO 2000, so they'd load/unload **sequentially** — slower, not
parallel; and more models in a pipeline = more latency per turn. Rejected.

**Adapters win:** one base resident in VRAM + per-role adapters that are a few MB each. Train each
cheaply (minutes, [[Concept-Low-Rank-Adaptation|LoRA]]-style), store for nearly nothing, swap per phase. Same specialization, ~1/50th
the cost. (Already in the roadmap as "task-expert [[Concept-Low-Rank-Adaptation|LoRA]] adapters," todo §4.)

---

## 2. Adapter method ([[Concept-Low-Rank-Adaptation|LoRA]] → PiSSA → DoRA)

All are the same shape: a small low-rank update `ΔW = B·A` added to a frozen Linear's weight. They
differ only in init/parameterization, so we can start simple and upgrade in place:

- **[[Concept-Low-Rank-Adaptation|LoRA]]** — `ΔW = (α/r)·B A`, `A` random, `B` zero. Simplest to hand-roll. **Start here.**
- **PiSSA** — same shape, but initialize `A,B` from the **top-r SVD components of the frozen weight**
  (and subtract them from the base). Near-free upgrade: only the init changes. Faster convergence,
  beats [[Concept-Low-Rank-Adaptation|LoRA]] (e.g. +5% GSM8K on [[Mistral-AI|Mistral]]-7B in the literature).
- **DoRA** — decouple **magnitude** (a learned per-output-column scalar) from **direction** (the
  [[Concept-Low-Rank-Adaptation|LoRA]]-updated, renormalized weight). ~5–10% more VRAM, best downstream accuracy; small code add.

**Important:** HuggingFace `peft` implements all of these but only for HF-style models. `RionTransformer`
is custom, so we implement a ~50-line `LoRALinear` ourselves (see §5). PiSSA = a different `reset_parameters`;
DoRA = one extra magnitude vector + a renorm in `forward`. Decision: **ship [[Concept-Low-Rank-Adaptation|LoRA]], switch the init to
PiSSA once it works (cheap win), reach for DoRA only if an adapter is accuracy-starved.**

Caveat to hold: most [[Concept-Low-Rank-Adaptation|LoRA]]/DoRA/PiSSA results are on *large, well-pretrained* bases. On a from-scratch
475M the base representations are weaker, so adapters specialize but can't conjure capability the base
never had (esp. **code** — see §3). Expect solid gains on extraction/format/research; modest on code.

---

## 3. Who gets what (not every role needs a model)

| Role | Mechanism | Notes |
|---|---|---|
| **CIO / Mouth** (extract & synthesize) | **Adapter — build first** | Pull *all* queried fields from retrieved context into structured output. Directly fixes the multi-fact gap. Ties to the cycle72/74 extraction work. |
| **CPO** (format/polish) | **Adapter (cheap)** or rules | Clear, low-risk win; turns raw answer + state into clean user-facing text. |
| **CRO** (research synthesis) | **Adapter** | Summarize/condense retrieved or web content. |
| **CTO** (code) | **Adapter + the `code` tool** | Hardest role for a tiny base. Lean on run-and-verify (sandbox exec) over pure codegen; a code-weighted continued-pretrain (todo TIER 3) raises the floor before the adapter helps much. |
| **CEO** (validate) | **Rules + verify gate** (+ tiny adapter optional) | Mostly Layer-A programmatic checks (compile/run/asserts); not a heavy model. |
| **CFO** (token accounting) | **No model** | Pure accounting/code. |

So: adapters for **CIO, CPO, CRO, CTO**; CEO is rules-first; CFO is code. Four adapters, not six models.

---

## 4. How it fixes the multi-fact gap (the concrete payoff)

Today: question → retrieve note → model free-generates an answer → emits one fact, stops.
With the CIO/extraction adapter: question + retrieved context → adapter emits a **structured pull of
every queried field** (e.g. `{founders: ..., headquarters: ...}`) → the answer step renders all of
them. "Who founded Nvidia and where is it based?" → both, because extraction is now a trained,
specialized step instead of incidental free-generation. This is the prototype that validates the whole
pattern (§6).

---

## 5. Implementation sketch

**`src/lora.py` (new):**
- `class LoRALinear(nn.Module)` wrapping an existing `nn.Linear`: holds the frozen base weight +
  trainable `A (r×in)`, `B (out×r)`; `forward(x) = base(x) + (α/r)·(x A^T) B^T`. `r` (8–16), `α`,
  dropout. PiSSA init = SVD(base) top-r. DoRA = + magnitude vector `m`, renorm.
- `apply_lora(model, targets, r, alpha)` — walk `RionTransformer`, replace target `nn.Linear`s (the
  attention q/k/v/o and the MLP Linears in each `TransformerBlock`) with `LoRALinear`; freeze all base
  params, leave only adapter params trainable.
- `save_adapter(model, path)` / `load_adapter(model, path)` — serialize only the adapter tensors
  (few MB). A role→path registry maps `"cio" -> adapters/cio.pt`.

**Training:** reuse `finetune_rag.py` with `--adapter <role>`: `apply_lora`, train only adapter params
(optimizer gets `p for p in model.parameters() if p.requires_grad`), save the adapter. Cheap (minutes).

**Inference / swapping:** base loaded once (VRAM resident). For a phase, `load_adapter(model, role)` →
sets the few-MB deltas. Swap cost ≈ a small tensor load. The [[Concept-C-Suite-Architecture|C-Suite]] board/coordinator
(`run_csuite_simulation`) already sequences phases (CIO→CTO→CEO→CPO); each phase loads its adapter.

**Parallelism — be honest:** on one GPU this is **sequential** (swap adapter per phase; fast, but not
concurrent). True concurrency needs either *adapter batching* (group tokens by adapter in one batch —
more engineering) or multiple GPUs. So the win here is **specialization + tiny storage**, not wall-clock
parallelism. Don't oversell parallel.

---

## 6. Rollout (prototype before committing to six)

1. **Implement `src/lora.py`** (LoRALinear + apply/save/load). Code only, no GPU. *(todo: LoRALinear task)*
2. **Prototype ONE adapter — CIO/extraction** (not code; highest payoff, fixes the multi-fact gap).
   Train on multi-field extraction data (cycle72/74-style + real vault/SQuAD multi-fact). Test:
   "who founded AND where based" returns both. *(GPU, cheap)*
3. **If it works**, add CPO (format) and CRO (research) adapters; wire role→adapter in the board.
4. **CTO/code** last, paired with the `code` tool + (optionally) the code-weighted continued-pretrain.
5. Upgrade init [[Concept-Low-Rank-Adaptation|LoRA]]→PiSSA (cheap); DoRA only where accuracy demands.

**Kill criteria:** if the extraction adapter doesn't beat the base on multi-fact at 475M (base too weak
for adapters to help), fall back to plain multi-fact [[Concept-Supervised-Fine-Tuning|SFT]] on the shared model and shelve per-role
adapters until a bigger base.

---

## 7. Open questions
- Rank `r` and which target modules (attn-only vs attn+MLP) at 475M — sweep small.
- Adapter interference / order effects across phases on the board.
- Is DoRA's VRAM worth it on this box, or is PiSSA-init [[Concept-Low-Rank-Adaptation|LoRA]] enough?
- Does a from-scratch 475M base have enough signal for adapters to specialize meaningfully (the core
  risk; prototype answers it).

Sources for the method comparison: [Spheron PEFT 2026 guide](https://www.spheron.network/blog/peft-methods-2026-dora-galore-pissa-vera-guide/), [HF PEFT methods](https://huggingface.co/blog/samuellimabraz/peft-methods).
