---
type: reference
source: docs/plans/rag_v2_next_steps.md
---

# [[Concept-Retrieval-Augmented-Generation|RAG]] v2: Diagnosis & Next Steps

Status review after the first live `run_rag.py` session (June 2026). Generation
speed is at target (~130-160 tok/s); coherence is not. This doc records why,
what was fixed in code, and the decision ladder for the next training runs.

---

## 1. Diagnosis of the first chat session

| # | Symptom | Root cause | Severity |
| :--- | :--- | :--- | :--- |
| 1 | `⁇` in output | Tokenizer OOV: `[ ] { } < > = % @ \ ^ — → é` + emoji are not in the TinyStories vocab. Measured **4.2% of all vault tokens were UNK**. Wikilinks and tables poisoned every retrieved chunk, and SQuAD/Dolly [[Concept-Supervised-Fine-Tuning|SFT]] text had UNKs too. | Critical |
| 2 | Incoherent prose ("hen-treining", "the most common of the day") | Base model pretrained **only on TinyStories** — no general-English register. [[Concept-Supervised-Fine-Tuning|SFT]] converged fine (val loss 4.16 → 1.59) but cannot add language ability the base never had. | Critical |
| 3 | Greetings trigger junk retrieval (scores 0.15-0.22) and QA-style answers | No similarity threshold in `run_rag.py` (although `retrieval_gate.py` already used `min_score=0.40`), and zero chitchat in the [[Concept-Supervised-Fine-Tuning|SFT]] mix. | Moderate |

## 2. Fixed in code (this session)

* **`src/rion_text.py`** — `sanitize()`: unwraps `[[wikilinks]]` / `[md](links)`,
  flattens tables, transliterates OOV chars (`%` → " percent", `—` → `-`,
  `é` → `e`, arrows/emoji handled), then whitelist-filters to verified
  in-vocab chars. Vault UNK rate after sanitize: **0.00%**.
* **`cycles/prepare_rag_data.py`** — sanitizes every [[Concept-Supervised-Fine-Tuning|SFT]] field; adds a
  26-pair smalltalk/persona pack (x40 repeats) so non-QA turns work; adds
  **8% mismatched-context refusal negatives** ("I do not know...") — the
  warning mechanism from `todo_list.md` section 2.
* **`run_rag.py`** — `--min-score 0.30` gate (no chunk passes → chat mode,
  no context injected); retrieved chunks and user input sanitized before
  tokenization.

**Action required:** rebuild data and re-finetune from the *base* checkpoint:

```
python cycles/prepare_rag_data.py
python cycles/finetune_rag.py --ckpt checkpoints/rion-125m/best.pt
python run_rag.py --show-sources
```

Do NOT resume from `rion-125m-rag` — it was trained on UNK-poisoned data.

## 3. The coherence lever (decision needed)

Fixing UNKs raises the floor, but issue #2 caps quality: TinyStories
pretraining cannot express technical/encyclopedic English. Options, in
increasing cost:

### Option A — Continued pretraining ("midtrain"), keep tokenizer
Run ~10-20k steps of LM training on a general corpus (e.g. FineWeb-Edu
sample / Simple English Wikipedia), sanitized, mixed with ~20% TinyStories
replay, starting from `rion-125m/best.pt`. Then redo the [[Concept-Retrieval-Augmented-Generation|RAG]] [[Concept-Supervised-Fine-Tuning|SFT]].
* Cost: ~0.3x of the original pretrain. Keeps all checkpoints/tooling.
* Limit: tokenizer still cannot *represent* `%`, accents, code symbols —
  sanitizer papers over it forever. Vocab remains story-skewed (wasted
  capacity on story words, technical words split into many subtokens).

### Option B — Retrain tokenizer + re-pretrain 125M on a mixed corpus
New SentencePiece (32k, `byte_fallback=True` so *nothing* is ever UNK)
trained on TinyStories + general/technical text; rerun Phase 1 (50k steps)
on that mix; then [[Concept-Retrieval-Augmented-Generation|RAG]] [[Concept-Supervised-Fine-Tuning|SFT]].
* Cost: one full Phase-1 run — but cheaper than the original now:
  WSL2 + `torch.compile` (futureplans section 1, +30-50%), asymmetric DDP
  (Cycle 37, ~1.4x), FP8 (Cycles 38/43) are all validated.
* This is the structurally correct fix and aligns with the [[Rion]] thesis:
  the core's job is *language machinery*, so pretrain on language that has
  the registers the assistant must speak. Facts stay in the vault.

### Option C — Option B at 350M (Phase 2)
Same as B but `--phase 2`. ~2x B's cost; meaningfully higher ceiling for
multi-sentence answers and the "thinking" goal.

**DECIDED (2026-06-10): new tokenizer + pretrain at 500M** — Option B's fix
at a new size class between Phase 2 and Phase 3. Implemented:

* `RionConfig.rion_500m`: 24L, 20 heads, d_model 1280, d_ff 3456 -> **517M
  params**; fp32 training footprint ~8.3GB + activations (gradient
  checkpointing on) — fits the 16GB 5070 Ti and the Blackwell.
* `cycles/train_tokenizer_v2.py` — SentencePiece BPE 32k with
  **byte_fallback** (UNK becomes impossible), trained on FineWeb-Edu +
  TinyStories + local docs/vault markdown. Self-verifies on hostile strings.
* `cycles/prepare_pretrain_data.py` — streams FineWeb-Edu sample-10BT (90%)
  + TinyStories (10%) into **uint16 memmap bins** (futureplans s3: zero RAM).
  Default 7B train tokens (~14GB disk).
* `cycles/pretrain_500m.py` — memmap batch sampling (no DataLoader), bf16,
  eff. batch 64, 100k steps, resume support, optional `--compile` for the
  WSL2/[[Concept-Triton-Kernels|Triton]] path (futureplans s1).
* `--model {125m,350m,500m,1b}` added to `finetune_rag.py` and `run_rag.py`.

Run order:

```
python cycles/train_tokenizer_v2.py
python cycles/prepare_pretrain_data.py            # ~14GB disk, streams
python cycles/pretrain_500m.py                    # the long one (~100k steps)
python cycles/prepare_rag_data.py --tokenizer data/tokenizer_v2/tokenizer.model --out data/rag_sft_v2
python cycles/finetune_rag.py --model 500m --ckpt checkpoints/rion-500m/best.pt \
    --data data/rag_sft_v2 --tokenizer data/tokenizer_v2/tokenizer.model --out checkpoints/rion-500m-rag
python run_rag.py --model 500m --ckpt checkpoints/rion-500m-rag/best.pt \
    --tokenizer data/tokenizer_v2/tokenizer.model --show-sources
```

Notes: single-GPU script for now — fold in asymmetric DDP (Cycle 37) once a
baseline run completes, so speedup is measured against a clean reference.
Optional interim: re-run the v1 125M [[Concept-Supervised-Fine-Tuning|SFT]] (section 2 commands) to get a usable
assistant while the 500M pretrains.

## 4. The "thinking" track (after the coherence fix)

1. **Brief-reasoning [[Concept-Supervised-Fine-Tuning|SFT]]**: extend the chat template with a short
   `### Thought:` span (trained, loss-masked like answers; stripped at
   display time). Small models benefit from even 1-2 sentence traces.
2. **Hybrid routing** (`todo_list.md` section 2): retrieval-score gate now
   exists; add the web-fetch fallback subagent when local matching fails.
3. **[[Concept-C-Suite-Architecture|C-Suite]] orchestration**: route multi-step tasks through the validated
   blackboard pipeline (Cycles 28-32) instead of expecting one-shot
   reasoning from a 125M core. This is the architecture's intended answer
   to the cognitive ceiling (`todo_list.md` section 4).
4. **[[Concept-kNN-Retrieval|kNN-LM]] blending** (Cycle 21/44 line): with drift confirmed negligible
   at this scale, wire the datastore lookup into `run_rag.py` decoding as
   a logit blend — knowledge support *during* generation, not just before.

## 5. Open questions folded into the research register

* Q5.1: does `byte_fallback` tokenization measurably change PPL-per-param
  at 500M? (pairs with the decided pretrain)
* Q5.2: minimum general-corpus tokens for "assistant register" coherence —
  is 7B enough at 500M, or does the run need extending?
* Q5.3: does the `### Thought:` span improve grounded-QA exact-match at
  this scale, or just burn decode tokens?
