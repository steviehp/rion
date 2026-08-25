---
type: reference
source: docs/logs/MODEL_CAPABILITIES.md
---

# [[Rion]] — Model Capabilities (what works today)

A running record of what the live model (`checkpoints/rion-500m-rag/best.pt`, the 475.9M
tokenizer_v2 [[Concept-Retrieval-Augmented-Generation|RAG]] model) can actually do end-to-end, verified by testing — not what's planned.
For the planned/limitation tracker see [`../plans/todo_list.md`](../plans/todo_list.md); for the
full training history see [`TRAINING_LOG.md`](TRAINING_LOG.md).

_Last updated: 2026-06-29._

---

## Works end-to-end (model triggers it reliably)

### 1. Arithmetic — via the `calc` tool
The model recognizes a math question and calls the `calc` tool; the tool does the computation.

- Handles natural-language phrasing in any form: `whats 9 times 9 times 1`, `400 times 2`,
  `12 times 3 plus 4`, `square root of 144`, `5 cubed`, `4 x 8`, etc.
- Operators: `+ - * / %`, powers (`**`, "to the power of", "squared", "cubed"), roots
  (`square root of`, `sqrt`), and `x` / `×` as multiply.
- Multi-operand chains work (`9 times 9 times 1 = 81`, `5 plus 5 plus 5 plus 5 = 20`).

**How it actually computes (important):** the numbers are *not* memorized and *not* produced by the
model's weights. The `calc` skill parses the question (`normalize_math`) and evaluates it with a
real AST evaluator. Because the small model is unreliable at re-typing operands into an expression,
the runtime feeds **the user's verbatim question** to `calc` and ignores the model's own
transcription (falling back to the model's body only if the question isn't clean arithmetic). So the
model's only job is to *decide* it's math; the skill does the rest. Verified correct on 2000 random
large expressions vs independent ground truth (0 mismatches). Sandboxed: no `eval`, resource-bomb
guards, per-turn budgets.

### 2. Retrieval-augmented Q&A ([[Concept-Retrieval-Augmented-Generation|RAG]]) over the vault
Given notes retrieved from the `rion_memory` vault, the model answers from that context
(extractive grounding, trained on SQuAD) and is trained to say it doesn't know when the context
lacks the answer (refusal negatives). Run via `run_rag.py`.

### 3. Basic greetings / smalltalk
Short canned turns — greetings, acknowledgements, persona ("who are you", "what can you do") —
handled by the smalltalk pack in the [[Concept-Supervised-Fine-Tuning|SFT]].

---

## Built but the model doesn't reliably trigger it yet

### Read-only "terminal" commands (`tool_shell.py`)
`ls`, `read`, `find`, `grep`, `wc`, `now` — jailed read-only file commands over the vault. The
skill works perfectly when invoked directly (13/13 tests), but the model hasn't been trained to
*emit* these calls, so it rarely reaches for them on its own. Needs routing traces (like calc got)
or a system-prompt nudge before it's usable in chat.

---

## Weak / in progress

### Open-ended conversation
The current model is dominated by extractive QA (SQuAD), so on non-math, non-vault chat it tends to
be terse and can parrot the previous turn. A conversational retrain is staged — OASST dialogue pairs
+ an expanded smalltalk pack + rebalanced SQuAD (`prepare_rag_data.py`, `--squad-frac` / OASST). Not
yet trained in as of this update.

### General world knowledge
Limited by design: the core is small and memory-gated. Facts are meant to come from the vault
(retrieval), not the weights. Without a relevant note it should say it doesn't know rather than
guess.
