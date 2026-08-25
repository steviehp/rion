# Rion To-Do — Prioritized Grind List

Ordered most-important (do now) → least. Grind top-down. Each item: what it is, status, key detail.

> Reprioritized 2026-06-29 after the tool/calc, conversational-SFT, and kNN-LM arcs. Older
> section-based limitation tracker is folded into the tiers below; the architecture limitations it
> tracked (retrieval latency, factual blindspots, multi-agent latency, cognitive ceiling, index
> drift) live as items in TIER 2–4. "Done this era" + "Resolved findings" are at the bottom.

---

## TIER 0 — Do now (cheap, high-leverage, ready/at-risk)

- [ ] **Version control — `git init` + first commit.** The working tree is NOT a git repo: there is
      **no backup/history** for any of this work. Highest-risk gap. Do this before more grinding.
- [ ] **Run the conversational + persona retrain** (data is staged; fixes the "my name is Tom" bug and
      the parroting). One GPU run, ready now:
      ```
      python cycles/prepare_rag_data.py --out data/rag_sft_v2 --replay-frac 0 --squad-frac 0.5
      python cycles/gen_tool_traces.py --out data/rag_sft_v2_tools --n 8000 --merge data/rag_sft_v2
      python cycles/finetune_rag.py --model 500m --ckpt checkpoints/rion-500m/best.pt --data data/rag_sft_v2_tools --out rion-500m-rag
      ```
      Includes OASST dialogue + 1200-example persona pack + `--squad-frac 0.5` rebalance. Chat recipe
      after: `run_rag.py --no-retrieval --temp 0.8`, `/clear` between topics (temp 0 = repetition loops).
- [ ] **Keep populating the vault** (the validated "smarter about my world" lever — empty vault was the
      real bottleneck; chunk-RAG fact recall now works). Have: cars test-bed (`gen_car_vault.py`, 400),
      companies KB (`gen_company_vault.py`, 57 curated). Add more domains; re-index with
      `run_vault_indexer.py --vault rion_memory --output data/vault_index.pt` after each.
- [ ] **Decide `best.pt` vs `final.pt`** as the canonical serving checkpoint (trivial; removes ambiguity).
- [ ] **Clean stale artifacts**: `checkpoints/rion-500m/PAUSE`, stale `test-ddp-pause` "running" status,
      `scratch/skills_sandbox/_tmp_run.py`, demo `PrimeFactorSkill.json`.

---

## TIER 1 — Core capability gaps (the model's real weaknesses now)

- [ ] **Multi-fact synthesis gap** *(new, clearest current bug)*. On a 2-part question ("who founded
      Nvidia AND where based"), the 475M retrieves the right note but emits only ONE fact. It's a
      MODEL/synthesis gap, not retrieval. Try cheapest first: multi-fact answer examples in the SFT;
      then an extraction/synthesis adapter (see C-Suite LoRA below); then prompt nudges.
- [ ] **C-Suite as shared-base + per-role LoRA adapters** *(supersedes "task-expert LoRA adapters")*.
      One frozen 500M + small swappable adapters per role (CTO-code, CIO/Mouth-extract, CPO-format,
      CRO-research) — specialization without 6 pretrains, fits one GPU (base resident, swap adapters).
      NOT 6 separate models (6× train cost; won't co-fit VRAM → sequential, not parallel). **Prototype
      ONE first** — extraction/synthesis (fixes the multi-fact gap), not coding (hardest). Needs: a
      design doc + LoRA on `RionTransformer` linears.
- [ ] **Cycle 74 Mouth extraction GPU run** → `cycles/cycle74_mouth_train.py` (~25M, capacity-scaled
      cycle72 task). Tests whether capacity solves robust extraction the nano couldn't. Ties to the
      extraction adapter + the multi-fact gap. If it works: move to real text (Wikipedia→extraction
      labels), then integrate into the CIO/Mouth phase (replace the cloze+parser hybrid).
- [ ] **Tool-routing breadth.** Skills work when called, but the model under-*reaches* for them:
      reliably routes `+ - *` to calc, not sqrt/cubed; never emits `<tool name="ls">` etc. Fix with a
      few routing traces (or system-prompt nudge) — the skills themselves are done.
- [ ] **Hard "I don't know" mechanism.** Prompt-level done (SYSTEM_PROMPT); needs SFT so the model
      reliably states when the vault lacks backing instead of guessing (factual-blindspot guard).

---

## TIER 2 — Skills / tools (extend the dispatch system)

- [ ] **Extend tool dispatch to the C-Suite path** (`rion_inference.generate` → manual tool-loop) and
      thread tool results through the CEO verify gate (per `csuite_skill_dispatch.md` §3).
- [ ] **`code` tool (exec tier).** Coding skill via run-and-verify (sandbox executes/corrects rough
      code) — the realistic path for a 475M, better than training great codegen. Add the Windows
      memory cap (Job Object; currently timeout-only) + wire the CEO verify gate.
- [ ] **`skill:<name>` dispatch** → hook to the cycle71 skill maker.
- [ ] **Fold `retrieve` into the tool protocol**; finalize marker-escaping of injected content.
- [ ] **Hybrid routing gateway**: route broad general-knowledge queries to a helper path vs the strict
      RAG/kNN DB (design in `csuite_skill_dispatch.md`; not built).
- [ ] **Batch query vector search** across parallel generation threads (retrieval-latency item).

---

## TIER 3 — Research-backed integrations (validated in cycles, never shipped to 500M)

- [ ] **Rho-1 data selection → code-weighted continued-pretrain** *(highest-leverage research item)*.
      `scratch/rho1_ref.pt` exists; build the excess-loss keep-mask (Cycle 58), then a continued
      pretrain with ~15–30% code (Cycle 70) — gives the CTO real code ability + better data per token.
- [ ] **Memory-gated gradient training at scale** (Cycles 12–17, quadratic `1−w²`). The project's
      namesake training math; 500M was plain AdamW. Apply at the next pretrain.
- [ ] **muP** (Cycle 59, coordinate-check validated). Adopt before any 1B scale-up for clean LR
      transfer; untie emb/head for textbook muP.
- [ ] **Multi-agent latency** (Cycle 42/31/26): DAG-based board coordination, parallel CIO/CPO/CTO
      execution, board-state caching, persistent warm sandbox for Layer-A checks. (cycle61 still linear.)
- [ ] **Index re-alignment after fine-tune** (Cycles 44/45): projection layer mapping new hidden states
      to the old datastore space; fast parallel re-indexing runner.
- [ ] **FP8 kernel** (Cycles 38/43) — use or formally shelve (500M runs bf16).
- [ ] **Early-exit self-speculative decoding** (Cycle 55) — confirm whether the logit-lens mechanism is
      the one actually wired in `run_serving`.
- [ ] **KV-cache hot-load** (Cycle 26) — wire `.kvc` serialization to actually skip prefill in serving.

---

## TIER 4 — Big projects / later

- [ ] **Live memory vault pipeline** *(deferred by design)*. Auto-ingest: input parser / scraper /
      deep-research → cleaning parser → format to `.md` → a router parser to name + file it in the
      vault schema. Real multi-stage build; do deliberately, not bolted-on.
- [ ] **`web` tool (deep-research scraper)**: `<tool name="web">q</tool>` → SearXNG → fetch top URLs →
      `trafilatura`/readability extract → Stage-0 normalize (UNTRUSTED → marker-sanitize) → inject.
      Live-web arm of retrieval; feeds the Mouth + the live-vault pipeline.
- [ ] **1B scale-up** — only after muP + memory-gated + Rho-1 land; weigh against the tiny-core thesis.

---

## Done this era (2026-06)

- [x] 500M pretrain → wired into `rion_inference`, `run_serving`, `run_rag` (tokenizer_v2, configs,
      delta-decode, canonical SYSTEM_PROMPT). GUI CRO+CFO desks + bug fixes.
- [x] **calc tool** end-to-end: registry + fail-closed parser + AST evaluator (resource-bomb guards,
      sqrt-of-large-base fix) + dispatcher (budgets/dedupe/closed error contract) + marker sanitize →
      `src/tool_dispatch.py`. 14/14 acceptance + 9/9 driver.
- [x] **`normalize_math`** — calc skill parses natural language (words/multi-operand/sqrt/powers/`x`).
- [x] **Runtime calc override** — `run_tool_loop(calc_query=...)`: calc computes from the user's
      question, not the model's unreliable transcription (the 475M mis-copies operands). Fixed the
      `9*9*1→729` class. Falls back to the model's body if the question isn't clean math.
- [x] **Markup-parrot stop guard** — stop if the model free-emits `</result>`/`<result>`/`</tool>`
      (fixed the sqrt result-spam loop).
- [x] **Read-only shell allowlist** → `src/tool_shell.py` (`ls/read/find/grep/wc/now`, jailed, no
      writes/exec). 13/13 tests.
- [x] **Tool-use SFT traces** (`gen_tool_traces.py`, phrase-body) + `sanitize()` fix + `finetune_rag`
      config-save + tokenizer defaults → `tokenizer_v2` (was the garbage-`[sample]` bug).
- [x] **Conversational SFT data** staged: OASST loader + persona pack (1200) + `--squad-frac` in
      `prepare_rag_data.py`. *(retrain itself = TIER 0)*
- [x] **Vault populated + chunk-RAG fact recall VALIDATED**: cars + 57 companies; `run_rag` retrieves
      the right note and reads facts (Nvidia HQ, Audi A4 GT 223 hp). The "dumb about my notes" problem
      was an empty vault, not the model.
- [x] `requirements.txt`; web-research subagent (Cycle 61 + SearXNG).
- [x] **LoRA adapter infra + method bake-off** (Cycle 75): `src/lora.py` (LoRA/PiSSA/DoRA);
      multi-fact extraction adapter hit 100% → multi-fact gap solved, **LoRA (r=8) chosen**.
- [x] **Mouth → CEO routing wired into `run_rag`** (roles: Mouth digests → CEO dispatches → Stomach
      executes). `src/mouth.py` (`parse` + unified `Mouth` class wrapping the n-gram
      `keyword_mouth`), `src/route_dispatch.py` (the CEO; reusable non-streaming coordinator).
      `run_rag.answer()` now routes: `calc` skips the model (tool computes), `smalltalk` skips
      retrieval + isn't saved to history (filler-turn pruning), `rag`/`create` ground in the vault,
      `web`/`shell` stubbed. Structurally fixes greeting-echo + context-contamination. Mouth routing
      10/10 sanity; run_rag parses clean. Plus shipped from the diagnosis docs: repetition penalty
      (1.15), topic-shift history pruning, k-retrieval.

---

## Resolved findings (closed — don't re-run)

- **kNN-LM (Cycles 15–21 thesis on the 500M): regime-split, mostly shelve.** `cycles/knn_lm.py`
  (flat + IVFPQ). On general web text: ~useless (top-1 16–20%; −0.4% at 5M; needs 100M+). On in-domain
  vault text: huge PPL win (−70%, top-1 79%) **but** that's boilerplate fluency, NOT fact recall —
  the `recall` test showed it returns the cross-item average, not the specific fact. **Fact recall =
  chunk-RAG (already have it).** Not worth wiring kNN into decode. Full detail in memory + this script.
</content>
