# Rion — Project Status (2026-07-02)

## The thesis
Can a **500M model run fast *and* accurately as a desktop LLM on cheap hardware?** The bet: keep the
parametric core tiny, push *facts* out to retrieval and *computation* out to tools, and spend the
weights on reasoning/format. Everything below is measured against that goal.

## The model
- **rion-500m** — 475.9M params (24 layers, d_model 1280, 20 heads, FFN 3456), custom `RionTransformer`
  (RMSNorm, SwiGLU, RoPE, weight tying). Tokenizer: SentencePiece **v2**, 32k vocab, byte-fallback.
- Checkpoints (`checkpoints/`):
  - `rion-500m/best.pt` — pretrained base.
  - `rion-500m-rag/best.pt` — RAG/chat SFT (the earlier daily driver).
  - `rion-500m-rag-tst/best.pt` — (2026-07-02): base + calc-tool + Think-Search traces. Emits
    `<search>` reliably; persona took.
  - `rion-500m-rag-mt2/best.pt` — **latest / daily driver** (2026-07-03, val 0.3172): adds anti-echo
    multi-turn traces (138 entities, ×15 upsample). Echo bug FIXED; Cycle 77 B=86.8% (best yet).
- Runs on the RTX 5070 Ti. SFT throughput ~21k tok/s. Inference ~0.18 s/turn for 1-call RAG.

## Architecture — the C-Suite (canonical: `docs/roles.md`)
One turn: **CIO → CEO → CRO → CTO → CPO** (CFO meters throughout). On one GPU the roles run
sequentially, sharing the base and swapping a per-role LoRA adapter.

| Role | Component | Job |
|---|---|---|
| CIO | Mouth — `src/mouth.py` (rules) | digest turn → ticket (intent, route, entities, query) |
| CEO | `src/route_dispatch.py` | dispatch + validate |
| CRO | `VaultRetriever` (`run_rag.py`) | retrieve from the vault (metadata-aware; excludes `type: thinking`) |
| CTO | Stomach — the 500M + LoRA | reason & generate |
| CFO | accounting | meter tokens/latency (no model) |
| CPO | formatter | present the reply |

Wired in `run_rag.py`: calc route skips the model, smalltalk skips retrieval, rag/create ground in the vault.

## Subsystems
- **Tools** — calc (`src/tool_dispatch.py`, AST-safe, runtime override computes from the question) + a
  read-only shell allowlist (`src/tool_shell.py`). Learned via `cycles/gen_tool_traces.py`.
- **Retrieval** — `run_vault_indexer.py` chunks `rion_memory/`, skips `_`/`.` dirs (fixtures, scratch) +
  Templates/Attachments, and keeps frontmatter `type`/`status` per chunk. `VaultRetriever.search` can
  filter by type.
- **Conversation memory** — `src/memory.py` (Hot verbatim + Warm one-line topics, compress-not-clear).
  Kept **separate from the vault**; Cold tier archives to `rion_sessions/` (never indexed). **WIRED
  into `run_rag` 2026-07-03**: Hot feeds the prompt history slot, Warm rides the context block,
  topic shifts demote (not clear), pronoun follow-ups resolve the retrieval query to the Hot topic,
  session archives on exit. Default `--ckpt` now `rion-500m-rag-mt2`. Live smoke test pending.
- **Vault** — `rion_memory/` (~222 RAG-scoped notes). Cleaned 2026-07-01/02: synthetic cars moved to
  `_fixtures/` (out of RAG), 95 company notes + concepts, C-Suite drift reconciled to `roles.md`, 3
  corrupted AI-company notes repaired. **Re-index after any change.**

## What's validated (wins)
- **1-call RAG is the strong path**: 94% on factual questions, ~0.18 s/turn. Retrieval does ~100% of the
  factual lift (parametric-only is 14–35%). *This is the thesis working.*
- **Calc tool** fires and computes correctly via runtime override (model only copies operands).
- **LoRA extraction adapter** solves the multi-fact-answer gap (100%, Cycle 75); LoRA chosen over PiSSA/DoRA.
- **kNN-LM** — regime-split: ~useless on general text, **huge in-domain** (vault PPL 13.1→3.9). Revisit for
  in-domain decode only.
- **TST format is trainable**: after retraining on `gen_tst_traces.py`, `<search>`-fire went 0% → 100%.
- **Memory resolution mechanism validated** (Cycle 78): resolving "it"→Ford before retrieval gave the
  correct 1903 vs. raw-history's wrong 1886.

## What's negative / shelved (honest)
- **Think-Search-Think (3 calls) never beats 1-call RAG** — ties on easy, ties-or-loses on hard, and its
  self-written query *retrieves worse* than the raw question. On comparison questions, retrieval *hurts*
  vs. parametric. **Decision: ship 1-call RAG; shelve TST as default.** (`cycles/cycle77_tst_ablation.py`)
- Corollary win: the model should decide **whether to retrieve at all** — a retrieve-or-not gate on the
  Mouth is worth more than a third model call.

## Open bugs / weak spots
- ~~**Multi-turn echo/parroting**~~ — **FIXED 2026-07-03** (`rion-500m-rag-mt2`): round-1 traces
  (186 ex ≈ 0.2% of mix) drowned; round 2 (138 entities incl. concepts/models, ×15 upsample ≈ 4.1%)
  killed it with no regression (Cycle 77 B 84.9→86.8%). Lesson: trace *concentration* matters as
  much as trace existence.
- **Memory not wired** into `run_rag` (mechanism validated; wiring + more testing pending).
- **Recall from the Warm note is weak** — the 500M struggles to answer meta-questions from the one-liner.
- **Vault is half-metadata'd** — hand-authored notes have frontmatter; the 95 generator company notes
  have none. Metadata-based org (ChatGPT's suggestion) is only half-done.
- `finetune_rag.py` defaults to `--model 125m` — always pass `--model 500m --ckpt checkpoints/rion-500m/best.pt`.

## Next steps
0. **rion-4b track** (updated 2026-12-08) — grown 66L×2048×32H (3.46B, `ctx=4096`) checkpoint at
   `checkpoints/rion-4b/grown.pt`, verified function-preserving (max |Δlogit| 6.0e-04, argmax
   agreement 1.000). Two latent bugs fixed en route: RMSNorm ε must scale with width (`rms_eps` in
   `RionConfig`), and `model.to(bf16)` destroys the complex RoPE buffer (use `cast_params_`).
   - **Healing progress:** Native `4096`-context healing run reached **step `25,960 / 150,000`**
     (`checkpoints/rion-4b-healed/step_25000.pt`, loss `2.95`, early `t0` rewind checkpoints saved
     at steps `1k/2k/4k`).
   - **2026-12-08 CachyOS eGPU acceleration wired:** RTX PRO 2000 Blackwell (16 GB) moved to a
     dedicated CachyOS Linux ZBook worker over M.2/OCuLink eGPU (`--gpu "pro 2000"`). Wired
     512-token chunked cross-entropy (`return_logits=False`, saves ~1 GB VRAM), `--ckpt-every N`,
     per-block `torch.compile()` under `--badam`, fused CUDA `AdamW`, `--optimizer apollo`
     (`apollo-torch` rank-1 all-layer updates), and `--fp8` (`torchao` Blackwell `Float8Linear`).
   - **NEXT:** Run the CachyOS A/B throughput sweep (`BAdam + compile` vs `APOLLO-Mini` vs `FP8`),
     integrate `Liger-Kernel` / `Cut-Cross-Entropy` + `modded-nanogpt` (`NorMuon`) upgrades, finish
     healing, then re-run `cycle79` + Breathe-Cycle pruning. Full plan: `docs/plans/futureplans.md`
     (Section 9). Serving the 4b needs `--dtype bf16`.
1. ~~Retrain on merged SFT to kill the echo bug~~ — **DONE 2026-07-03** (`rion-500m-rag-mt2`; see
   TRAINING_LOG round-2 entry). Cycle 78 turn-3 clean; turn-5 Warm recall still weak (separate issue).
2. Optionally **lengthen `SYSTEM_PROMPT`** (`src/rag_prompt.py`) — bake into that same tune (keep it tight;
   it's prefilled every turn).
3. ~~Wire `ConversationMemory` + the pronoun-resolver into `run_rag`~~ — **DONE 2026-07-03** (code
   wired + compiles; live smoke test = Ford→followup→Ferrari→followup→recall with `--show-sources`).
4. ~~Retrieve-or-not gate~~ — **v1 SHIPPED 2026-07-04** (rules: comparison-precedence questions →
   parametric, `_COMPARE_RE` in the Mouth + `retrieve:False` honored in `run_rag`). Measured: hard
   s1 AUC 0.939 / s4 1.0; rules gate = **92.5% = full oracle** on the saved Cycle-80 rows (vs B
   86.8%). Caveat: 6 same-template compare questions; s1-gate is the measured refinement if live
   misses appear. Spec + results: `docs/plans/cycle80_retrieval_gate_spec.md`, TRAINING_LOG.
4b. Error-taxonomy harness **RUN on mt2 2026-07-04**: buckets 47/3/1/0/2 (distraction now the top
   failure — the gate's target); probe **echo 0/72, contam 0/72**, follow-up 33/36. Standing
   acceptance instrument for every retune. (`cycles/cycle79_error_taxonomy.py`)
5. (Optional) add frontmatter to the company template + backfill the 95 notes for full metadata org.

## Key files
- Serving/loop: `run_rag.py` · Indexer: `run_vault_indexer.py`
- Roles/prompt: `docs/roles.md`, `src/rag_prompt.py`
- Mouth/CEO/memory/tools/LoRA: `src/mouth.py`, `src/route_dispatch.py`, `src/memory.py`, `src/tool_dispatch.py`, `src/lora.py`
- Trace generators: `cycles/gen_tool_traces.py`, `cycles/gen_tst_traces.py`, `cycles/gen_multiturn_traces.py`
- Evals: `cycles/cycle77_tst_ablation.py` (`--qset facts|hard|both`), `cycles/cycle78_memory_test.py`
- Log/plan: `docs/logs/TRAINING_LOG.md`, `docs/plans/agentic_rag_tst_plan.md`
