---
type: reference
source: docs/plans/upgrades.md
---

# [[Rion]] Upgrade Registry

Consolidated from TRAINING_LOG (Cycles 8-56), RESEARCH_QUESTIONS, futureplans,
rag_v2_next_steps, and Model_Rion/model_math. One line per upgrade, grouped by
the outcome it buys. Every claim carries its evidence (cycle number) or its
blocker.

Status legend:
**DONE** shipped | **RUNNING** in flight | **VALIDATED** measured, build when scheduled |
**READY** no blockers, not started | **BLOCKED(x)** needs x | **PARKED** deliberately later

---

## Tokens Per Second (serving throughput)

| Upgrade | Status | Expected gain | Evidence / dependency |
| :--- | :--- | :--- | :--- |
| Serve on the 5070 Ti, not the Blackwell | READY | ~3x bandwidth headroom (896 vs ~280 GB/s) | batch-1 decode is bandwidth-bound |
| Kill per-token Python overhead (CUDA graphs / torch.compile / GGUF export to llama.cpp) | BLOCKED(WSL2) or READY(GGUF) | ~100 -> 300-500 tok/s | 125M hit 133 tok/s vs ~3,500 ceiling -> loop is interpreter-bound; arch is llama-style so GGUF export is viable without WSL2 |
| FP8 weight [[Concept-Quantization|quantization]] for serving | READY post-500M, **after tier 2 only** | +50-60% on top of tier 2 | Cycle 38: FP8 parity verified. Audit note: per Cycle 43, Python-wrapper FP8 at 1280-dim is SLOWER — [[Concept-Quantization|quantization]] only pays inside a compiled/C++ runtime (free as Q8_0 in llama.cpp) |
| Speculative decoding, 125M draft + 500M verify | BLOCKED(500M + v2-tokenizer 125M) | 1.5-2.5x, lossless | both models share tokenizer family after v2 retrain of the draft |
| Early-exit self-speculative decoding | BLOCKED(500M + trained exit probes) | TBD | Cycle 55: naive logit-lens fails at 12L (1.05x) but entropy gate picks draftable tokens at 98.8% precision; revisit at 24L |
| Multi-token prediction heads (self-draft) | PARKED(v3 pretrain) | training-efficiency gain + native spec-decode draft | futureplans s8K; Gemma 4 / DeepSeek-V3 use it; pairs with early-exit |
| GQA (grouped-query attention) | PARKED(v3 pretrain) | 4-5x smaller [[Concept-KV-Cache|KV cache]], faster decode | requires from-scratch pretrain; the right-sized cousin of MiniMax MSA |

## Latency (time-to-first-token, per-turn cost)

| Upgrade | Status | Expected gain | Evidence / dependency |
| :--- | :--- | :--- | :--- |
| KV-cache [[Concept-Retrieval-Augmented-Generation|RAG]]: vault chunks as precomputed KV blocks | VALIDATED, build post-[[Concept-Supervised-Fine-Tuning|SFT]] | per-turn prefill ~100-300ms -> ~20ms; k=10 becomes affordable | Cycle 56: 5-7 ms/chunk load at 5.4-5.6 GB/s; design in futureplans s7; **[[Concept-Supervised-Fine-Tuning|SFT]] must use chunk-isolated encoding — decide before fine-tune** |
| Per-specialist .kvc hot-loading | VALIDATED (analysis) | ~10-30 ms per specialist swap vs full prefill | Cycle 26 + Q3.3 analysis; keep KV pool under VRAM to avoid WDDM paging |
| Mini-Dynamo: prefill on one GPU, decode on the other | VALIDATED, build with [[Concept-C-Suite-Architecture|C-Suite]] serving | kills prefill-interrupts-decode spikes under agent load | Cycle 56: 126 MB handoff = 23 ms; futureplans s8F |
| DAG blackboard concurrency (no CEO in hot path) | DONE (design + sim) | 5.08x at 12 agents vs CEO-routed | Cycles 42 + 52; CEO duties = write DAG once + verify terminal artifacts |
| Retrieval score gate (skip context when nothing relevant) | DONE | no junk prefill on chitchat turns | run_rag.py --min-score 0.30 |
| Board-state caching (skip CFO when vars unchanged) | READY | skips one agent turn | todo_list s3, unimplemented |

## Training Speed

| Upgrade | Status | Expected gain | Evidence / dependency |
| :--- | :--- | :--- | :--- |
| WSL2 migration -> torch.compile | READY (highest-value infra move) | +30-50% step speed; also unlocks NCCL | Cycle 43: no [[Concept-Triton-Kernels|Triton]] on native Windows |
| Custom staged all-reduce (hand-rolled, skip Gloo) -> asymmetric DDP revival | READY (Cycle 57 candidate) | **net ~1.2x** (1.4-1.5x dual-GPU compute MINUS 15-18% sync overhead — audit corrected; earlier wording double-counted) | Cycle 56: staged copies 5.5 GB/s vs Gloo 0.43; Cycle 37: 5:2 split + grad scaling proven exact; **do not splice into the committed 500M run** |
| Bigger batch / --no-checkpoint flags | READY (next run or resume) | +20-40% (batch), +~30% (no ckpt) if VRAM fits | flags already in pretrain_500m.py |
| muP hyperparameter transfer | READY (before 1B) | removes LR guessing at new scales; coordinate-check at 3 widths | futureplans s8C |
| [[Concept-FP8-Training|FP8 training]] | PARKED(1B+ AND WSL2) | 1.5-2x at scale | Cycles 38/43: loses below ~4096-dim matrices; "FP8 only wins at scale" (Lesson-001) |
| Memmap corpus, zero-RAM sampling | DONE | no 1.8GB+ RAM loads, no O(N) permutation | prepare_pretrain_data.py / pretrain_500m.py |
| No .item() in hot loop | DONE | removed 16 GPU syncs/step | Cycle 38 lesson, applied to pretrain_500m.py |

## Model Quality / Coherence

| Upgrade | Status | Expected gain | Evidence / dependency |
| :--- | :--- | :--- | :--- |
| v2 byte_fallback tokenizer (UNK impossible) | DONE | killed the 4.2% vault-UNK poisoning | rag_v2_next_steps s1-2; v1 needed sanitize() forever |
| 500M pretrain on FineWeb-Edu + TinyStories | RUNNING | the coherence fix; gen.-purpose English register | ~4.5k tok/s on Blackwell, healthy curve, val 4.71 @ 1k steps |
| [[Concept-Retrieval-Augmented-Generation|RAG]] [[Concept-Supervised-Fine-Tuning|SFT]] v2 (sanitized, smalltalk, refusal negatives) | READY post-pretrain | grounded chat + "I do not know" behavior | prepare_rag_data.py; **adopt chunk-isolated encoding (see Latency)** |
| Gating curve as capacity-dependent hyperparameter | VALIDATED (toy) | hard gating for small cores, smooth for large; quadratic never optimal | Cycle 51; confirm at 125M+ with real kNN confidences. Scope (per Cycle 54): curve shape matters mainly in HIGH-repetition regimes (multi-epoch [[Concept-Supervised-Fine-Tuning|SFT]]) — at single-epoch pretrain repetition the choice is second-order |
| Gating placement under AdamW | VALIDATED (toy) | naive per-token gates for single-epoch pretrain; strict (moments+update) for multi-epoch [[Concept-Supervised-Fine-Tuning|SFT]] | Cycles 53/54; LR-gating alone fails (9% retention) |
| Eq.3 as token-quality filter (2nd justification) | VALIDATED (toy) | ~0.1 nat core-CE gain even at zero memorization risk | Cycle 54; bridges to Rho-1 |
| Rho-1-style reference curriculum (125M scores tokens) | BLOCKED(v2-tokenizer 125M) | train only on informative tokens | futureplans s8D; **audit catch**: the current 125M speaks the v1 tokenizer — token-level scoring of the v2 corpus needs a v2 reference model (same blocker as speculative decoding; one v2-125M retrain unblocks both) |
| Thought-span [[Concept-Supervised-Fine-Tuning|SFT]] + **adaptive thinking** (entropy-gated reasoning depth) | BLOCKED(500M) | grounded-QA quality; 30-50% fewer thinking tokens (Nex-N2 reports) | plan s4.1; futureplans s8H. Emit `### Thought:` only when answer-slot entropy is high (reuses Cycle 55/34 signal) — no router needed |
| [[Concept-Direct-Preference-Optimization|DPO]] / GRPO alignment stage after [[Concept-Supervised-Fine-Tuning|SFT]] | PARKED(post-[[Concept-Supervised-Fine-Tuning|SFT]]) | preference alignment without RM ([[Concept-Direct-Preference-Optimization|DPO]]); reasoning RL (GRPO) | reference impl: FareedKhan train-llm-from-scratch |

## Memory & Capacity Architecture

| Upgrade | Status | Expected gain | Evidence / dependency |
| :--- | :--- | :--- | :--- |
| Skip re-indexing AND projections after fine-tuning | DONE (definitive **at 125M**) | zero maintenance cost on the index | Cycles 44 + 45: drift negligible; 5x-budget projections match baseline but add nothing. One cheap Recall@5 re-check owed at the 500M [[Concept-Supervised-Fine-Tuning|SFT]] (4x scale, 100k-step drift is untested territory) |
| [[Concept-kNN-Retrieval|kNN-LM]] logit blend during decoding | READY post-500M | knowledge support DURING generation | Cycle 21 line; drift question settled |
| TurboQuant/TurboVec compression for the [[Concept-kNN-Retrieval|kNN-LM]] datastore | READY when the blend is built | 2-4 bits/dim, ~8-16x memory cut: 10M-token store 51GB -> ~6.4GB (RAM-resident); scales Cycle 44's 200k-entry ceiling by 10-100x | Google TurboQuant (ICLR 2026) via turbovec (Rust+Python); no learned codebooks -> no quantizer retraining after fine-tunes, composes with Cycles 44/45. NOT for the vault index (too small to benefit) |
| t0 rewind checkpoints at warmup boundary | DONE (armed) | enables Breathe experiments without rerunning pretrain | saved at steps 1k/2k/4k; Q2.3 analysis |
| Leading-indicator breathing triggers | READY (research) | plateau-patience triggers FAIL (lag sweet spot) | Cycle 46 negative result; need loss-curvature / importance-entropy signals |
| Greedy uniqueness pruning + true Fisher | DONE (math) | fixes pair-deletion bug + vanishing-curvature bug in U* | Model_Rion s4 corrections |
| Memory layers (product-key, vault-initialized) | PARKED(v3) | parametric/non-parametric boundary inside the model | futureplans s8B |
| [[Concept-Mixture-of-Experts|MoE]] router as capacity selection | PARKED(v4 / 1B+) | industry's answer to bottleneck #4 | futureplans s8E |

## Retrieval Quality

| Upgrade | Status | Expected gain | Evidence / dependency |
| :--- | :--- | :--- | :--- |
| Vault text sanitization at index + injection | DONE for v1; **TODO for v2** | 4.2% -> 0.00% UNK | **Audit catch**: run_rag.py always runs full sanitize(); under the v2 tokenizer the transliterations ('%' -> ' percent', '[' -> '(') would CORRUPT text v2 encodes natively. Before the 500M [[Concept-Supervised-Fine-Tuning|SFT]], split sanitize() into markdown-cleanup-only mode for the v2 pipeline |
| Watchdog live re-indexer | READY (CPU-only, anytime) | vault updates indexed in seconds | futureplans s5 |
| Hybrid routing: web-fetch fallback on failed local match | READY (engineering) | covers un-indexed knowledge | todo_list s2 |
| Larger k via KV-cache [[Concept-Retrieval-Augmented-Generation|RAG]] | BLOCKED(s7 build) | top-10 chunks at top-3 latency | Cycle 56 economics |

## Ops / Reliability

| Item | Status | Note |
| :--- | :--- | :--- |
| Pause Windows updates during the pretrain | **DO NOW** | biggest real risk to a multi-week run; ckpts every 2,500 steps cap damage |
| Delete/rebuild .venv (it has CPU-only torch) | DO NOW | global Python 3.12 (cu128) is the training interpreter; the venv is a silent-CPU-run trap |
| PYTHONIOENCODING=utf-8 (or ASCII prints) for detached runs | adopted | Cycle 45 died on a unicode arrow in cp1252 after saving results |
| 75C sustained GPU temp | non-issue | throttle ~83-87C; watch for multi-day creep, not the absolute number |
