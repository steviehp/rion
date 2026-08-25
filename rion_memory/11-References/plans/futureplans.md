---
type: reference
source: docs/plans/futureplans.md
---

# Future Plans & Training Optimization

This document outlines the roadmap for accelerating the training loop, resolving hardware-specific bottlenecks on Windows, and scaling the [[Rion]] Transformer up to the 1B parameter target.

> ## Status Review (2026-06-10)
> | Section | Status |
> | :--- | :--- |
> | 1. [[Concept-Triton-Kernels|Triton]]/WSL2 | **Still open — the highest-value move.** Unlocks torch.compile (+30-50%) AND NCCL (the only viable multi-GPU path, see section 2). |
> | 2. Asymmetric Multi-GPU | **❌ INVALIDATED on native Windows by Cycle 50**: Gloo's TCP loopback transport measures 0.43 GB/s — a 500M fp32 grad sync costs 9.7s vs 5.6s of compute (174% overhead). The Cycle 37 speedup only existed because 5M-scale syncs (~20MB) were negligible. Multi-GPU training requires WSL2 + NCCL — **or the Cycle 56 revision**: hand-rolled staged all-reduce at 5.5 GB/s makes native-Windows asymmetric DDP viable again at net ~1.2x (optional Cycle 57). |
> | 3. Memmap data loading | **✅ DONE** — `cycles/prepare_pretrain_data.py` + `cycles/pretrain_500m.py` (uint16 bins, zero-RAM sampling). |
> | 4. [[Concept-FP8-Training|FP8 training]] | **Deferred until 1B+ and WSL2** — Cycles 38/43: FP8 only wins above ~4096-dim matrices; Python wrapper is 2x slower at small scale; Transformer Engine/compiled kernels unavailable on native Windows. |
> | 5. Vault integration | **Mostly done** (indexer, retrieval gate, run_rag chat). Remaining: the `watchdog` live re-index monitor — doable anytime, CPU-only. Superseded in ambition by section 7 below. |
> | 6. Cycles 35-39 | **✅ ALL COMPLETED** — see TRAINING_LOG.md. |


---

## 1. Speeding Up Training (The [[Concept-Triton-Kernels|Triton]]/Windows Bottleneck)

During our initial tests, `torch.compile()` failed with a `TritonMissing` error. [[Concept-Triton-Kernels|Triton]] (the compiler backend for PyTorch Inductor) does not ship natively on Windows.

### Solution A: Migration to WSL2 (Recommended)
* **What**: Run the training script inside Windows Subsystem for Linux (WSL2) with Ubuntu.
* **Why**: WSL2 has full native access to both the RTX 5070 Ti and the RTX PRO 2000 Blackwell. In Linux, [[Concept-Triton-Kernels|Triton]] is supported natively out-of-the-box.
* **Impact**: Enabling `torch.compile()` will fuse attention and normalization layers, yielding a **30% to 50% training speedup**.

### Solution B: Community [[Concept-Triton-Kernels|Triton]] Builds for Windows
* **What**: Install community-compiled wheels of [[Concept-Triton-Kernels|Triton]] for Windows (e.g., `pip install triton-windows`).
* **Impact**: Keeps the workflow entirely in native Windows PowerShell, though compatibility with PyTorch updates can be brittle.

---

## 2. Heterogeneous Multi-GPU Load Balancing

We have two GPUs with different performance profiles:
1. **NVIDIA GeForce RTX 5070 Ti** (~0.16s per micro-step, Gen 2 x8)
2. **NVIDIA RTX PRO 2000 Blackwell** (~0.39s per micro-step, Gen 4 x4)

Standard PyTorch Distributed Data Parallel (DDP) assumes homogeneous GPUs (same speed) and will bottleneck the 5070 Ti while it waits for the Blackwell to finish its step.

### Proposal: Custom Asymmetric Data Parallelism
* **What**: Implement a custom training wrapper that divides the gradient accumulation steps proportionally based on GPU speed:
  * **RTX 5070 Ti** processes **5 micro-batches** per step.
  * **Blackwell** processes **2 micro-batches** per step.
* **Impact**: Both GPUs finish their work at roughly the same time (~0.8s), allowing them to sync gradients without idle waiting. This would unlock **~1.4x faster training** than using the 5070 Ti alone.

---

## 3. Memory & I/O Optimizations

Currently, `train_1b.py` loads the entire pre-tokenized corpus from disk into memory (`train_tokens.pt` is ~1.8 GB).

### Proposal: Disk Memory Mapping (`numpy.memmap`)
* **What**: Save tokenized sequences as a raw binary file and load it using `numpy.memmap` (or PyTorch equivalent `torch.from_file`).
* **Why**: Instantly loads the dataset with **0 RAM footprint**. The OS handles page caching, which completely eliminates data loading bottlenecks and memory overhead on Windows.

---

## 4. FP8 (8-Bit Floating Point) Training

The Blackwell architecture features native support for **FP8 (8-bit floating point) Tensor Cores**.

### Proposal: MS-AMP or Transformer Engine Integration
* **What**: Integrate Microsoft's MS-AMP or NVIDIA's Transformer Engine to run training in FP8 precision instead of BF16.
* **Impact**:
  * Reduces weight and optimizer memory footprint by **50%**.
  * Doubles Tensor Core compute throughput.
  * Potentially **speeds up training by 1.5x to 2.0x** with minimal quality degradation.

---

## 5. Live-Learning [[FAISS-Obsidian-Integration]] Vault Integration

Once the core model is trained, we will implement the dynamic retrieval interface.

### Roadmap:
1. **Directory Monitor**: A background python service using `watchdog` to listen for `.md` file updates in your [[FAISS-Obsidian-Integration]] vault.
2. **[[FAISS-Obsidian-Integration]] Vector Index**: A lightweight, local vector store that encodes your notes into 384-dimensional embeddings (using `all-MiniLM-L6-v2`).
3. **Retrieval Gating**: A prompt template wrapper that queries the index and injects the retrieved context into the [[Concept-Large-Language-Model|LLM]] context window at runtime, creating a **private, live-updating personal assistant**.

---

## 6. Detailed 5-Cycle Research Roadmap: Cycles 35–39

To address our open training optimization questions, we will execute the following five research cycles sequentially:

```
                  [Cycle 34: Dynamic Triggers]
                               │
                               ▼
            ┌──────────────────────────────────────┐
            │   Cycle 35: Trajectory Scale ($t_0$)  │  <-- Finding scalesweet spot
            └──────────────────┬───────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────┐
            │   Cycle 36: Natural Language Gating  │  <-- Moving to TinyStories
            └──────────────────┬───────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────┐
            │   Cycle 37: Asymmetric Multi-GPU     │  <-- Load-balancing 5070+Blackwell
            └──────────────────┬───────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────┐
            │   Cycle 38: Precision sweeps (FP8)   │  <-- Native BF16 & FP8 Blackwell
            └──────────────────┬───────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────┐
            │   Cycle 39: realigning Index Drift   │  <-- Projection layers
            └──────────────────────────────────────┘
```

### Cycle 35: Trajectory Sweet Spot Scaling ($t_0$)
* **Objective**: Evaluate how the optimal rewinding coordinate $t_0$ scales as model capacity grows from the toy scale ($78\text{k}$) to full pre-training scales ($125\text{M}$ to $1\text{B}$).
* **Key Tasks**:
  * Run step-rewinding sweeps relative to total training steps (e.g. $1\%$, $2.5\%$, $5\%$, $10\%$) on the $125\text{M}$ architecture.
  * Analyze if the optimal rewinding step correlates with the peak of the learning rate warmup phase or loss gradient curvature stabilization.

### Cycle 36: Natural Language Gating & Threshold Calibration
* **Objective**: Port the dynamic prediction entropy triggers from the synthetic retrieval task to natural language pre-training on the TinyStories dataset.
* **Key Tasks**:
  * Benchmark average token prediction entropy behavior on natural language.
  * Replace the simple entropy threshold trigger with a **validation perplexity decay rate trigger** (pruning when decay rate flattens) and a **loss flatlining trigger** (regrowth when val loss improvement stops).

### Cycle 37: Asymmetric Multi-GPU Load Balancing
* **Objective**: Build and validate asymmetric Distributed Data Parallel (DDP) load balancing between the RTX 5070 Ti and the RTX PRO 2000 Blackwell.
* **Key Tasks**:
  * Implement custom gradient accumulation ratios ($5$ batches on 5070 Ti vs. $2$ batches on Blackwell per step) to synchronize execution times.
  * Code loss gradient scaling corrections to normalize gradient updates across unequal batch partitions and prevent divergence.

### Cycle 38: Precision Optimization & FP8 Integration
* **Objective**: Eliminate precision overheads by implementing native BFloat16 and [[Concept-FP8-Training|FP8 training]] sweeps on Blackwell.
* **Key Tasks**:
  * Benchmark training step speed with and without PyTorch's `GradScaler` in BFloat16.
  * Integrate Transformer Engine or MS-AMP to run training in FP8, evaluating dynamic scaling bounds to prevent underflow during regrowth.

### Cycle 39: Gated Index Realignment & Projection Layers
* **Objective**: Mitigate hidden state alignment drift between the training model's representations and the static $k$NN database keys.
* **Key Tasks**:
  * Compare periodic re-indexing schedules against training a lightweight linear projection layer to map live hidden states back to static database coordinates.
  * Validate retrieval accuracy retention over long training epochs.


---

## 7. KV-Cache [[Concept-Retrieval-Augmented-Generation|RAG]]: Retrieval Directly Into the Cache (post-500M)

**The idea (2026-06-10, inspired by MiniMax M3's MSA)**: MSA's index branch
selects relevant KV blocks from a long context; [[Rion]]'s equivalent is selecting
**pre-encoded vault chunks from a persistent KV store** — retrieval that skips
prefill entirely. Today `run_rag.py` re-prefills retrieved chunk text every
turn; instead, encode every vault chunk ONCE, store its KV block on disk
(Cycle 26 `.kvc` machinery), and at query time gather the top-k blocks
straight into the serving cache.

**Mapping**: index branch = MiniLM vault search (already exists);
sparse branch = standard attention over gathered blocks; block store =
hot/warm/cold KV tiers already specced in architectural_brainstorming.md.

**The three problems and their answers:**
1. **[[Concept-RoPE|RoPE]] positions**: cached keys are rotated for their encoding position.
   [[Concept-RoPE|RoPE]] rotations compose — re-rotate a cached K from position p to p+delta
   with one elementwise complex multiply at load time. Alternatively, encode
   chunks at canonical template slot offsets (the chat template is fixed).
2. **Isolation approximation**: chunks encoded alone never attended to the
   system prompt (CacheBlend-style approximation). Fix it at the root:
   **run the 500M [[Concept-Retrieval-Augmented-Generation|RAG]] [[Concept-Supervised-Fine-Tuning|SFT]] with chunk-isolated encoding in the fixed layout**
   so the model is trained on exactly this distribution. This is a data-builder
   decision that must be made BEFORE the 500M fine-tune.
3. **Storage**: ~123 KB/token at 500M -> ~19 MB per 150-token chunk, ~19 GB
   per 1,000 chunks. NVMe-resident, LRU-cached in VRAM/RAM (warm tier).

**Payoff**: near-zero time-to-first-token (no per-turn context prefill), and
retrieval k becomes nearly free — top-10 chunks instead of top-3 within the
same latency budget. A coherence lever disguised as a speed lever.

**Dependencies**: 500M pretrain complete -> [[Concept-Supervised-Fine-Tuning|SFT]] layout decision (item 2) ->
prototype cycle. Related literature: TurboRAG, CacheBlend.

---

## 8. Inspiration Register (2026-06-10 brainstorm)

Ideas scavenged from the current landscape, filtered for thesis fit. Common
thread: [[Rion]]'s existing math (entropy gates, importance scores, retrieval
distances) reappears elsewhere as *routing signals* — the steal is where to
point them, not new machinery.

### A. Self-Speculative Decoding via Early Exit  →  **Cycle 55: mechanism validated, payoff deferred to 500M**
Cycle 55 result (2026-06-10): naive logit-lens early exit does NOT pay at 12
layers (best naive speedup 1.05) — but the entropy gate is near-perfect at
picking draftable tokens (98.8% acceptance on the lowest-entropy quartile at
layer 11 vs 51.2% on the highest). Revisit on the 24-layer 500M with trained
exit probes (cheap post-hoc linear heads), where exits at layer 12-16 save
33-50% of compute.
Use the model's own early layers as the draft: easy tokens exit at layer k,
full depth verifies. Routing signal = intermediate-layer prediction entropy —
the same threshold machinery as Cycle 34's breathing triggers, applied
per-token at inference. One model, zero extra weights, lossless output,
typical 1.3-1.8x. Cycle 55 measures logit-lens acceptance rates on the
trained 125M as the go/no-go before building it for the 500M.

### B. Memory Layers (Product-Key Memory) — v3 architecture candidate
Replace 1-2 FFN blocks with a giant sparse learnable KV table (millions of
slots, ~4 active per token; Meta "Memory Layers at Scale", Lample et al.
product-key memory). Sits exactly in [[Rion]]'s gap: denser than weights, faster
than the kNN datastore, trainable end-to-end. Variant worth owning: initialize
the table from vault embeddings — the parametric/non-parametric boundary moves
*inside* the model. Needs a from-scratch pretrain → v3.

### C. muP (Maximal Update Parametrization) — before the 1B run
Width-transferable hyperparameters: tune LR/init at 125M, transfer provably to
500M/1B instead of guessing per scale (current: 6e-4 → 2.5e-4 → 2e-4 by feel).
Implement the parametrization in rion_transformer + run coordinate checks at
3 widths. Pure math, high value, zero risk to current runs.
**PILOT PASS (Cycle 59, 2026-06-11)**: coordinate check on widths 256/512/1024
— muP activations flat (×0.93 over ×4 width) with near-identical loss at one
LR; SP diverged at width 1024 at the same LR. Caveat: weight tying causes mild
logit drift (×1.45) — untie emb/head for textbook muP in the v3 pretrain.
See `cycles/pilot_mup_coordcheck.py`.

### D. Rho-1-Style Reference-Model Curriculum — next pretrain's data step
Score pretraining tokens with a small reference model; train only on
informative ones. Cycle 54 already proved the underlying mechanism in-house
(gating = filtering unlearnable-gradient noise, worth ~0.1 nats even with
zero memorization risk). ~~The 125M is a free reference model~~ **the 125M
speaks the old TinyStories tokenizer and cannot score the v2 bins — use an
early checkpoint of the live 500M run instead (same v2 tokenizer).**
**PILOT CONFIRMED (Cycle 58, 2026-06-11)**: scored 1M FineWeb tokens with
best.pt@5500 — loss heterogeneity is huge (std ~3 nats, p1 0.002 / p99 11.8)
and the high-loss tail is verifiably OCR/encoding garbage (Cycle 54 confirmed
on real data). Next: freeze a ref, score the full corpus, build the keep-mask
for the next pretrain. See `cycles/pilot_rho1_score.py`.

### E. [[Concept-Mixture-of-Experts|MoE]] Router as Learned Capacity Selection — v4 thought, parked
Token-level expert routing is the industry's answer to bottleneck #4, and the
[[Concept-C-Suite-Architecture|C-Suite]] hiring metaphor is literally a router. Heavy engineering for modest
gains at 500M-class single-GPU scale; revisit at 1B+ or post-WSL2.

### F. Mini-Dynamo: Prefill/Decode Disaggregation for the [[Concept-C-Suite-Architecture|C-Suite]] (post-500M)
NVIDIA Dynamo (GA 2026-03) productionizes three ideas already in [[Rion]]'s docs:
KV Block Manager = our hot/warm/cold KV tiers (validates section 7); KV-aware
routing = Cycle 26 per-specialist .kvc hot-loading; disaggregated
prefill/decode = the Mouth-Stomach partition as infrastructure. The steal:
when the [[Concept-C-Suite-Architecture|C-Suite]] serves many concurrent agent calls, dedicate one GPU to
prefill and the other to decode, shipping KV blobs (~126 MB at 500M/1024ctx)
via direct CUDA peer copies over PCIe (NOT Gloo TCP -- that was the Cycle 50
failure mode; direct D2D transfers run at PCIe rates, ~30-60 ms per blob).
Eliminates prefill-interrupts-decode latency spikes under agent load.
Prototype after the 500M [[Concept-Supervised-Fine-Tuning|SFT]], alongside section 7.
**VALIDATED (Cycle 56, 2026-06-10)**: direct/staged CUDA copies measure
5.4-5.6 GB/s between the two cards (~13x Gloo TCP) — full 126 MB KV handoff
= 23 ms, per-chunk loads 5-7 ms. Both 8F and section 7 are bus-feasible.
Bonus: a hand-rolled staged all-reduce at this rate would also revive
asymmetric DDP on native Windows (~15-18% overhead) — optional Cycle 57.


### G. TurboQuant Compression for the [[Concept-kNN-Retrieval|kNN-LM]] Datastore
Google's TurboQuant (ICLR 2026; open-source `turbovec`, Rust + Python
bindings): 2-4 bits/dim vector [[Concept-Quantization|quantization]] with NO learned codebooks, ~92%
memory reduction, faster than [[FAISS-Obsidian-Integration]] FastScan. Wrong tool for the vault index
(a few MB), right tool for the [[Concept-kNN-Retrieval|kNN-LM]] datastore: per-token hidden states at
1280-dim fp32 make a 10M-token store 51 GB; at 4 bits/dim it is ~6.4 GB and
RAM-resident. Lifts the Cycle 44 scale ceiling (200k entries) by 10-100x.
Codebook-free design composes with the Cycle 44/45 no-re-indexing result.
Slot into the [[Concept-kNN-Retrieval|kNN-LM]] logit-blend build (post-500M).

### H. Adaptive Thinking — dynamic reasoning depth (from Nex-N2-Pro)
Nex-N2-Pro's headline trick: the model decides *per query* whether and how
deeply to think — quick actions answer immediately, hard ones trigger
extended reasoning. Reported 30-50% fewer thinking tokens vs always-on
reasoning at no quality loss. This is NOT a new idea for [[Rion]] — it is the
*output-side* twin of two things already validated here:
  - Cycle 55 proved intermediate-layer ENTROPY cleanly separates easy tokens
    (98.8% draftable) from hard ones. The same signal gates reasoning depth.
  - Cycle 34's EMA-entropy trigger already does dynamic gating on the
    training side.
Concrete plan for the thought-span [[Concept-Supervised-Fine-Tuning|SFT]] (plan s4.1): train the model to emit
`### Thought:` ONLY when first-token prediction entropy over the answer slot
exceeds a threshold; below it, answer directly. One model, no router — the
gate is the model's own confidence. Folds adaptive-thinking into the existing
[[Concept-Supervised-Fine-Tuning|SFT]] at zero extra architecture. Build with the thought-span work, post-500M.

### I. Block Autoregressive Diffusion — parallel decode (from DiffusionGemma)
DiffusionGemma (26B [[Concept-Mixture-of-Experts|MoE]], 3.8B active) generates 256-token BLOCKS in parallel
by denoising random placeholders over several passes, committing each finished
block to the [[Concept-KV-Cache|KV cache]] before starting the next — ~4x faster generation
(1000+ tok/s on H100). Verdict for [[Rion]]: **concept noted, not adoptable** —
diffusion decoding requires a from-scratch non-autoregressive pretrain with
bidirectional attention over the canvas; it is a different model class, not a
serving swap. BUT the *structural* insight is reusable in our AR world:
"commit a finished block to KV, then condition the next block on it" is
exactly the section 7 KV-cache-[[Concept-Retrieval-Augmented-Generation|RAG]] and CFO compaction pattern. If a [[Rion]] v4
ever explores non-AR generation, this is the reference design; until then it
validates that block-level KV commit is a sound primitive. Parked (v4).

### K. Multi-Token Prediction (v3 pretrain) — training efficiency + free spec-decode draft
Predict the next N tokens via small extra output heads during pretraining
(Gemma 4 ships this; DeepSeek-V3 used it). Two payoffs that hit [[Rion]]'s roadmap
at once: (1) denser learning signal per token -> training-efficiency gain,
sometimes better final loss for the same data; (2) the extra heads ARE a
built-in self-draft for speculative decoding — directly advances the Cycle 55
thread without a separate draft model. From-scratch change -> v3, not mid-run.
Pair with futureplans 8A (early-exit) — both are "the model drafts for itself."

### L. [[Concept-Quantization|Quantization]]-Aware Training (QAT) — serving-stage bookmark
Train with the serving [[Concept-Quantization|quantization]] in the loop (fake-quant in forward) so
weights learn robustness to low precision, instead of post-hoc squeezing
([[Mistral-AI|Mistral]] NeMo does this). The clean version of the FP8/INT8 serving story:
model arrives already good at 4-8 bit instead of taking a quality hit at
export. Slots into the serving stack alongside upgrades.md "FP8 serving";
revisit when the 500M serving runtime is built.

### J. Latent / Continuous Reasoning (research, post thought-span) — parked
"Chain of continuous thought" (Coconut-style): loop the last hidden state back
as input for a few steps, reasoning in hidden-state space BEFORE committing a
token — i.e. the section 4.1 thought-span idea WITHOUT spending output tokens.
High value at 500M where every decode token is expensive, but a more radical
bet than trained thought-spans. Revisit only after the trained thought-span
[[Concept-Supervised-Fine-Tuning|SFT]] (Q5.3) gives a baseline to compare against.
