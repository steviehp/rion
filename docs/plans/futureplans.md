# Future Plans & Training Optimization

This document outlines the roadmap for accelerating the training loop, resolving hardware-specific bottlenecks on Windows, and scaling the Rion Transformer up to the 1B parameter target.

> ## Status Review (Updated 2026-12-08)
> | Section | Status |
> | :--- | :--- |
> | 1. Triton / Linux Compile | **✅ UNBLOCKED (2026-12-08)** — RTX PRO 2000 Blackwell (16 GB) moved to a dedicated **CachyOS Linux** ZBook via M.2/OCuLink eGPU (`--gpu "pro 2000"`). Native Linux Triton + `torch.compile` work out of the box; per-block compilation added for `--badam` so block switches don't trigger 66 recompiles. (`triton-windows` also available on the Windows 5070 Ti rig). |
> | 2. Asymmetric Multi-GPU | **PARKED (Hardware Split)** — Cards now live in separate machines (5070 Ti in Windows desktop; PRO 2000 Blackwell on CachyOS eGPU worker for 24/7 background training). |
> | 3. Memmap + Low-VRAM I/O | **✅ DONE** — `uint16` memmap zero-RAM sampling + 512-token chunked cross-entropy (`return_logits=False`, saves ~1 GB VRAM at `ctx=4096`) + fixed 6.8 GB `--resume` host-RAM leak in `pretrain_500m.py`. |
> | 4. FP8 & All-Layer 4B Training | **WIRED, READY TO BENCHMARK ON CACHYOS** — `--fp8` (`torchao` `Float8Linear`, skipping weight-tied `lm_head`), `--optimizer apollo` (`apollo-torch` rank-1 APOLLO-Mini for all-66-layer updates in 16 GB), and `--ckpt-every N` wired into `cycles/pretrain_500m.py`. See **Section 9** below. |
> | 5. Vault integration | **Mostly done** (indexer, retrieval gate, `MeshOps` grounded graph edits, `run_rag` chat). Remaining: optional `watchdog` live re-index monitor. |
> | 6. Cycles 35-39 | **✅ ALL COMPLETED** — see `docs/logs/TRAINING_LOG.md`. |
> | 9. 2026-12 Roadmap (4B Speed & Sample Efficiency) | **ACTIVE NEXT** — CachyOS eGPU throughput sweep (`--compile`, `--ckpt-every 2`, `APOLLO-Mini`, `torchao` FP8), Liger/CCE Triton fusions, and `modded-nanogpt` / NorMuon sample-efficiency upgrades. |


---

## 1. Speeding Up Training (The Triton/Windows Bottleneck)

During our initial tests, `torch.compile()` failed with a `TritonMissing` error. Triton (the compiler backend for PyTorch Inductor) does not ship natively on Windows.

### Solution A: Migration to WSL2 (Recommended)
* **What**: Run the training script inside Windows Subsystem for Linux (WSL2) with Ubuntu.
* **Why**: WSL2 has full native access to both the RTX 5070 Ti and the RTX PRO 2000 Blackwell. In Linux, Triton is supported natively out-of-the-box.
* **Impact**: Enabling `torch.compile()` will fuse attention and normalization layers, yielding a **30% to 50% training speedup**.

### Solution B: Community Triton Builds for Windows
* **What**: Install community-compiled wheels of Triton for Windows (e.g., `pip install triton-windows`).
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

## 5. Live-Learning Obsidian Vault Integration

Once the core model is trained, we will implement the dynamic retrieval interface.

### Roadmap:
1. **Directory Monitor**: A background python service using `watchdog` to listen for `.md` file updates in your Obsidian vault.
2. **FAISS Vector Index**: A lightweight, local vector store that encodes your notes into 384-dimensional embeddings (using `all-MiniLM-L6-v2`).
3. **Retrieval Gating**: A prompt template wrapper that queries the index and injects the retrieved context into the LLM context window at runtime, creating a **private, live-updating personal assistant**.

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
* **Objective**: Eliminate precision overheads by implementing native BFloat16 and FP8 training sweeps on Blackwell.
* **Key Tasks**:
  * Benchmark training step speed with and without PyTorch's `GradScaler` in BFloat16.
  * Integrate Transformer Engine or MS-AMP to run training in FP8, evaluating dynamic scaling bounds to prevent underflow during regrowth.

### Cycle 39: Gated Index Realignment & Projection Layers
* **Objective**: Mitigate hidden state alignment drift between the training model's representations and the static $k$NN database keys.
* **Key Tasks**:
  * Compare periodic re-indexing schedules against training a lightweight linear projection layer to map live hidden states back to static database coordinates.
  * Validate retrieval accuracy retention over long training epochs.


---

## 7. KV-Cache RAG: Retrieval Directly Into the Cache (post-500M)

**The idea (2026-06-10, inspired by MiniMax M3's MSA)**: MSA's index branch
selects relevant KV blocks from a long context; Rion's equivalent is selecting
**pre-encoded vault chunks from a persistent KV store** — retrieval that skips
prefill entirely. Today `run_rag.py` re-prefills retrieved chunk text every
turn; instead, encode every vault chunk ONCE, store its KV block on disk
(Cycle 26 `.kvc` machinery), and at query time gather the top-k blocks
straight into the serving cache.

**Mapping**: index branch = MiniLM vault search (already exists);
sparse branch = standard attention over gathered blocks; block store =
hot/warm/cold KV tiers already specced in architectural_brainstorming.md.

**The three problems and their answers:**
1. **RoPE positions**: cached keys are rotated for their encoding position.
   RoPE rotations compose — re-rotate a cached K from position p to p+delta
   with one elementwise complex multiply at load time. Alternatively, encode
   chunks at canonical template slot offsets (the chat template is fixed).
2. **Isolation approximation**: chunks encoded alone never attended to the
   system prompt (CacheBlend-style approximation). Fix it at the root:
   **run the 500M RAG SFT with chunk-isolated encoding in the fixed layout**
   so the model is trained on exactly this distribution. This is a data-builder
   decision that must be made BEFORE the 500M fine-tune.
3. **Storage**: ~123 KB/token at 500M -> ~19 MB per 150-token chunk, ~19 GB
   per 1,000 chunks. NVMe-resident, LRU-cached in VRAM/RAM (warm tier).

**Payoff**: near-zero time-to-first-token (no per-turn context prefill), and
retrieval k becomes nearly free — top-10 chunks instead of top-3 within the
same latency budget. A coherence lever disguised as a speed lever.

**Dependencies**: 500M pretrain complete -> SFT layout decision (item 2) ->
prototype cycle. Related literature: TurboRAG, CacheBlend.

---

## 8. Inspiration Register (2026-06-10 brainstorm)

Ideas scavenged from the current landscape, filtered for thesis fit. Common
thread: Rion's existing math (entropy gates, importance scores, retrieval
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
product-key memory). Sits exactly in Rion's gap: denser than weights, faster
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

### E. MoE Router as Learned Capacity Selection — v4 thought, parked
Token-level expert routing is the industry's answer to bottleneck #4, and the
C-Suite hiring metaphor is literally a router. Heavy engineering for modest
gains at 500M-class single-GPU scale; revisit at 1B+ or post-WSL2.

### F. Mini-Dynamo: Prefill/Decode Disaggregation for the C-Suite (post-500M)
NVIDIA Dynamo (GA 2026-03) productionizes three ideas already in Rion's docs:
KV Block Manager = our hot/warm/cold KV tiers (validates section 7); KV-aware
routing = Cycle 26 per-specialist .kvc hot-loading; disaggregated
prefill/decode = the Mouth-Stomach partition as infrastructure. The steal:
when the C-Suite serves many concurrent agent calls, dedicate one GPU to
prefill and the other to decode, shipping KV blobs (~126 MB at 500M/1024ctx)
via direct CUDA peer copies over PCIe (NOT Gloo TCP -- that was the Cycle 50
failure mode; direct D2D transfers run at PCIe rates, ~30-60 ms per blob).
Eliminates prefill-interrupts-decode latency spikes under agent load.
Prototype after the 500M SFT, alongside section 7.
**VALIDATED (Cycle 56, 2026-06-10)**: direct/staged CUDA copies measure
5.4-5.6 GB/s between the two cards (~13x Gloo TCP) — full 126 MB KV handoff
= 23 ms, per-chunk loads 5-7 ms. Both 8F and section 7 are bus-feasible.
Bonus: a hand-rolled staged all-reduce at this rate would also revive
asymmetric DDP on native Windows (~15-18% overhead) — optional Cycle 57.


### G. TurboQuant Compression for the kNN-LM Datastore
Google's TurboQuant (ICLR 2026; open-source `turbovec`, Rust + Python
bindings): 2-4 bits/dim vector quantization with NO learned codebooks, ~92%
memory reduction, faster than FAISS FastScan. Wrong tool for the vault index
(a few MB), right tool for the kNN-LM datastore: per-token hidden states at
1280-dim fp32 make a 10M-token store 51 GB; at 4 bits/dim it is ~6.4 GB and
RAM-resident. Lifts the Cycle 44 scale ceiling (200k entries) by 10-100x.
Codebook-free design composes with the Cycle 44/45 no-re-indexing result.
Slot into the kNN-LM logit-blend build (post-500M).

### H. Adaptive Thinking — dynamic reasoning depth (from Nex-N2-Pro)
Nex-N2-Pro's headline trick: the model decides *per query* whether and how
deeply to think — quick actions answer immediately, hard ones trigger
extended reasoning. Reported 30-50% fewer thinking tokens vs always-on
reasoning at no quality loss. This is NOT a new idea for Rion — it is the
*output-side* twin of two things already validated here:
  - Cycle 55 proved intermediate-layer ENTROPY cleanly separates easy tokens
    (98.8% draftable) from hard ones. The same signal gates reasoning depth.
  - Cycle 34's EMA-entropy trigger already does dynamic gating on the
    training side.
Concrete plan for the thought-span SFT (plan s4.1): train the model to emit
`### Thought:` ONLY when first-token prediction entropy over the answer slot
exceeds a threshold; below it, answer directly. One model, no router — the
gate is the model's own confidence. Folds adaptive-thinking into the existing
SFT at zero extra architecture. Build with the thought-span work, post-500M.

### I. Block Autoregressive Diffusion — parallel decode (from DiffusionGemma)
DiffusionGemma (26B MoE, 3.8B active) generates 256-token BLOCKS in parallel
by denoising random placeholders over several passes, committing each finished
block to the KV cache before starting the next — ~4x faster generation
(1000+ tok/s on H100). Verdict for Rion: **concept noted, not adoptable** —
diffusion decoding requires a from-scratch non-autoregressive pretrain with
bidirectional attention over the canvas; it is a different model class, not a
serving swap. BUT the *structural* insight is reusable in our AR world:
"commit a finished block to KV, then condition the next block on it" is
exactly the section 7 KV-cache-RAG and CFO compaction pattern. If a Rion v4
ever explores non-AR generation, this is the reference design; until then it
validates that block-level KV commit is a sound primitive. Parked (v4).

### K. Multi-Token Prediction (v3 pretrain) — training efficiency + free spec-decode draft
Predict the next N tokens via small extra output heads during pretraining
(Gemma 4 ships this; DeepSeek-V3 used it). Two payoffs that hit Rion's roadmap
at once: (1) denser learning signal per token -> training-efficiency gain,
sometimes better final loss for the same data; (2) the extra heads ARE a
built-in self-draft for speculative decoding — directly advances the Cycle 55
thread without a separate draft model. From-scratch change -> v3, not mid-run.
Pair with futureplans 8A (early-exit) — both are "the model drafts for itself."

### L. Quantization-Aware Training (QAT) — serving-stage bookmark
Train with the serving quantization in the loop (fake-quant in forward) so
weights learn robustness to low precision, instead of post-hoc squeezing
(Mistral NeMo does this). The clean version of the FP8/INT8 serving story:
model arrives already good at 4-8 bit instead of taking a quality hit at
export. Slots into the serving stack alongside upgrades.md "FP8 serving";
revisit when the 500M serving runtime is built.

### J. Latent / Continuous Reasoning (research, post thought-span) — parked
"Chain of continuous thought" (Coconut-style): loop the last hidden state back
as input for a few steps, reasoning in hidden-state space BEFORE committing a
token — i.e. the section 4.1 thought-span idea WITHOUT spending output tokens.
High value at 500M where every decode token is expensive, but a more radical
bet than trained thought-spans. Revisit only after the trained thought-span
SFT (Q5.3) gives a baseline to compare against.

---

## 9. CachyOS eGPU Worker & 4B Acceleration Plan (Added 2026-12-08)

### Context & Hardware Setup
- **Why the August `rion-4b-healed` (`3.46B`, `ctx=4096`) run stalled at step `25,960 / 150,000`:** On Windows (without `torch.compile`, full `(4096 × 32000)` logits allocation, full 66-layer checkpointing, and unfused optimizer steps), the 70W RTX PRO 2000 Blackwell ran at `~1,208 tok/s` (~23 days wall-clock).
- **New hardware layout:**
  - **Main Windows rig:** RTX 5070 Ti (16 GB) kept free for interactive dev, benchmarks, and serving.
  - **Dedicated Linux training worker:** HP ZBook running **CachyOS Linux**, connected to the **RTX PRO 2000 Blackwell (16 GB)** over an M.2 NVMe / OCuLink eGPU adapter (`--gpu "pro 2000"`).
  - **Why M.2 x4 eGPU doesn't bottleneck training:** Weights, activations, gradients, and optimizer states stay 100% resident inside the PRO 2000's 16 GB VRAM. Only `(1, 4096)` token IDs (~32 KB) cross PCIe per microbatch. Because the laptop display runs on the internal GPU, 100% of the PRO 2000's 16.3 GiB VRAM is free, and CachyOS provides native Linux Triton + `torch.compile()` out of the box.

### Shipped Baseline Upgrades (`2026-12-08`, wired in `src/rion_transformer.py` & `cycles/pretrain_500m.py`)
1. **Chunked Cross-Entropy (`return_logits=False`, 512-token chunks):** Computes `lm_head` + cross-entropy in 512-token slices instead of materializing `(4096 × 32000)` logits at once (~1+ GB peak VRAM saved; verified bit-accurate `loss_diff = 4.8e-7`).
2. **Selective Gradient Checkpointing (`--ckpt-every N`):** Checkpoints every $N$-th block (`--ckpt-every 2` skips recomputing half the blocks during backward for ~15–20% higher throughput using the freed VRAM).
3. **BAdam-Safe Per-Block `torch.compile()`:** Under `--compile --badam`, compiles each `TransformerBlock` individually (with `cache_size_limit >= 256`) so BAdam's 100-step block switches only hit 2 cached states (active vs. frozen) instead of triggering 66 whole-model recompilations.
4. **Fused CUDA `AdamW` + Active-Only `clip_grad_norm_` + 6.8 GB `--resume` RAM Fix:** Enabled `fused=True` on CUDA `AdamW`, filtered `clip_grad_norm_` to active parameters only, and freed the header-probe checkpoint copy in `main()` before `train_single()` loads weights.
5. **All-Layer Low-VRAM Training (`--optimizer apollo`):** Wired `apollo-torch` (`APOLLO-Mini`, rank-1 random-projection gradient scaling) so all 66 layers of `rion-4b` can update every step in ~SGD-level optimizer VRAM instead of freezing 65/66 blocks under BAdam.
6. **Blackwell FP8 Linear Training (`--fp8`):** Wired `torchao.float8.convert_to_float8_training` across all 16-aligned transformer linear layers while keeping `lm_head` in `bf16` to preserve `tok_emb` weight tying.

### Next Experiments to Build Off

#### 9A. CachyOS Throughput & Loss-Per-Hour Sweep (First Run on the ZBook Worker)
Resume from `checkpoints/rion-4b-healed/step_25000.pt` for 200 timed steps each (after compile warmup) and record both **`tok/s`** and **validation loss drop per wall-clock hour**:
1. **Baseline compiled BAdam:** `--badam --compile --ckpt-every 2`
2. **All-layer APOLLO-Mini:** `--optimizer apollo --compile` (test `--ckpt-every 1` vs `2` for peak VRAM fit; if `6.5 GiB` weights + `6.5 GiB` grads pushes close to 16 GiB, fuse backward+step via `register_post_accumulate_grad_hook` so peak grad memory drops from `6.5 GiB → 0.1 GiB`!).
3. **Blackwell FP8 / MXFP8 (`torchao`):** Add `--fp8` on top of the winner (`pytorch/ao` — check `Float8LinearConfig` / Blackwell MXFP8 block-32 recipes on `compute_cap 12.0`).

#### 9B. Single-Pass Triton Kernel Fusions (`Liger-Kernel` & `Cut-Cross-Entropy`)
- **Repos:** [`linkedin/Liger-Kernel`](https://github.com/linkedin/Liger-Kernel) and [`apple/ml-cut-cross-entropy`](https://github.com/apple/ml-cut-cross-entropy).
- **What to build:** Swap Python-loop chunked cross-entropy for `LigerFusedLinearCrossEntropyLoss` (or Apple's `linear_cross_entropy`) and optionally drop in Liger's Triton-fused `RMSNorm`, `RoPE`, and `SwiGLU`.
- **Why:** Eliminates intermediate HBM reads/writes inside each of the 66 blocks (~20% throughput lift + up to 50–60% lower activation memory, freeing enough VRAM on 16 GB to push `--ckpt-every 3` or `4`).

#### 9C. `modded-nanogpt` Sample-Efficiency Stack (Cut Steps Needed, Not Just Step Time)
- **Repos:** [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) and [`KellerJordan/Muon`](https://github.com/KellerJordan/Muon).
- **What to steal:**
  1. **Low-VRAM / Layer-wise Muon (or `NorMuon` + 8-bit momentum buffer):** Muon converges in ~1.5× fewer tokens than AdamW and only stores **one** momentum buffer per 2D matrix. Quantizing Muon's single momentum buffer to `bf16` or `int8` (or stepping layer-wise in backward hooks) lets all 66 layers of `rion-4b` train with Muon inside 16 GB VRAM.
  2. **QK-Norm + U-Net Value/Residual Skip Connections + FlexAttention Sliding Windows:** For a future `v3` architecture or long-context continual pretrain, sliding-window FlexAttention (`window=1024` on most layers, full `4096` every 4th layer) cuts 4k attention cost while keeping full-window reasoning.

#### 9D. Post-Heal Validation, 4k `<thinking>` SFT, and Breathe-Cycle Pruning
Once `rion-4b-healed` converges on `data/pretrain_v2`:
1. Fine-tune on the `rion-500m-rag-mt2` multi-turn + tool + `<thinking>` SFT mix at native `4096` context (where `<thinking>` finally has a 500+ token reasoning budget instead of 12 words).
2. Run `cycles/cycle79_error_taxonomy.py` head-to-head against `rion-500m-rag-mt2` (especially multi-hop / comparison / Warm-memory recall where 500M plateaued).
3. Run **Breathe-Cycle structured pruning** (`t0` early checkpoints at steps `1000 / 2000 / 4000` are already saved in `checkpoints/rion-4b-healed/`) to test whether the healed `3.46B` circuits compress cleanly down into a fast `1B–1.5B` deployment model ($C_{\text{learn}} \gg C_{\text{store}}$).
4. **Laptop "Shitbox" Benchmark:** Benchmark the finished `500M` (and pruned `1B`) model directly on the ZBook's internal 4 GB laptop GPU (`fp16` + `torch.compile`) with the eGPU unplugged to publish an end-to-end `<2 GB VRAM` offline RAG benchmark in `README.md`.


#### 9E. Code in the Mix, Tested Properly (Cycle 107, queued 2026-12-13)
Cycle 106 found code made every mix worse (rag, wiki, QA and math loss; 10 of 10 mixes, clearly so at 20–30% and at 100M), so the 500M mix has **no code** for now. Steve: "we need more research before we teach how to code." But Cycle 106 only tested from-scratch pretraining on 25M/100M models for 12M tokens, judged by loss. These five tests decide whether code ever comes back:
1. **Tasks, not loss (do first; it's needed by all the others).** Build a small task eval: multi-step arithmetic word problems, follow-the-steps procedures, tool-call format (the `calc` call), and "which came first" comparisons. Score accuracy, not loss. Cycle 106 kept only scores, not the models (checked 2026-12-13), so retrain 0%, 5% and 10% at 100M (2 seeds) and save the checkpoints this time.
2. **Late code instead of early.** Same 100M base, no code until the last ~20% of tokens, then 5–10% code (an annealing phase). Compare with code-from-the-start and no code at all, on the task eval and rag loss.
3. **Explained code.** Swap raw code for code with explanations (commented functions, textbook-style examples, notebooks) at the same 5%. Gains reported in the literature tend to come from this kind of data, not raw repositories.
4. **Scale and length.** If 1–3 show any gain, repeat the best arm at 500M with a longer run (≥50M tokens) on the PRO 2000, once the heal and post-heal steps leave it free. 25M/100M at 12M tokens may be too small to show a reasoning benefit.
5. **Fine-tune instead of pretrain.** Give the healed 4B a small code + tool-use LoRA and check the task eval before and after, plus Cycle 79/100 RAG accuracy, to make sure nothing it already knows gets worse.
- **Rules:** same strictness as Cycle 106 (≥2–3 seeds, paired t-test at 95% and ≥0.01, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). The T2000 runs 1–3 after Cycle 105 phase D finishes. Never on GPU 1 while the heal or the post-heal autopilot runs.
- **Ships only if:** code wins on the task eval and doesn't make rag loss or Cycle 100 accuracy worse.

---

## 10. 2026 Open-Source Gems Worth Stealing (Added 2026-12-08)

Curated from current GitHub repos and papers — filtered strictly for **single-16GB-GPU speed**, **small-model reasoning**, and **local markdown RAG** (no datacenter-only fluff).

### Tier 1: Cut `rion-4b` Healing Time From Weeks to Hours/Days

1. **Heal With Teacher Logits Instead of Raw Text (`40×` Fewer Tokens) — [`NVlabs/Minitron`](https://github.com/NVlabs/Minitron)**
   - **Plain English:** Right now `rion-4b-healed` is trying to teach 1.44B blank weights from scratch using raw text next-word prediction (~2.5B tokens = weeks). NVIDIA's Minitron team showed that if you instead train the stretched/pruned model to match the **top-k probability distribution (KL divergence on logits)** of a teacher model, it heals in **up to 40× fewer tokens** (~50M–150M tokens instead of billions).
   - **How to use in Rion:** Pre-save top-64 teacher logits on a small slice of `data/pretrain_v2` (using either `rion-500m` to anchor existing behavior or an open 4B/8B teacher on the 5070 Ti), then run distillation on the PRO 2000 in under a day.

2. **Delete the 6.5 GB Gradient Buffer via Backward Hooks — [`OpenLMLab/LOMO`](https://github.com/OpenLMLab/LOMO) (`pip install lomo-optim`)**
   - **Plain English:** The main reason all 66 layers of `rion-4b` barely fit in 16 GB without BAdam is that PyTorch normally holds `6.5 GB` of weights *plus* `6.5 GB` of gradients in VRAM at the same time before calling `optimizer.step()`. `LOMO` / `AdaLOMO` attaches a PyTorch backward hook so the instant layer `i`'s gradient is computed, it updates layer `i`'s weights right there and frees the gradient immediately.
   - **Payoff:** Peak gradient VRAM drops from **`6.5 GB → ~0.1 GB`**, letting **all 66 layers train on every step** comfortably inside 16 GB (pairs cleanly with `APOLLO-Mini` too).

3. **One-Line "Cautious" Optimizer Mask (`~1.3×–1.47×` Faster Convergence, `0` Extra VRAM) — [`kyleliang919/C-Optim`](https://github.com/kyleliang919/C-Optim)**
   - **Plain English:** Momentum sometimes keeps pushing weights in the old direction even after the current batch's gradient says "stop, go the other way." Cautious AdamW / Cautious Muon adds a 3-line check: only apply the optimizer update `u` on weights where `u * grad > 0` (they agree on direction), zero out conflicting ones, and rescale by `u.numel() / (mask.sum() + 1)`.
   - **How to use in Rion:** Drop 3 lines straight into `Muon.step()` in `cycles/pretrain_500m.py` — zero extra memory, free convergence boost.

4. **Blackwell `sm_120` Kernel Reality Check — [`thu-ml/SageAttention`](https://github.com/thu-ml/SageAttention) & [`unsloth/unsloth`](https://github.com/unsloth/unsloth)**
   - **Trap to avoid on CachyOS:** Both the RTX 5070 Ti and RTX PRO 2000 Blackwell use consumer/workstation Blackwell compute capability **`sm_120`**. Standard `flash-attn` v2 source builds frequently segfault `nvcc` on `sm_120` backward kernels — don't waste an evening compiling `flash-attn` v2 from source.
   - **What works natively on `sm_120`:** PyTorch's built-in cuDNN `F.scaled_dot_product_attention` / `FlexAttention`, **`SageAttention`** (`sm_120` quantized attention kernels, 2–5× faster than SDPA), and **`Unsloth` / `TorchAO`** `MXFP8` & `NVFP4` kernels (`TORCH_CUDA_ARCH_LIST="12.0"`).

5. **Stop Cross-Document Attention Bleed at `ctx=4096` — [`huggingface/smollm`](https://github.com/huggingface/smollm) (SmolLM3 Recipe)**
   - **Plain English:** Random 4096-token slices from `train.bin` pack multiple unrelated articles together, so article #2 wastes attention heads looking back at article #1 across `<eos>`. SmolLM3 added **intra-document masking** (resetting attention at `<eos>` boundaries via PyTorch `FlexAttention`) plus **dropping RoPE on every 4th layer (NoPE)** — improving long-context stability at virtually zero compute cost.

---

### Tier 2: Architecture Gems Aligned With Rion's "Tiny Core, Big Brain" Thesis

6. **Loop Shared Layers Instead of Stacking 66 Layers — [`seal-rg/recurrent-pretraining`](https://github.com/seal-rg/recurrent-pretraining) (`Huginn-3.5B`)**
   - **Plain English:** Instead of storing 66 unique layers in VRAM (`6.9 GB`), Huginn uses an entry block, a **shared middle core that loops 4 to 32 times in hidden space**, and an exit block. Easy tokens loop 2–4 times; hard reasoning tokens loop 16–32 times *without* printing slow `<thinking>` text tokens.
   - **Why it fits Rion (`v3` candidate):** Reuses `Cycle 55`'s entropy gate directly — tiny `<1 GB` VRAM footprint, variable "thinking depth" per token at runtime.

7. **Zero-VRAM Hashed Fact Lookup Tables in CPU RAM — [`deepseek-ai/Engram`](https://github.com/deepseek-ai/Engram) & [`AutoArk/TinyEngram`](https://github.com/AutoArk/TinyEngram)**
   - **Plain English:** DeepSeek validated Rion's exact philosophy in 2026: early Transformer layers waste capacity reconstructing common names/phrases. `Engram` hashes local word $n$-grams in **$O(1)$ time** into a massive static embedding table sitting in **system RAM or NVMe** (0 GPU VRAM) and gates the lookup straight into the residual stream.

8. **4-Token Conv1d "Canon Layers" for Small-Model Reasoning — [`facebookresearch/PhysicsLM4`](https://github.com/facebookresearch/PhysicsLM4)**
   - **Plain English:** Zeyuan Allen-Zhu's *Physics of Language Models Part 4* showed that adding tiny depthwise 1D causal convolutions (`kernel_size=4`, `<0.1%` extra params) inside Transformer blocks dramatically upgrades multi-hop reasoning and local token composition in small models.

---

### Tier 3: Instant Wins for `run_rag.py` & `rion_memory/` (No Retraining Needed!)

9. **1-Call Multi-Hop Vault Search via Personalized PageRank — [`OSU-NLP-Group/HippoRAG`](https://github.com/OSU-NLP-Group/HippoRAG)**
   - **Plain English:** `rion_memory/` *already* has **1,402 `[[wikilink]]` edges** (`src/mesh_ops.py`), yet `VaultRetriever` in `run_rag.py` currently scores chunks with flat cosine similarity only. HippoRAG seeds **Personalized PageRank** from the top cosine matches and walks the graph links in ~1 millisecond of NumPy/PyTorch matrix math.
   - **Why this is a huge quick win for Rion:** `Cycle 77` proved 3-call agentic search was `3×` slower and worse than 1-call RAG. Adding a 20-line PageRank walk over `rion_memory/`'s existing `[[wikilinks]]` gives **multi-hop retrieval inside the existing single `0.18s` RAG call** — zero retraining required!

10. **Solved RoPE Stitching for Pre-Cached Vault Chunks — [`MooreThreads/TurboRAG`](https://github.com/MooreThreads/TurboRAG), [`YaoJiayi/CacheBlend`](https://github.com/YaoJiayi/CacheBlend) ([`LMCache`](https://github.com/LMCache/LMCache)), & [`Pleias/Pleias-RAG-Library`](https://github.com/Pleias/Pleias-RAG-Library)**
    - **Plain English:** Reference implementations for **Section 7 (KV-Cache RAG)** above: `TurboRAG` and `CacheBlend` solve the RoPE position-collision bug when stitching pre-saved `.kvc` vault chunks together (re-indexing RoPE positions + recomputing only the ~15% highest-cross-attention tokens for `3×–8×` faster time-to-first-token). Meanwhile, `Pleias-RAG-350M` open-sourced the exact training trace structure that gets a **350M** model to quote sources and say *"I don't know"* reliably.

---

### Tier 4: Viral ML X / Twitter & `r/LocalLLaMA` Indie-Builder Hacks

11. **Kill the GPU BERT Encoder — `500×` Faster Static CPU Embeddings (`0 MB` VRAM) — [`MinishLab/model2vec`](https://github.com/MinishLab/model2vec) (`pip install model2vec`)**
    - **Plain English:** Right now `run_rag.py` loads `SentenceTransformer("all-MiniLM-L6-v2")` onto the GPU and runs a full BERT forward pass on every user question. `model2vec` distills `all-MiniLM-L6-v2` (in ~30 seconds on a CPU!) into a tiny ~8–30 MB Rust-backed token vector lookup (`minishlab/potion-base-8M`).
    - **Payoff for Rion:** Encodes queries in **microseconds on CPU**, uses **0 MB of GPU VRAM** (huge for the 4 GB laptop benchmark), and re-indexes the entire `rion_memory/` vault almost instantaneously.

12. **`2×–4×` Faster RAG Generation With ZERO Draft Model — [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)**
    - **Plain English:** In `upgrades.md`, speculative decoding was **BLOCKED** waiting on retraining a v2-tokenizer `125M` draft model. **Prompt Lookup Decoding (PLD)** skips having a draft model completely: in RAG, 60–80% of multi-word names, dates, and phrases in the answer already appear verbatim in the retrieved vault chunks inside the prompt! PLD does a microsecond string match against the prompt to guess the next 5–10 tokens and verifies them in **one parallel forward pass** of Rion.
    - **Payoff for Rion:** **100% mathematically identical output**, **0 extra VRAM**, **30 lines of Python** in `RionTransformer.generate()`, and `2×–4×` faster replies (especially big when serving `rion-4b`).

13. **Turn the 70W CachyOS eGPU Box Into an Overnight Autonomous Lab — [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch)**
    - **Plain English:** Andrej Karpathy's viral 2026 single-GPU repo automates the exact workflow behind Rion's `cycles/` folder: lock a read-only evaluator (`cycle79` or `val_bpb`), give a coding agent a `program.md` taste file + mutable `train.py`, and let it run **time-boxed 5-minute single-GPU experiments all night** — auto-committing changes that improve val loss and `git revert`-ing anything that loses or adds ugly complexity.

14. **Fix Cycle 77's Agentic Search Failure in ~2 Hours With 1-GPU GRPO — [`PeterGriffinJin/Search-R1`](https://github.com/PeterGriffinJin/Search-R1) & [`Alibaba-NLP/ZeroSearch`](https://github.com/Alibaba-NLP/ZeroSearch)**
    - **Plain English:** In `Cycle 77`, SFT-trained 3-call Think-Search-Think (`TST`) lost to 1-call RAG because SFT only teaches the model to *imitate* search formatting, not *which* query actually retrieves the right note or *when* searching hurts. `Search-R1` trains small `0.5B–3B` models with **critic-free GRPO** (no second value model in VRAM) + **retrieved-token loss masking** (gradients only apply to model-generated tokens, never pasted chunks) using simple exact-match outcome rewards (`+1` right answer, small penalty for wasted search calls). With Rion's sub-millisecond local vault, 500M GRPO rollouts run on a single 16 GB GPU in **1–2 hours**.

15. **2-Line Attention-Sink Killer (NeurIPS Best Paper) — [`qiuzh20/gated_attention`](https://github.com/qiuzh20/gated_attention)**
    - **Plain English:** Standard softmax attention dumps unused probability onto token 0 ("attention sinks"), creating massive activation spikes (`1000+`) that wreck `FP8` training and `4-bit` quantization. The Qwen team won NeurIPS Best Paper by adding **one query-dependent sigmoid gate right after SDPA** (`attn_out = attn_out * sigmoid(W_g(x))` before `out_proj`, shipped in `Qwen3-Next`). Kills attention sinks completely, smooths activations for FP8/INT4, and tolerates higher learning rates.

16. **Noise-Canceling RAG Attention & Hypersphere `4×–20×` Step Speedup — [`NVIDIA/ngpt`](https://github.com/NVIDIA/ngpt) & [`kyegomez/DifferentialTransformer`](https://github.com/kyegomez/DifferentialTransformer)**
    - **Differential Attention (Microsoft):** Computes `softmax(Q1 K1) - λ softmax(Q2 K2)` to cancel common-mode "attention noise" like noise-canceling headphones — specifically lethal against **RAG distraction** (when 1 good vault chunk is surrounded by 2 irrelevant chunks, Rion's #1 remaining error bucket in `Cycle 79`!).
    - **NVIDIA `nGPT`:** Keeps all embeddings, weights, and hidden vectors unit-normalized on a hypersphere; converged in **4× to 20× fewer training steps** on nanoGPT-scale runs.

17. **Multi-Lane Residual Streams (`mHC`) & Normalization-Free `DyT` / `Derf` — [`lucidrains/hyper-connections`](https://github.com/lucidrains/hyper-connections), [`jiachenzhu/DyT`](https://github.com/jiachenzhu/DyT), [`zlab-princeton/Derf`](https://github.com/zlab-princeton/Derf)**
    - **DeepSeek `mHC` (Manifold-Constrained Hyper-Connections):** Replaces the single residual stream with 2–4 parallel streams mixed by Sinkhorn-projected doubly-stochastic matrices (spectral norm $\le 1$, zero gradient explosion at 66+ layers).
    - **Meta `DyT` / Princeton `Derf`:** Replaces `RMSNorm`'s cross-channel mean-square reduction with a pure elementwise `tanh(α * x)` or `erf(α * x)` — faster kernels, no `rms_eps` width-scaling edge cases.

18. **Test-Time Surprise Memory (The Inference Twin of Rion's Equation 3) — [`lucidrains/titans-pytorch`](https://github.com/lucidrains/titans-pytorch) & [`facebookresearch/blt`](https://github.com/facebookresearch/blt)**
    - **Google `Titans`:** Updates a tiny neural fast-weight memory *live at inference time* using gradient descent driven by **prediction surprise** — literally Rion's `Equation 3` memory-gating rule flipped from training time to live conversation memory (a futuristic upgrade path for `src/memory.py`'s Warm/Cold tiers).
    - **Meta `BLT` (Byte Latent Transformer):** Drops fixed BPE/SentencePiece vocabularies entirely and groups raw bytes dynamically using **local prediction entropy** (spending compute only where entropy spikes — matching Rion's `Cycle 34` / `Cycle 55` entropy routing!).

---

### Tier 5: "N64 Game Cartridges" & Offline Dreaming Over `rion_memory/`

19. **Compress the Entire Vault Into a Few-MB KV "Game Cartridge" (`26×` Throughput) — [`HazyResearch/cartridges`](https://github.com/HazyResearch/cartridges)**
    - **Plain English:** Takes `Section 7 (KV-Cache RAG)` to its logical extreme. Instead of retrieving 3 separate markdown chunks per question, Stanford's Hazy Research freezes the LLM weights, runs offline **"self-study"** (generating synthetic multi-hop Q&A over a folder of notes/code), and trains a tiny **~512-token KV-cache prefix file (`vault.cartridge`, just a few MB)** that holds the compressed knowledge of the *entire* folder.
    - **Why this is wild for Rion:** Snap `companies.cartridge` or `codebase.cartridge` straight into Rion's KV cache at startup like an N64 cartridge — `0` retrieval latency, **26× higher throughput**, and multi-hop facts across notes are already baked together inside the cartridge without touching Rion's base weights.

20. **(DONE v0.24.0: many-note answers worked out from company facts while idle; model-written dreams wait for a free GPU) Let Rion "Dream" Over Your Notes While Your PC Is Idle (`5×` Less Live Compute, `+13–18%` Accuracy) — [`letta-ai/sleep-time-compute`](https://github.com/letta-ai/sleep-time-compute)**
    - **Plain English:** Instead of forcing a small 500M model to figure out hard comparisons and multi-note connections on the clock in `180 ms`, **Sleep-Time Compute** runs in the background whenever the machine is idle (or whenever a note in `rion_memory/` changes). It anticipates follow-up/comparison questions, pre-computes verified answers and graph links (guarded by `src/mesh_ops.py`!), and indexes them so live chat turns a hard multi-step reasoning problem into an instant lookup.

---

### Tier 6: Zero-Training Free IQ, `5×` Decode Speed & `~150 MB` Compression

21. **Swap `top_k=50` for `Min-p` + `DRY` + `XGrammar-2` (Instant IQ & 100% Valid Tools, Zero Retraining) — [`mlc-ai/xgrammar`](https://github.com/mlc-ai/xgrammar)**
    - **Plain English:** Right now `RionTransformer.generate()` (`src/rion_transformer.py:543`) uses `top_k=50` — which still leaves 49 wrong tokens in the roulette wheel even when Rion is 98% sure of a date or name!
      - **`Min-p` (`min_p=0.05`, 4 lines of PyTorch):** Cuts off any token below `5%` of the #1 token's probability. Tight and factual when confident; flexible when uncertain.
      - **`DRY` ("Don't Repeat Yourself") penalty:** Penalizes repeated *multi-word n-gram sequences* rather than single words — directly kills the small-model repetition bug diagnosed in `docs/plans/repetition_and_eos_diagnosis.md`.
      - **`XGrammar-2` (`mlc-ai/xgrammar`):** Masks invalid syntax tokens at near-zero (`<0.1 ms`) overhead so `<calc>`, `<search>`, JSON, and `MeshOps` tool calls are **100.0% guaranteed valid syntax** on the first try.

22. **Static KV Buffer + CUDA Graphs (`400–700+ tok/s` Decode) — [`pytorch-labs/gpt-fast`](https://github.com/pytorch-labs/gpt-fast)**
    - **Plain English:** Right now `RionTransformer.generate()` runs `torch.cat` to grow `k_cache` / `v_cache` by 1 token on every loop iteration. Dynamic tensor shapes block CUDA Graph capture and leave small models bottlenecked by Python kernel-launch overhead. Pre-allocating a fixed `(B, n_heads, max_seq, head_dim)` static KV buffer (`gpt-fast` style, ~25 lines) lets `torch.compile(mode="reduce-overhead")` fuse all 24 layers into **one single CUDA Graph replay** (`3×–5×` faster token streaming).

23. **(EXPORT DONE, Cycle 94: f16 exact, q8_0 near-lossless, 3–7× faster decode in llama.cpp; ParetoQ/SpinQuant not tried) Shrink `rion-500m` to `~150–280 MB` (`4×` Faster Inference, Zero Outlier Loss) — [`facebookresearch/ParetoQ`](https://github.com/facebookresearch/ParetoQ), [`facebookresearch/SpinQuant`](https://github.com/facebookresearch/SpinQuant), & `GGUF` Export**
    - **Plain English:**
      - **Direct `GGUF` / `llama.cpp` export:** Because `RionTransformer` is already `RMSNorm + RoPE + SwiGLU + tied embeddings`, a 30-line weight converter (splitting `qkv` into `q/k/v` and un-interleaving complex RoPE pairs) exports Rion straight to `.gguf` (`Q4_K_M` ≈ **280 MB** total, running at hundreds of `tok/s` even on bare laptop CPUs!).
      - **`SpinQuant` & `ParetoQ`:** Learned orthogonal rotations (`SpinQuant`) wipe out activation outliers before 4-bit quantization, while Meta's `ParetoQ` shows **2-bit QAT** (`~125 MB` for 500M!) sits on the optimal size-vs-accuracy frontier for sub-1B/3B local models with up to **4.1× faster** GPU kernels.

24. **Free Loss Drop From Checkpoints You Already Saved ("Checkpoint Soups" / LAWA) — [`arcee-ai/mergekit`](https://github.com/arcee-ai/mergekit)**
    - **Plain English:** `pretrain_500m.py` already keeps the last 3 rolling checkpoints (`step_20000.pt`, `step_22500.pt`, `step_25000.pt`). Averaging (or SLERP-merging) the last 3–5 checkpoints along the same training trajectory takes **10 seconds and 0 GPU training**, smooths out noisy gradient steps, and routinely yields a free validation perplexity drop equal to **15–25% extra training steps**.

### Tier 7: Round-3 Finds From the User's Feed (Added 2026-12-10 12:16 EST, not yet researched or audited)

Spotted in Threads/Instagram screenshots. Ideas only, no copied code: check each license before reading code. Plan and audit like round 2 in `stolen_ideas.md`.

25. **(DONE v0.16.1–v0.16.6, Cycles 103/104) Hybrid Keyword + Vector Chunk Retrieval — [`neuml/txtai`](https://github.com/neuml/txtai)**
    - **Plain English:** Rion picks chunks by embedding similarity only; BM25 is used later, when packing sentences. Fusing BM25 and dense scores at chunk-pick time should catch exact names and rare words the 384-d encoder misses. Cheap, CPU-only, testable with Cycle 100 Part A.

26. **(DONE v0.16.7) Security Pass on the Web App ("15 Ways Your Vibe-Coded App Will Get Hacked" video)**
    - **Plain English:** `rion_web.py` is reachable over Tailscale. Check prompt injection via web results and notes, upload type checks, path traversal on every file route, a rate limit on `/api/chat`, no secrets (`.env`) in git, and escaping of note and chat text in the UI.

27. **(DONE v0.21.0) Facts That Change Over Time (Temporal Knowledge Graph) — [`getzep/graphiti`](https://github.com/getzep/graphiti)**
    - **Plain English:** Memory cards already close old facts with `since`/`until`. Extend the same validity windows to facts pulled from vault notes, so "where does X work" returns the newest fact and "where did X work in 2024" still works.

28. **(DONE v0.17.0, ntfy) Phone Ping When Healing Crashes or Finishes — `termchat.app` idea**
    - **Plain English:** Have `heal_watchdog.sh` and `post_heal_autopilot.sh` send a one-line message to the phone. termchat is a third-party Rust tool (ask before installing); ntfy or the Claude app's own push notification would also do.

29. **Small Model First, Big Model When Needed (model-routing post)**
    - **Plain English:** Answer easy questions with the 500M and hand off to the 4B when retrieval confidence is low or the answer looks unsure, the same way Claude Code setups route cheap work to small models.

30. **(DONE v0.21.1 + v0.23.0: bracketed company names resolve; vault glossary widens searches with other names) Concept Map for the Vault — NVIDIA Auto Ontology**
    - **Plain English:** A glossary of aliases and definitions per entity, so questions that use a different word for the same thing still find it. Overlaps with the fact store and Cycle 88; maybe later.

31. **(DONE v0.27.0: usage log + Settings → Data → Lessons; tips only, never changes settings or trains) Learn From Past Sessions — [`microsoft/TokenEconomizer`](https://github.com/microsoft/TokenEconomizer)**
    - **Plain English:** Turn `data/traces/` into small reusable tips ("micro-skills"), drop tools that never get used, and cut retry loops short. Maybe later.

32. **Knowledge Triples Inside Attention — AtlasKV paper (HKUST + Huawei)**
    - **Plain English:** Plugs knowledge-graph triples straight into attention instead of the prompt (KBLaM line). Research only: needs adapter training on the 4B. The "RAG is cooked" framing is hype.

33. **(DONE: digest v0.25.0; cloud button v0.27.0, off until you set a provider) Morning Digest + "Ask the Cloud Only When Stuck" (local Qwen MoE post)**
    - **Plain English:** A daily 08:30 summary pushed to the phone, and an optional, visible escalation to a cloud model when the local one fails. Maybe later.

Skipped from the same batch: code-graph and diagram-design (coding-agent tools, not Rion), the nginx post, and the hermes-agent / langflow / ragflow list (already covered by memory cards and citations).

### Tier 8: Round-4 Finds (Added 2026-12-13, researched, NOT built)

Held back on purpose: the built gems (#9–#33) get a bug and edge-case pass first. Ideas only, no copied
code; check each license before reading any code. Numbers below are the authors' claims, not ours.

34. **Check Each Answer Against Its Sources, Span by Span — LettuceDetect (GroundLM 2026, [arXiv 2607.00895](https://arxiv.org/pdf/2607.00895)), Vectara HHEM-2.1-Open, or a small NLI cross-encoder**
    - **Plain English:** Chat answers aren't checked against the notes they came from (only deep research cuts lines that don't match). A small detector marks the exact words in an answer that no retrieved chunk supports; Rion could drop them, grey them out, or say "I'm not sure about this part". The NLI version (DeBERTa-v3 base, CPU) splits the answer into sentences and tests each against the chunks.
    - **Why it fits:** hallucination is still Rion's biggest error; this runs on CPU and needs no retraining. Measure on Cycle 79/100 with and without.

35. **Let Rion Notice When It's About to Be Wrong — activation probes ([arXiv 2605.07209](https://arxiv.org/html/2605.07209))**
    - **Plain English:** A tiny classifier (one linear layer) reads Rion's own hidden states and predicts "this answer will be wrong". Train it on Cycle 79/100 answers we already graded right or wrong. Minutes on CPU.
    - **Payoff:** a real "unsure" score to drive #29 (hand off to the 4B) and the cloud button (#33), instead of only waiting for an "I don't know".

36. **Rerank the Top 20 Chunks With a Small Reranker — Qwen3-Reranker-0.6B, BGE-reranker-v2-m3, mxbai-rerank (Apache 2.0), or SmallReason-ColBERT ([arXiv 2609.29652](https://arxiv.org/pdf/2609.29652))**
    - **Plain English:** Today the encoder plus BM25 pick the 3 chunks Rion reads. A reranker reads each (question, chunk) pair together and reorders a wider pool, catching the right chunk ranked 7th. About 8 ms per pair on CPU is the claim, so ~150 ms for 20.
    - **Test:** Cycle 100 Part A retrieval hit rate, with and without, plus the latency.

37. **Nightly Memory Tidy-Up — consolidation ideas from agent-memory, Cognee, Hindsight, LangMem**
    - **Plain English:** Memory cards only pile up. A nightly pass (next to dreams) merges near-duplicates, marks cards that newer cards contradict (the `since`/`until` windows from #27 already exist), and lists stale ones for you to keep or delete. Never deletes on its own.

38. **Cheaper Reinforcement Learning for #14 — Tina: RL through LoRA ([ICLR 2026](https://github.com/shangshang-wang/Tina)), plus entropy-collapse checks**
    - **Plain English:** Tina trains only small LoRA adapters during GRPO, so the Search-R1 idea (#14) fits next to a running job. The grpo-reasoning repo's warning: watch the policy's entropy; when it collapses, learning stalls. Log it from step 1.

39. **Squeeze the 4B's KV Cache — KVTC (NVIDIA, ICLR 2026; unofficial code [OnlyTerp/kvtc](https://github.com/OnlyTerp/kvtc)) or ResidualKV ([arXiv 2602.08005](https://arxiv.org/abs/2602.08005))**
    - **Plain English:** Once the healed 4B is served, its KV cache is what limits context on a 16 GB card. These compress it 8–32× (PCA + quantization) or 1.5–3.4× faster decode. Only worth it if the 4B needs contexts past ~8k.

40. **Measure Before Trusting Speed-Ups on Consumer Cards — "Lossless but Not Free" ([arXiv 2607.17283](https://arxiv.org/pdf/2607.17283)) and llama.cpp's faster prompt-lookup drafting**
    - **Plain English:** Speculative decoding gains often shrink or vanish on home GPUs. Re-measure PLD (#12) on the 4B before assuming its 1.6–1.9×. llama.cpp's rolling n-gram hash drafting is a cheap idea for `src/prompt_lookup.py` if drafting time ever shows up in profiles.

41. **Fixed Token Budget, Cross-Turn KV Reuse and Planned Compaction — ideas from [iota-uz/context](https://github.com/iota-uz/context) (block kinds in a fixed order), [letta-ai/letta](https://github.com/letta-ai/letta) (Apache-2.0; pinned core memory + sliding-window summarizer), [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT; slot prefix reuse, `--cache-ram` host prompt cache, [PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391)), [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua) (MIT; LLMLingua-2 extractive compression)**
    - **Plain English:** Every turn, Rion rebuilds the whole prompt and the model re-reads all of it from token 0. Nothing is kept between turns, and nothing decides ahead of time how much room each part gets. This gem gives each part a fixed slice, keeps the unchanged start of the prompt cached, and folds old turns away in planned batches instead of dropping them when the prompt overflows.
    - **Where Rion stands (checked 2026-12-13 in `backend/run_rag.py`, `src/rag_prompt.py`, `src/memory.py`):**

      | Rule | Status | Today |
      |---|---|---|
      | Static prefix with a hard ceiling, cache kept hot | half | System prompt is fixed and first, but has no token cap, and the KV cache is thrown away after every turn (`run_rag` prefills the full prompt each time). The old `backend/run_serving.py` had a system-prompt KV cache (`get_prefilled_system_cache`); the live path never got it. |
      | Pinned working state, refreshed only at boundaries | no | Only the one-line Warm topic note, inside the notes block. Memory cards are retrieved, not pinned. |
      | Recent verbatim window, fixed slice | mostly | Hot = last 6 turns verbatim, but it gets whatever room is left, not a set share. |
      | Retrieval headroom, trimmed before recent turns | backwards | Notes get a fixed half of the free room; on overflow the oldest Hot turns are dropped first and notes are never trimmed. |
      | High-water-mark compaction (75–85%) | no | Nothing until the prompt is full, then turns are dropped, not folded. `SlidingCompactor` (Hot → Warm → Cold, `run_serving.py`) exists but isn't wired into `run_rag`. |
      | Turn / delta threshold sync | partly | Topic change demotes Hot into Warm; no turn-count or state-change trigger. |
      | Cooldown / batching | no | Folding happens on every topic change. |

    - **Already done in earlier cycles (build on these, don't redo them):**
      - **Cycle 23** (`cycles/cycle23_memory_compaction.py`): the Hot → Warm → Cold sliding compaction, as a mock simulation. 16 turns (1,800+ tokens) folded into a bounded string, with an LLM "CFO" writing the summaries. That became `SlidingCompactor` in `run_serving.py`. It was never measured on the real 500M answering questions.
      - **Cycle 24** noted the rule this gem relies on: keep prompt templates static so the KV cache can be reused.
      - **Cycle 26** (`cycles/cycle26_kv_cache.py`): the transformer side of KV reuse is built and verified. `start_pos` offsets in RoPE, `past_key_value` in attention, and suffix prefill against a cached prefix, with logits matching a full prefill (max variance 2e-5). Saving and loading a prefix cache to disk (`.kvc`) works. So step 1 below is plumbing in `run_rag`, not model work.
      - **Cycle 56** (`cycles/cycle56_kv_transfer_benchmark.py`): loading cached KV is cheap. A warm-tier chunk loads in 5–7 ms, about 20 ms for the top 3, against 100–300 ms of prefill. That's the "KV-cache RAG" idea (section 7): cache the notes' KV, not only the system prompt's.
      - **Cycle 78** (`cycles/cycle78_memory_test.py`): the Hot/Warm memory now in `src/memory.py` won its A/B against raw history, because it stops one topic's facts leaking into the next (the Ford → Ferrari bug). Any new compaction has to keep that win: re-run Cycle 78 on it, and the anti-echo check from the mt2 retrain (2026-07-03), since history in the prompt is what made the 500M echo.
      - **Cycle 25**: storing shared state as raw token ids instead of plain text was a loss. The pinned-state slot stays plain text.
      - **Cycles 27, 72, 74** (the Mouth): a small learned model that squeezes retrieved notes into compact facts before the main model reads them. That's the same idea as LLMLingua-2, and it was tried, then replaced by the rules-based Mouth. So prefer extractive, rule-based trimming (step 4) and treat LLMLingua-2 as a last resort.
      - **Cycle 93** (gpt-fast decode, `src/fast_decode.py`): the static KV buffer works and is token-identical, but it's opt-in and off, and its speed on the PRO 2000 is still unmeasured (waiting on the heal). Cross-turn reuse has to work both with it and without it.
      - **Cycle 100** (sentence packing, now the default `--pack sentences`): the notes trimmer step 2 needs already exists. Its ordering arm (best note last, next to the question) lost to best-first. That's a real result that order matters to the 500M, and a warning for step 3.
    - **Build order:**
      1. **Cross-turn KV reuse** (the payoff everything else protects): keep the previous turn's `past` and its token ids; on the next turn, find the longest common token prefix and prefill only the rest. llama.cpp's slot reuse is the reference design, and Cycle 26's suffix prefill already does the model side. Measure prefill time per turn before and after.
      2. **Fixed slots:** system (cap) → pinned state (cap) → history (fixed share) → notes/web (the rest) → question. Trim notes before history. Use real tokenizer counts (already done in `context_pack`), and keep a safety margin, since letta's lesson is that a token estimate that undercounts causes repeated compaction.
      3. **Order for caching:** today it's system → notes → history → question, so changing notes break the cache for the history after them. iota-uz/context's idea is to put things that rarely change first, things that change slowly (state, summaries) in the middle, and the newest turns last. **The 500M was fine-tuned on the current order**, so reordering is an A/B test first (Cycle 79/100 accuracy), not a free change. The 4B is the better place to try it.
      4. **Compaction:** trigger at ~80% of `ctx_len` and fold in one batch down to a lower target (~50%), so it doesn't fire on back-to-back turns (letta separates the trigger mark from the post-compaction target). The fold must not be written by the 500M: `SlidingCompactor` asks the model to summarize, and memory_cards.py's rule applies ("a 500M distilling conversations would invent facts"). Use extractive folding (keep the question plus the answer's first sentence, or LLMLingua-2-style token dropping) or the 4B, and test before wiring it in.
      5. **Pinned state slot:** active memory cards for the current topic plus the Warm line, rebuilt only at compaction time or when a card changes. Never every turn.
    - **Why it fits:** the 500M's context is short, so the budget matters most there. KV reuse matters most for the healed 4B, which gets long multi-turn chats. All of it is pure Python around the existing decoder, and none of it needs training except the reorder A/B.
    - **Notes on the sources:** `iota-uz/context` is TypeScript (npm `@diyor28/context`); its license is unchecked, so ideas only. `2aronS/agent-git` was also suggested; it's a Rust git-backed knowledge store with tags and branches, not a token-budget tool, so it's left out. The original write-up mentioned SQLite lookups and llama-server flags. Rion has no SQLite (vault search is a torch index, logs are JSONL) and serves through its own PyTorch decoder, so llama.cpp applies only if the 4B is served as GGUF through `llama-server`. In that case, `cache_prompt` slot reuse is on by default, and `--cache-ram` adds a host-RAM prompt cache.

Skipped from this round: RAGU GraphRAG (PageRank over wikilinks, #9, already lost to flat retrieval), MegaTrain and
CONA (100B-scale or multi-GPU), general "best memory framework" lists (Mem0 etc.: Rion's memory cards already do the core).

## 11. Deferred Agent Tools: Too Heavy for Rion Today (Added 2026-12-09)

While choosing which Hermes-Agent-style tools to give Rion (web search/fetch, session search, approved
vault writes, todo, MCP server, SKILL.md skills), four were deliberately **deferred**: browser
automation, running code, image generation and sub-agents. They're too much for a 500M–4B model to
drive reliably, and too risky.

| Tool | Why it's deferred | What would unlock it |
|---|---|---|
| **Browser automation** (click/type/navigate) | Long multi-step plans where any single wrong step derails the whole task; small models lose the thread within a few actions. Also a real-world side-effect risk (forms, purchases, logins). | A model that reliably follows 10+ step plans, plus a read-only mode first (fetch + extract only). |
| **Running code** (Python/shell exec) | Arbitrary execution on this machine is the highest-risk tool there is, and a small model writes buggy code it can't debug. | A real sandbox (container/nsjail, no network, no home dir) and a measured pass rate on a code-gen eval. |
| **Image generation** | Needs a separate diffusion model with its own VRAM; both GPUs are busy training or serving. | A free GPU, or calling out to an external model through MCP. |
| **Sub-agents** (delegate to copies of itself) | Multiplies a small model's errors: each delegate's mistakes become the next one's inputs. | A planner that is measurably reliable on its own first. |

**Revisit when:** the healed 4B (or a later model) scores well on a multi-step tool-use eval. Build
that eval first, then turn these on one at a time behind an approval prompt.
