---
type: reference
source: docs/plans/RESEARCH_QUESTIONS.md
---

# [[Rion]] Research Questions & Phase 2 Roadmap

This document serves as the master registry of core research questions posed by [[Rion]]'s training history and our scientific audits. We are addressing these systematically, one by one.

---

## 📊 Status Dashboard

| Question ID | Theme | Focus Area | Target Cycle | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Q1.1** | Theme 1: Memory Gating | Representational Conflict | Cycle 41 | ✅ **Completed** |
| **Q1.2** | Theme 1: Memory Gating | Retrieval Scale Limit | Cycle 44 | ✅ **Completed** |
| **Q1.3** | Theme 1: Memory Gating | Gating Curve Scaling | Cycle 51 | 🧪 **Toy-scale answered** (125M confirm pending) |
| **Q2.1** | Theme 2: Weight Plasticity | Hybrid Regrowth & Noise | Cycle 40 | ✅ **Completed** |
| **Q2.2** | Theme 2: Weight Plasticity | Dynamic Breathing Triggers | Cycle 46 | 🧪 **Toy-scale answered: NO (triggers lag)** |
| **Q2.3** | Theme 2: Weight Plasticity | Optimal Warmup Alignment | Cycle 47 | 💡 **Answered by analysis** (confirm during 500M run) |
| **Q3.1** | Theme 3: [[Concept-C-Suite-Architecture|C-Suite]] Multi-Agent | Coordinator Bottleneck | Cycle 52 | ✅ **Completed (simulation)** |
| **Q3.2** | Theme 3: [[Concept-C-Suite-Architecture|C-Suite]] Multi-Agent | Dynamic Dependency Graphs | Cycle 42 | ✅ **Completed** |
| **Q3.3** | Theme 3: [[Concept-C-Suite-Architecture|C-Suite]] Multi-Agent | Context-Prefill & VRAM | Cycle 49 | 💡 **Mostly answered by analysis** |
| **Q4.1** | Theme 4: Hardware Limits | Compiled C++/CUDA FP8 | Cycle 43 | ✅ **Completed** |
| **Q4.2** | Theme 4: Hardware Limits | PCIe Bandwidth Bottleneck | Cycle 50 | ✅ **Completed: YES, worse than predicted** (Gloo TCP ~0.43 GB/s; DDP dead until WSL2+NCCL) |

---

## 🔍 Detailed Questions & Progress Register

### Theme 1: Decoupled Non-Parametric Memory Gating

> [!NOTE]
> Decoupling fact memorization into a non-parametric $k$NN database and using memory-gated gradient discounting (Equation 3) protects the model core's capacity, allowing it to focus on syntax, grammar, and reasoning.

#### ❓ Q1.1: Representational Conflict under Contradictory Data
* **Question**: If the non-parametric database contains factually contradictory or noisy information, does the gradient discounting coefficient ($\lambda_t$) destabilize the core's representations, or does it act as a robust noise filter?
* **Target Cycle**: **Cycle 41**
* **Status**: ✅ **Completed**
* **Findings & Resolution**:
  * **Simulation Sweep**: Evaluated target-agnostic gating vs. target-aware gating under 0%, 20%, and 50% database noise and systematic contradiction.
  * **Gradient Lock Identified**: Standard target-agnostic gating fails to distinguish between correct and corrupted retrievals. It discounts gradients by 53% on contradictory steps, causing core language representation quality to degrade (Core PPL: 10.15 vs 9.85 baseline).
  * **Target-Aware Gating Resolution**: By incorporating factual consistency checking ($\mathbb{I}(y_{\text{db}} == y_{\text{true}})$), the gating discount drops to $\approx 0.07 - 0.11$ on conflicted steps, keeping gradients active.
  * **Quality Recovery**: Bypassing the discount allows the core to learn facts parametrically, recovering core quality (Core PPL: 10.00) and improving final blended performance (Hybrid PPL: 7.01 vs 7.24 for 20% contradiction).

#### ❓ Q1.2: Retrieval Scale Limit & Index Drift
* **Question**: As the database scales from $100\text{K}$ to $1\text{B}$ tokens, does the query vector mapping require non-linear projection layers to maintain alignment, or will linear projections continue to prevent index drift?
* **Target Cycle**: **Cycle 44**
* **Status**: ✅ **Completed**
* **Findings & Resolution**:
  * **Sweep**: Tested 3 database scales (10K/50K/200K) × 3 fine-tune drift levels (500/2,000/5,000 steps) on [[Rion]]-125M, comparing Recall@5 for raw drifted hidden states vs. linear- and nonlinear-projected hidden states.
  * **Drift is negligible at this scale**: across all 9 configs, drift alone degraded Recall@5 by at most **0.0085**; at 5,000 steps / 200K scale the drifted model scored *higher* than the original (Δ=-0.0020).
  * **Projections hurt, not help**: both linear and nonlinear projection layers (300 training steps) consistently scored **0.03–0.05 lower** than the unprojected drifted baseline at every scale and drift level. Linear was always worse than nonlinear.
  * **Conclusion**: at 125M scale, under light-to-moderate fine-tuning (≤5,000 steps), neither re-indexing nor projection layers are needed — raw drifted hidden states retrieve as well as the original index. Skip both in the live retrieval pipeline.
  * **Follow-up RESOLVED (Cycle 45, 2026-06-10)**: with a 5x projection budget (1500 steps), projections match the raw drifted baseline within noise (±0.006 Recall@5, all 9 configs) — the Cycle 44 deficit was a training-budget artifact. But drift remains negligible, so projections are harmless yet useless. **Definitive: skip re-indexing and projections at 125M.**

#### ❓ Q1.3: Gating Curve Scaling
* **Question**: Does the optimal quadratic gating coefficient ($1 - w_t^2$) need to become steeper (approaching hard gating) as model capacity increases, or do smooth transitions scale better?
* **Target Cycle**: **Cycle 51** (retargeted from 45, which was used for the Q1.2 follow-up)
* **Status**: 🧪 **Toy-scale answered (2026-06-10)** — 125M confirmation pending
* **Findings (Cycle 51, numpy MLP substrate)**:
  * **Setup**: capacity sweep h ∈ {8, 32, 128} × gating curves {linear $1-w$, quadratic $1-w^2$, steep $1-w^4$, hard threshold @0.5, none} on a 70/30 structure/facts task with *noisy* retrieval confidence (facts ~N(0.85, 0.1), structure ~N(0.15, 0.1)). Core quality = val CE on structure; leakage = model-only fact accuracy.
  * **All gating beats no gating** on core quality at every width (e.g. h=32: 1.26–1.40 vs 1.57 ungated) — consistent with the project thesis.
  * **The optimum FLIPS with capacity, opposite to the question's framing**: small models (h=8, h=32) are best with **hard gating** (CE 1.4364 / 1.2635); at h=128 hard gating degrades to near-worst (1.4983) and **smooth linear wins** (1.3741).
  * **Interpretation**: capacity-starved cores benefit from aggressive protection (every parameter spent on facts hurts); larger cores are hurt by hard gating's *false positives* — under confidence noise the 0.5 cutoff zeroes gradients on structure samples that merely look retrievable, and a bigger model could have used them. Smooth curves degrade gracefully under noise.
  * **Leakage ordering** (lower = better): hard (0.04–0.07) < linear < quadratic < steep < none (0.35–0.89). Hard gating remains the best *fact firewall* even where it loses on core quality.
  * **The quadratic $1-w^2$ was never optimal at any width** — it sits in an uncanny middle.
  * **Conclusion (toy)**: steeper gating favors SMALLER capacity; smoother curves scale better as capacity grows. The crossover point likely depends on retrieval-confidence noise; rerun at 125M with real kNN confidences during the 500M era (artifacts: `cycles/cycle51_gating_curve_scaling.py`, `data/cycle51_gating_curve_scaling_results.json`, `.png`).

---

### Theme 2: Weight Plasticity & The [[Concept-Breathe-Cycle|Breathe Cycle]]

> [!NOTE]
> The [[Concept-Breathe-Cycle|Breathe Cycle]] (Grow $\rightarrow$ Prune $\rightarrow$ Regrow) validates the discovery vs. storage capacity hypothesis ($C_{learn} \gg C_{store}$).

#### ❓ Q2.1: The Hybrid Regrowth Theory (Rewinding + Noise)
* **Question**: Can we blend the path-dependent inductive bias of early coordinate rewinding with the regularizing benefits of randomized regrowth by adding scaled Gaussian noise to the rewound parameters?
* **Target Cycle**: **Cycle 40**
* **Status**: ✅ **Completed**
* **Findings & Resolution**:
  * **Sweep Results**: Swept noise scaling factors $\alpha \in \{0.01, 0.05, 0.1, 0.2\}$ compared to pure coordinate rewinding (Variant B) and randomized regrowth (Variant A).
  * **Discovery**: Immediately after regrowth (Step 1100), the noise-regularized hybrid models achieved the lowest validation loss of **2.7059** (with $\alpha=0.2$) and **2.7062** (with $\alpha=0.01$), outperforming both the randomized baseline (**2.7220**) and pure coordinate rewinding (**2.7184**).
  * **Conclusion**: Adding scaled noise to the early-checkpoint coordinates mitigates regrowth shock and provides a smoother optimization transition, confirming that noise helps the model escape the early coordinate basin while preserving trajectory routing.

#### ❓ Q2.2: Dynamic Breathing Triggers
* **Question**: Can we develop dynamic, self-regulating triggers based on validation perplexity decay rate (for pruning) and loss flatlining/variance (for regrowth) rather than relying on static step coordinates?
* **Target Cycle**: **Cycle 46**
* **Status**: 🧪 **Toy-scale answered (2026-06-10): NO** — plateau-patience triggers lag the sweet spot
* **Findings (Cycle 46)**: dynamic triggers (relative val-loss improvement <2% → prune; variance flatline → regrow) fired ~700+ steps after the best static schedule and scored worst of all breathing arms (CE 0.8714 vs 0.8407 static-early). The lag is structural: plateau detection waits for evidence of stall, which is by definition after the optimal intervention point. Bonus negative: on this unconstrained task *all* breathing arms lost to the no-breathe control (0.8233) — the [[Concept-Breathe-Cycle|Breathe Cycle]]'s value case requires capacity-constrained regimes.
* **Follow-up**: replace trailing plateau detection with *leading* indicators (loss-curve second derivative, Taylor-importance distribution entropy) before re-testing at 125M+.

#### ❓ Q2.3: Optimal Warmup Alignment
* **Question**: Does the sweet spot coordinate ($t_0$) scale linearly with sequence length and batch size, or is it bound to the learning rate scheduler's warmup boundary?
* **Target Cycle**: **Cycle 47**
* **Status**: 💡 **Answered by analysis (2026-06-10)** — cheap confirmation folded into the 500M run
* **Analysis**:
  * The rewinding literature (lottery tickets / linear mode connectivity, Frankle et al.) finds the viable rewind point is where SGD becomes *stable to gradient noise* — two runs forked from $t_0$ land in the same loss basin. Empirically this is 0.1–7% into training and tracks **optimizer/LR-schedule stabilization, not sequence length**.
  * **Predicted answer: bound to the warmup boundary.** Sequence length has no direct effect; batch size matters only via gradient noise scale (larger batch → less noise → stability earlier → smaller $t_0$ as a fraction of training). Our own data is consistent: Cycle 33 used $t_0 = 100$ of ~1100 steps (~9%) at toy scale; the 500M run's warmup is 2,000 of 100k steps (2%) — inside the expected band.
  * **Confirmation plan (zero extra runs)**: during the 500M pretrain, save checkpoints at 0.5×, 1×, and 2× the warmup boundary (steps 1k/2k/4k); when the next [[Concept-Breathe-Cycle|Breathe Cycle]] experiment runs, sweep those three rewind points only.

---

### Theme 3: Multi-Agent [[Concept-C-Suite-Architecture|C-Suite]] Coordination & Sandboxing

> [!NOTE]
> Storing agent state boards in JSON text formats and isolating executions in sandboxed subprocesses via multiprocess IPC prevents deadlocks and vocab translation corruptions.

#### ❓ Q3.1: The Coordinator Bottleneck
* **Question**: As we scale from 4 to 12 agents, how do we prevent the parent CEO model from becoming a communication bottleneck?
* **Target Cycle**: **Cycle 52** (retargeted from 48)
* **Status**: ✅ **Completed (simulation, 2026-06-10)**
* **Findings & Resolution**:
  * **Setup**: extended the Cycle 42 DAG blackboard sim to 4/8/12 agents over a 3-layer random DAG, comparing CEO-ROUTED (every task reviewed by the CEO before dependents unlock) vs BLACKBOARD (workers self-claim; CEO plans once + verifies final output).
  * **CEO-routed saturates**: CEO busy fraction hits 82% / 94% / **96%** at 4/8/12 agents; dependent unlock delay grows 71 → 196 → **312 ms**; makespan grows linearly with agent count (0.58 → 1.02 → 1.50 s).
  * **Blackboard stays flat**: makespan ~0.27–0.30 s *regardless of agent count*; CEO busy ≤15%. Blackboard advantage grows **2.19x → 3.49x → 5.08x** from 4 → 12 agents.
  * **Answer**: keep the CEO out of the hot path. The Cycle 42 design (self-claiming workers on a DAG board) already solves the bottleneck structurally; the CEO's roles are (1) write the DAG once, (2) verify terminal artifacts. For verification load, batch the CEO's review calls (Cycle 31 GIL-free batching) and hot-load its static system prompt KV-cache (Cycle 26). Artifacts: `cycles/cycle52_coordinator_stress.py`, `data/cycle52_coordinator_stress_results.json`.

#### ❓ Q3.2: Dynamic Dependency Graphs on the [[Concept-C-Suite-Architecture|C-Suite]] Board
* **Question**: How can we represent complex, multi-agent dependency graphs on a flat JSON blackboard to enable non-blocking parallel execution without deadlocks?
* **Target Cycle**: **Cycle 42**
* **Status**: ✅ **Completed (2026-06-04)** — registry previously stale; results were in TRAINING_LOG.md
* **Findings & Resolution**:
  * **JSON Task DAG schema**: each task declares role, dependencies, and outputs; 4 worker threads poll the shared board and atomically claim tasks via thread-safe `try_claim_task()`.
  * **1.24x speedup** over the serial pipeline (4.902s → 3.963s) from running CTO-code and CMO-outline concurrently; **zero race conditions** — all 6 tasks completed exactly once with correct ordering.
  * **Polling overhead negligible**: 20 ms intervals added <0.02 s per transition.
  * **Scaling confirmed by Cycle 52**: with 12 agents the DAG design holds a flat makespan while CEO-routed designs degrade linearly.

#### ❓ Q3.3: Context-Prefill Optimization & VRAM Locks
* **Question**: Can we hot-load pre-tokenized KV-caches for each specialist dynamically based on task routing, and does this require Windows-specific VRAM allocation locks?
* **Target Cycle**: **Cycle 49**
* **Status**: 💡 **Mostly answered by analysis** — latency micro-benchmark pending
* **Analysis**:
  * **Yes to hot-loading**: Cycle 26 already proved `.kvc` serialization + hot-load. Per-specialist dynamic loading is the same operation keyed by routing decision. Transfer cost per swap (bf16, 1024-token system prompt): 125M ≈ 12L×2×768×1024×2B ≈ **38 MB → ~10 ms** over Gen4 PCIe; 500M ≈ 24L×2×1280×1024×2B ≈ **126 MB → ~30 ms**. Both are negligible vs. the prefill compute they replace.
  * **No special VRAM locks needed**: in a single serving process, PyTorch's caching allocator handles reuse; Windows WDDM only intervenes under VRAM oversubscription (silent paging to system RAM → latency cliffs). Rule: keep the resident KV pool + weights under physical VRAM, use pinned host buffers + `non_blocking=True` H2D copies for swaps. Pre-allocate the KV pool once at startup to avoid allocator fragmentation.
  * **Remaining empirical bit (Cycle 49)**: measure actual swap latency + WDDM behavior at the oversubscription boundary on the 5070 Ti.

---

### Theme 4: Hardware Limits & Windows-Specific training

> [!NOTE]
> Heterogeneous local multi-GPU environments require asymmetric batch steps and CPU-routed Gloo collectives for stability under Windows.

#### ❓ Q4.1: Compiled C++/CUDA FP8 Linear Extension
* **Question**: Can we compile our dynamic FP8 scaling and layout transposition logic into native C++/CUDA extension modules to eliminate Python autograd wrapper launch overhead?
* **Target Cycle**: **Cycle 43**
* **Status**: ✅ **Completed (2026-06-04)** — registry previously stale; results were in TRAINING_LOG.md
* **Findings & Resolution (answer: not on Windows, and not needed yet)**:
  * **`torch.compile()` is unavailable on Windows** (no [[Concept-Triton-Kernels|Triton]] backend) — both compiled variants failed outright.
  * **`aten::_scaled_mm` has no registered derivative**, so FP8 matmul *requires* a custom `torch.autograd.Function` wrapper regardless of compilation strategy.
  * **Python FP8 is 2x slower than BF16 at micro-scale** (17.30 ms vs 8.55 ms on a 1.3M-param model) — wrapper overhead dominates until matrices exceed ~4096².
  * **Convergence identical** between BF16 and FP8 (final loss 0.0005 both).
  * **Resolution**: BF16 for the 500M pretrain; revisit FP8 at 1B+ or after the WSL2 migration unlocks [[Concept-Triton-Kernels|Triton]] (matches Lesson-001: "FP8 only wins at scale").

#### ❓ Q4.2: PCIe Bandwidth Bottleneck
* **Question**: Under asymmetric DDP, when gradient synchronization is routed through system CPU memory, does PCIe transfer latency eventually bottleneck the faster GPU (5070 Ti), degrading the speedup as model size grows?
* **Target Cycle**: **Cycle 50**
* **Status**: 💡 **Answered by analysis (2026-06-10)** — 10-line micro-benchmark pending
* **Analysis (the arithmetic)**:
  * Per optimizer step, CPU-routed Gloo moves the full gradient set across PCIe twice per GPU (D2H + H2D). fp32 grads: 500M → **2.07 GB**; 1B → **4.1 GB**. Slow link (5070 Ti @ Gen2 x8 ≈ 4 GB/s): 500M ≈ **~1.0 s** per sync round-trip; 1B ≈ **~2.1 s**.
  * **Gradient accumulation is the amortizer**: sync happens once per optimizer step, not per micro-batch. At accum 16 (~0.35 s/micro-step → ~5.6 s compute per step), sync overhead ≈ **15-18% at 500M**, ≈ 19% at 1B (compute grows with model too). The asymmetric speedup degrades but survives.
  * **Predicted answer: yes, it bottlenecks *eventually*, but not in the 500M-1B range** given high accumulation. Mitigations in order of value: (1) communicate **bf16 gradients** (halves transfer → ~8% overhead), (2) bucketed all-reduce overlapped with the last micro-batch's backward (hides most of the rest), (3) sync every 2nd optimizer step with local momentum if needed.
  * **Cycle 50 micro-benchmark**: time `dist.all_reduce` on a 2 GB tensor under Gloo across both GPUs; compare against the 1.0 s prediction.
  * **MEASURED (2026-06-10)**: 9.73 s for 2.07 GB fp32 (4.84 s bf16) — ~10x worse than predicted. The constraint is Gloo's TCP/loopback transport (~0.43 GB/s), not PCIe. **Asymmetric DDP is not viable on Windows/Gloo at 500M**; revisit only after WSL2 + NCCL. Full writeup: TRAINING_LOG Cycle 50.
