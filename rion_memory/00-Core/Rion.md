---
type: core
description: The master index and comprehensive technical blueprint of the Rion project.
domain: artificial_intelligence, systems, architecture
confidence: 100
---

# Rion: Integrated Cognitive System

Rion is an integrated, resource-constrained language model architecture designed to run capable reasoning systems on low-spec local devices ("shitboxes"). Instead of building massive monolithic models, Rion decouples factual memorization, logical reasoning, and sequential context tracking into separate parametric and non-parametric departments, maximizing intelligence density per parameter.

---

## 1. Core Philosophy & Bet

Rion is built on three central theses that challenge the traditional static-weights paradigm:

* **Separation of Machinery and Knowledge**: The ability to *talk* (grammar, composition, reasoning logic) is parameter-light. The reason commercial models are massive is that they *memorize the world*. By outsourcing facts to a non-parametric nearest-neighbor ($k$NN) retrieval database, the parametric core remains tiny while knowledge scales independently.
* **Gated Parametric Learning**: If the core tries to memorize what's already in the database, it wastes capacity. Rion uses an online [[Concept-Memory-Gated-Training|memory-gated training]] rule to actively scale down gradient updates on matching tokens, forcing the core to remain underfit on facts and allocate its capacity entirely to reasoning structure.
* **Discovery vs. Storage Capacity ($C_{\text{learn}} \gg C_{\text{store}}$)**: Optimization in non-convex landscapes requires high-dimensional space to escape local minima ($C_{\text{learn}}$). Once found, these circuits can be compressed and housed in a much smaller footprint ($C_{\text{store}}$). Rion implements a dynamic [[Concept-Breathe-Cycle|Breathe Cycle]] (Grow $\rightarrow$ Prune $\rightarrow$ Regrow & Rewind) to let size emerge from the learning trajectory itself.

The organizing question of Rion is: **What capability becomes possible *only* when knowledge is not in the weights?**
The answer lies in **online knowledge acquisition and editing with zero gradient steps**, a capability a static-weights model literally cannot do without collateral damage.

---

## 2. System Architecture

Rion couples the parametric core with a lightweight, rules-first C-Suite pipeline. A turn flows through the roles in sequence; on a single GPU they run sequentially, sharing the 500M base and swapping a per-role LoRA adapter. The canonical role definitions live in `docs/roles.md` — that file is the single source of truth.

```
                  [User turn]
                       │
                       ▼
        ┌──────────────────────────────────┐
        │  CIO — the Mouth (src/mouth.py)  │  digest raw turn → clean ticket
        └────────────────┬─────────────────┘  (intent, route, entities, query)
                         ▼
        ┌──────────────────────────────────┐
        │  CEO — dispatch (route_dispatch) │  route the ticket, validate the result
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │  CRO — retrieval (VaultRetriever)│ <──> [[Concept-kNN-Retrieval|kNN-LM Datastore]] / vault
        └────────────────┬─────────────────┘  (only when the route needs facts)
                         ▼
        ┌──────────────────────────────────┐
        │  CTO — the Stomach (rion-500m)   │  reason & generate (answers, code)
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │  CPO — formatter                 │  format & present the reply
        └──────────────────────────────────┘
        (CFO meters tokens / latency / budget across the whole turn)
```

* **Roles (canonical — see `docs/roles.md`)**: **CIO** digests input (the Mouth); **CEO** coordinates/dispatches and validates the result; **CRO** gathers information (vault RAG now, web later); **CTO** reasons and generates (the Stomach — the 500M core + task LoRA adapters); **CFO** meters per-turn resources (tokens, latency, budget — no model); **CPO** formats the final output. There is no "CMO" and no shared blackboard in the current design.
* **Mouth–Stomach partitioning**: the Mouth (CIO — a fast, rules-based parser) digests the raw turn into a clean ticket; the Stomach (CTO — the core model) reasons strictly over that clean state, eliminating context-window bloat.
* **Compress-not-clear memory** (`src/memory.py`): conversation state is tiered — recent turns stay **Hot** (verbatim); on a topic shift the outgoing topic is demoted to a compact **Warm** one-line memory rather than deleted. This bounds context and prevents cross-topic contamination while preserving recall. (Memory is infrastructure, not the CFO's job — the CFO only meters resources.)
* **KV-Cache Serialization & Hot-Loading**: static system prompts are prefilled once, serialized to disk (`.kvc` files), and hot-loaded directly to VRAM to bypass the prefill compute bottleneck.

---

## 3. Technology Stack

### A. Deep Learning Core (Parametric Substrate)
* **Custom Decoder-only [[Concept-Transformer|Transformer]]** (`src/rion_transformer.py`): Built from scratch in PyTorch, featuring:
  * **RMSNorm**: Simpler and faster than LayerNorm, eliminating mean-centering.
  * **[[Concept-SwiGLU|SwiGLU]] FFN**: Parameter-efficient gated activation function replacing traditional MLP blocks.
  * **Rotary Positional Embeddings ([[Concept-RoPE|RoPE]])**: Absolute position embedding encoded directly into key and query states via complex polar coordinates.
  * **Weight Tying**: Parameter sharing between token embeddings and the final output projection head.

### B. Scale Configurations & Training Parameters
We scale Rion across three predefined architectural profiles:
* **Rion-125M**: 12 layers, 12 attention heads, $d_{\text{model}} = 768$, $d_{\text{ff}} = 3072$, context length 1024, vocabulary size 32000.
* **Rion-350M**: 24 layers, 16 attention heads, $d_{\text{model}} = 1024$, $d_{\text{ff}} = 2816$, context length 1024, vocabulary size 32000.
* **Rion-1B**: 24 layers, 16 attention heads, $d_{\text{model}} = 2048$, $d_{\text{ff}} = 5632$, context length 1024, vocabulary size 32000.

### C. Large-Scale Multi-Phase Training Schedule
* **Phase 1 (125M)**: Batch size 8, gradient accumulation 8, learning rate range $[6\times 10^{-5}, 6\times 10^{-4}]$ with a 500-step linear warmup and cosine decay over 50,000 steps.
* **Phase 2 (350M)**: Batch size 4, gradient accumulation 16, learning rate range $[3\times 10^{-5}, 3\times 10^{-4}]$ with a 1000-step linear warmup and cosine decay over 100,000 steps.
* **Phase 3 (1B)**: Batch size 2, gradient accumulation 32, learning rate range $[2\times 10^{-5}, 2\times 10^{-4}]$ with a 2000-step linear warmup and cosine decay over 200,000 steps.
* **GPU Target & Selection**: Automatic UUID-level device pinning (`CUDA_VISIBLE_DEVICES`) prevents multi-GPU collisions and pins training directly to target hardware.

### D. Vector Accelerator & Database Search
* **CuPy GEMM Lookup**: Custom CUDA-accelerated parallel matrix-multiplication based $k$NN search module. Bypasses indexing overhead to query the $k$NN-LM datastore across millions of tokens in real time.
* **[[FAISS-Obsidian-Integration]]**: Used to index the local [[FAISS-Obsidian-Integration]] knowledge vault for live retrieval.

---

## 4. Mathematical Blueprint

Every mathematical equation, operator, and dynamic constraint maps directly to concrete functions and line ranges in our source code.

### A. Transformer Parametric Substrate (`src/rion_transformer.py`)

* **RMSNorm**:
  $$y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2 + \epsilon}} \cdot \gamma_i$$
  Implemented as `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight` in `RMSNorm`.

* **[[Concept-RoPE|RoPE]] Frequencies**:
  $$\theta_i = \theta^{-2(i-1)/d}, \quad \text{freqs}(t) = t \cdot \theta_i$$
  Implemented in `precompute_rope_frequencies`.

* **Apply [[Concept-RoPE|RoPE]]**:
  $$x_{\text{rot}} = x_{\text{complex}} \cdot e^{i \text{freqs}(t)}$$
  Implemented as `torch.view_as_real(x_complex * freqs).reshape(B, H, T, D)` in `apply_rope`.

* **[[Concept-SwiGLU|SwiGLU]] Activation**:
  $$\text{[[Concept-SwiGLU|SwiGLU]]}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$$
  Implemented as `self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))` in `SwiGLU`.

* **Causal Scaled Dot-Product Attention**:
  $$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
  Implemented using `F.scaled_dot_product_attention` in `CausalSelfAttention`.

### B. Memory-Gated Gradient Discounting (`cycle21_ideal_model.py`)

* **L2 Distance to Datastore**:
  $$d_{i, j} = \|H_i - H_{\text{train}, j}\|_2$$
  Implemented as `dists = xp.sqrt(xp.maximum(0.0, H_final_sq + H_train_sq - 2.0 * (H_final @ H_train.T)))`.

* **Core Prediction Entropy**:
  $$H(P_{\text{RNN}})_i = -\sum_v p_{i, v} \log(p_{i, v} + \epsilon)$$
  Implemented as `ents = -xp.sum(p * xp.log(p + 1e-12), axis=1)`.

* **Memory Gating Coefficient**:
  $$\lambda_i = 0.85 \cdot \exp\left(-\frac{d_{\min, i}^2}{0.6}\right) \cdot \frac{H(P_{\text{RNN}})_i}{\log(V)}$$
  Implemented as `lam_i = 0.85 * xp.exp(-(d_mins**2) / 0.6) * ent_norms`.

* **Gated Backpropagation Error**:
  $$\delta_{\text{gated}} = \delta \cdot (1.0 - \lambda_i)$$
  Implemented as `dlog = dlog * (1.0 - lam_i)[:, None]`.

---

## 5. Research Findings & Assets

### A. Optimizer Asset: [[Concept-Muon-Optimizer|Muon]]
- **Category 1 (Better Learning) Survivor**: [[Concept-Muon-Optimizer|Muon]] updates weights by orthogonalizing the momentum matrix using Newton-Schulz iterations for polar decomposition.
- **Performance**: Yielded a **+0.83% to +2.46%** gain over AdamW, with the edge scaling up as model width increases.

### B. Decoupled Memory: [[Concept-Retrieval-Augmented-Generation|Online Editing]]
- **Category 3 (Stop Training So Much) Win**: Proved that injecting or editing a premise in the $k$NN datastore propagates to derived downstream reasoning queries with zero weight updates.
- **Boundary Located**: The editing propagation is *shallow* (accuracy decays as reasoning steps/depth increases).

### C. Variable Compute: [[Concept-Self-Attention|Iterative Looping]]
- **Category 3 Win**: A weight-shared cell trained on composition depths $k \le 6$ successfully runs to $k = 14$ at inference.
- **Boundary Located**: Compounding errors degrade continuous latent looping. Robustness requires intermediate **re-discretization** (discrete tokens or quantized memory reads) between passes.

---

## 6. Directory Map

- `00-Core/`: Core identity, principles, capabilities, and notes (e.g., [[Rion-Project-Notes]]).
- `01-People/`: Collaborators and profiles (e.g., [[Steve]]).
- `02-Projects/`: Development milestones (e.g., [[Rion-125M-Training]], [[FAISS-Obsidian-Integration]]).
- `03-Knowledge/`: Detailed topic pages, landmark papers, and the [[Research-Strategy]].
- `03-Knowledge/companies/`: Tech and car-brand profiles (e.g., [[OpenAI]], [[Tesla]], [[Porsche]]).
- `_fixtures/cars/`: Synthetic car notes (random specs on real models) kept only as kNN test fixtures — excluded from RAG retrieval.
- `04-Concepts/`: Core deep learning and system concepts (e.g., [[Concept-Transformer]], [[Concept-Memory-Gated-Training]]).
- `05-Conversations/`: Transcripts of training reviews and design alignments.
- `06-Decisions/`: Architectural and hyperparameter records.
- `07-Tasks/`: Living TODOs (e.g., [[Current-Tasks]]).
- `08-Lessons/`: Hard-won empirical insights (e.g., FP8 scaling, Windows torch.compile limits).
- `11-References/`: Source logs, mathematical proofs, and development plans (e.g., [[TRAINING_LOG]], [[RESULTS_VALIDITY_PROTOCOL]]).

---

## Related Documents
- [[Rion-Architecture]]
- [[Research-Strategy]]
- [[Project-Assumptions]]
- [[Research-Cookbook]]
