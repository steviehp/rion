# Rion: Parametric Core, Decoupled Memory, and Asynchronous C-Suite Multi-Agent Architecture

Rion is an integrated, resource-constrained language model architecture designed to run capable reasoning systems on low-spec local devices ("shitboxes"). 

Instead of building massive monolithic models, Rion decouples factual memorization, logic reasoning, and sequential context tracking into separate parametric and non-parametric departments, maximizing intelligence density per parameter.

---

## 1. The Core Philosophy

Rion is built on three central theses:

* **Separate the machinery from the knowledge.** The ability to *talk* (grammar, composition, reasoning logic) is parameter-light. The reason commercial models are massive is that they *memorize the world*. By outsourcing facts to a non-parametric nearest-neighbor ($k$NN) retrieval database, the parametric core can stay tiny.
* **Gated parametric learning (Equation 3).** If the core tries to memorize what's already in the database, it wastes capacity. Rion uses an online memory-gated training rule to actively scale down gradient updates on matching tokens, forcing the core to remain underfit on facts and allocate its capacity entirely to reasoning structure.
* **Discovery capacity vs. Storage capacity ($C_{learn} \gg C_{store}$).** Optimization in non-convex landscapes requires high-dimensional space to escape local minima ($C_{learn}$). Once found, these circuits can be compressed and housed in a much smaller footprint ($C_{store}$). Rion implements a dynamic **Breathe Cycle** (Grow $\rightarrow$ Prune $\rightarrow$ Regrow & Rewind) to let size emerge from the learning trajectory itself.

---

## 2. Integrated System Architecture

Rion achieves local edge deployment by combining the parametric core with an asynchronous multi-agent coordination system:

```
                  [User Directive]
                         │
                         ▼
        ┌──────────────────────────────────┐
        │       CEO (Hiring Manager)       │
        └────────────────┬─────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │ CFO (Mouth Memory & Compactor)   │ <───> [kNN-LM Datastore]
        └────────────────┬─────────────────┘
                         │ (Structured JSON Board)
                         ▼
        ┌──────────────────────────────────┐
        │   CTO (Stomach Coder Sandbox)    │ 
        └────────────────┬─────────────────┘
                         │
                         ▼
        ┌──────────────────────────────────┐
        │     CEO (Subprocess Compiler)    │
        └────────────────┬─────────────────┘
                         │ (If verified)
                         ▼
        ┌──────────────────────────────────┐
        │    CMO (Documentation / User)    │
        └──────────────────────────────────┘
```

* **The C-Suite Blackboard (`workspace.json`)**: An asynchronous single-source of truth. Agents read and write flat variables rather than raw conversation logs, ensuring predictable prompt structures and preserving KV-cache reuse.
* **CFO Context Compaction**: A sliding-resolution narrative memory manager. It evicts old turns from **Hot verbatim** into **Warm summaries**, which are further compacted into a fact-dense **Cold backstory** paragraph. This bounds context size to $O(1)$ and protects VRAM from $O(N^2)$ KV-cache explosion.
* **Mouth-Stomach Partitioning**: The "Mouth" (a fast, lightweight parser) digests raw documents into structured state parameters, while the "Stomach" (the core model) reasons strictly over this clean state, eliminating context window bloat.
* **KV-Cache Serialization & Hot-Loading**: Static system prompts are prefilled once, serialized to disk (`.kvc` files), and hotloaded directly to GPU VRAM to bypass the prefill compute bottleneck.

---

## 3. Technology Stack

### A. Deep Learning Core (Parametric Substrate)
* **Custom Decoder-only Transformer** ([rion_transformer.py](file:///c:/Programs/rion/src/rion_transformer.py)): Built from scratch in PyTorch, featuring:
  * **RMSNorm**: Simpler and faster than LayerNorm, eliminating mean-centering.
  * **SwiGLU FFN**: Parameter-efficient gated activation function replacing traditional MLP blocks.
  * **Rotary Positional Embeddings (RoPE)**: Absolute position embedding encoded directly into key and query states via complex polar coordinates.
  * **Weight Tying**: Parameter sharing between token embeddings and the final output projection head.

### B. Scale Configurations & Training Parameters
We scale Rion across three predefined architectural profiles:
* **Rion-125M** (`RionConfig.rion_125m`): 12 layers, 12 attention heads, $d_{model} = 768$, $d_{ff} = 3072$, context length 1024, vocabulary size 32000.
* **Rion-350M** (`RionConfig.rion_350m`): 24 layers, 16 attention heads, $d_{model} = 1024$, $d_{ff} = 2816$, context length 1024, vocabulary size 32000.
* **Rion-1B** (`RionConfig.rion_1b`): 24 layers, 16 attention heads, $d_{model} = 2048$, $d_{ff} = 5632$, context length 1024, vocabulary size 32000.

### C. Large-Scale Multi-Phase Training Schedule ([train_1b.py](file:///c:/Programs/rion/cycles/train_1b.py))
* **Phase 1 (125M)**: batch size 8, gradient accumulation steps 8 (effective batch size 64), learning rate range $[6\times 10^{-5}, 6\times 10^{-4}]$ with a 500-step linear warmup and cosine decay over 50,000 steps.
* **Phase 2 (350M)**: batch size 4, gradient accumulation steps 16 (effective batch size 64), learning rate range $[3\times 10^{-5}, 3\times 10^{-4}]$ with a 1000-step linear warmup and cosine decay over 100,000 steps.
* **Phase 3 (1B)**: batch size 2, gradient accumulation steps 32 (effective batch size 64), learning rate range $[2\times 10^{-5}, 2\times 10^{-4}]$ with a 2000-step linear warmup and cosine decay over 200,000 steps.
* **GPU Target & Selection**: Automatic UUID-level device pinning (`CUDA_VISIBLE_DEVICES`) prevents multi-GPU collisions and pins training directly to target hardware (e.g., NVIDIA RTX Blackwell GPU).

### D. Vector Accelerator & Database Search
* **CuPy GEMM Lookup**: Custom CUDA-accelerated parallel matrix-multiplication based $k$NN search module. Bypasses indexing overhead to query the $k$NN-LM datastore across millions of tokens in real time ([cycle21_ideal_model.py](file:///c:/Programs/rion/cycles/cycle21_ideal_model.py)).

### E. Multi-Agent Orchestrator & Sandbox Environment
* **Process Isolation Sandbox**: CTO code validation runs inside clean, isolated subprocesses utilizing Layer A verification assertions ([cycle28_unified_mouth_stomach_csuite.py](file:///c:/Programs/rion/cycles/cycle28_unified_mouth_stomach_csuite.py)).
* **GIL-Free Parallel Batching IPC**: A socket-based IPC system supporting parallel batch queues to eliminate Python's Global Interpreter Lock (GIL) overhead ([cycle31_batching_benchmark.py](file:///c:/Programs/rion/cycles/cycle31_batching_benchmark.py)).
* **Obsidian-Style Employee Spawning**: Automated recruitment protocol that dynamically spins up subagent roles from local markdown skill cards ([cycle30_dynamic_spawning.py](file:///c:/Programs/rion/cycles/cycle30_dynamic_spawning.py)).

### F. Control Dashboard (C-Suite Monitor)
* **API Backend**: Lightweight Python `http.server` backend with multithreaded routing endpoints (`/api/board`, `/api/run`, `/api/reset`) ([cycle32_gui_server.py](file:///c:/Programs/rion/cycles/cycle32_gui_server.py)).
* **UI Frontend**: Responsive dark-theme glassmorphism interface featuring real-time employee states, task chronicle tracking, and output logs ([src/gui/index.html](file:///c:/Programs/rion/src/gui/index.html)).

---

## 4. The Complete Mathematical Blueprint (Math vs. Code)

Every mathematical equation, operator, and dynamic constraint maps directly to concrete functions and line ranges in our source code.

### A. Transformer Parametric Substrate (`src/rion_transformer.py`)

| Component & Equation | PyTorch Implementation & File Reference |
| :--- | :--- |
| **RMSNorm**<br>$y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2 + \epsilon}} \cdot \gamma_i$ | `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight` in [RMSNorm](file:///c:/Programs/rion/src/rion_transformer.py#L90-L102) |
| **RoPE Frequencies**<br>$\theta_i = \theta^{-2(i-1)/d}$<br>$\text{freqs}(t) = t \cdot \theta_i$ | `freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))` in [precompute_rope_frequencies](file:///c:/Programs/rion/src/rion_transformer.py#L108-L120) |
| **Apply RoPE**<br>$x_{\text{rot}} = x_{\text{complex}} \cdot e^{i \text{freqs}(t)}$ | `torch.view_as_real(x_complex * freqs).reshape(B, H, T, D)` in [apply_rope](file:///c:/Programs/rion/src/rion_transformer.py#L122-L138) |
| **SwiGLU Activation**<br>$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$ | `self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))` in [SwiGLU](file:///c:/Programs/rion/src/rion_transformer.py#L235-L250) |
| **Causal Scaled Dot-Product Attention**<br>$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$ | `F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)` in [CausalSelfAttention](file:///c:/Programs/rion/src/rion_transformer.py#L144-L230) |
| **Weight Tying**<br>$W_{\text{lm\_head}} = W_{\text{tok\_emb}}$ | `self.lm_head.weight = self.tok_emb.weight` in [RionTransformer.\_\_init\_\_](file:///c:/Programs/rion/src/rion_transformer.py#L307-L308) |

### B. Memory-Gated Gradient Discounting (Equation 3)

| Component & Equation | PyTorch/CuPy Implementation & File Reference |
| :--- | :--- |
| **L2 Distance calculation to datastore**<br>$d_{i, j} = \|H_i - H_{\text{train}, j}\|_2$ | `dists = xp.sqrt(xp.maximum(0.0, H_final_sq + H_train_sq - 2.0 * (H_final @ H_train.T)))` in [cycle21_ideal_model.py](file:///c:/Programs/rion/cycles/cycle21_ideal_model.py#L162-L167) |
| **Core Prediction Entropy**<br>$H(P_{\text{RNN}})_i = -\sum_v p_{i, v} \log(p_{i, v} + \epsilon)$ | `ents = -xp.sum(p * xp.log(p + 1e-12), axis=1)` in [cycle21_ideal_model.py](file:///c:/Programs/rion/cycles/cycle21_ideal_model.py#L168) |
| **Normalized Entropy Weight**<br>$\text{ent\_norms}_i = H(P_{\text{RNN}})_i / \log(V)$ | `ent_norms = ents / max_entropy` in [cycle21_ideal_model.py](file:///c:/Programs/rion/cycles/cycle21_ideal_model.py#L169) |
| **Memory Gating Coefficient**<br>$\lambda_i = 0.85 \cdot \exp\left(-\frac{d_{\min, i}^2}{0.6}\right) \cdot \text{ent\_norms}_i$ | `lam_i = 0.85 * xp.exp(-(d_mins**2) / 0.6) * ent_norms` in [cycle21_ideal_model.py](file:///c:/Programs/rion/cycles/cycle21_ideal_model.py#L170) |
| **Gated Backpropagation Error**<br>$\delta_{\text{gated}} = \delta \cdot (1.0 - \lambda_i)$ | `dlog = dlog * (1.0 - lam_i)[:, None]` in [cycle21_ideal_model.py](file:///c:/Programs/rion/cycles/cycle21_ideal_model.py#L173-L174) |

### C. Structured Pruning, Regrowth, & Weight Rewinding

| Component & Equation | PyTorch Implementation & File Reference |
| :--- | :--- |
| **Taylor Importance**<br>$I_j = \sum_{\text{seq}} \left\| a_j \cdot \frac{\partial L}{\partial a_j} \right\|_2$ | `act = ffn_outputs; grad = ffn_outputs.grad; importance = torch.abs(act * grad).sum(dim=(0, 1))` in [cycle33_plasticity_lifecycle.py](file:///c:/Programs/rion/cycles/cycle33_plasticity_lifecycle.py#L264-L267) |
| **Pruning Activation Masking**<br>$a'_j = a_j \cdot \text{mask}_j \quad (\text{mask}_j = 0)$ | `activation = activation * neuron_mask.view(1, 1, -1)` in [MaskedSwiGLU](file:///c:/Programs/rion/cycles/cycle33_plasticity_lifecycle.py#L74-L93) |
| **Linear Mode Connectivity Rewinding**<br>$W_{j} \leftarrow W_{j}^{(t=100)}$ | `gate_proj.weight[idx, :] = cached_state_dict[...][idx, :]` in [cycle33_plasticity_lifecycle.py](file:///c:/Programs/rion/cycles/cycle33_plasticity_lifecycle.py#L301-L307) |
| **Local Capability Elasticity**<br>$E_c(h) \approx \frac{C(h + \Delta h) - C(h)}{\Delta h}$ | Evaluated dynamically as validation sequence retrieval accuracy over parameter footprint differences. |

### D. Multi-Agent Organization and Workspace Schema

| Component & Equation | Python Implementation & File Reference |
| :--- | :--- |
| **Jaccard similarity match for hiring**<br>$\text{Similarity} = \frac{\|S_{\text{task}} \cap S_{\text{keywords}}\|}{\|S_{\text{task}} \cup S_{\text{keywords}}\|\vphantom{\hat{x}}}$ | `similarity = len(task_words & key_words) / len(task_words | key_words)` in [cycle32_gui_server.py](file:///c:/Programs/rion/cycles/cycle32_gui_server.py#L99-L115) |
| **Context Resolution Compaction**<br>$\text{Context} = [ \text{Hot} ] + [ \text{Warm} ] + [ \text{Cold} ]$ | CFO compaction pipeline executing sliding-window summary reductions inside [workspace.json](file:///c:/Programs/rion/scratch/csuite_sandbox/workspace.json) state variables. |

### E. Legacy Core and Optimization (MLP Substrate)

| Math | Code (`src/seq_lm.py` / `cycles/cycle7_full.py`) |
| :--- | :--- |
| Hidden state: $A_1 = \tanh(X W_1 + b_1)$ | `self.A1 = np.tanh(X @ self.W1 + self.b1)` |
| Output dist: $p = \mathrm{softmax}(A_1 W_2 + b_2)$ | `return _softmax(self.A1 @ self.W2 + self.b2)` |
| Cross-entropy: $L = -\frac{1}{n}\sum_i \log p_{i, y_i}$ | `-np.log(p[np.arange(n), Y] + 1e-12).mean()` |
| Current size: $h = \text{width}(W_1)$ | `return self.W1.shape[1]` |
| Output error: $\delta = (p - Y_{\text{oh}})/n$ | `dlog = (p - Yoh) / nb` |
| $\nabla W_2 = A_1^\top \delta,\quad \nabla b_2 = \sum_i \delta_i$ | `g['W2'] = net.A1.T @ dlog;  g['b2'] = dlog.sum(0)` |
| Hidden error: $\delta_1 = (\delta W_2^\top)\odot(1-A_1^2)$ | `dA1 = (dlog @ net.W2.T) * (1 - net.A1 ** 2)` |
| $\nabla W_1 = X^\top \delta_1,\quad \nabla b_1 = \sum_i \delta_{1,i}$ | `g['W1'] = Xtr[b].T @ dA1;  g['b1'] = dA1.sum(0)` |
| First moment: $m \leftarrow \beta_1 m + (1-\beta_1)g$ | `M[kk] = bb1 * M[kk] + (1 - bb1) * g[kk]` |
| Second moment: $v \leftarrow \beta_2 v + (1-\beta_2)g^2$ | `Vv[kk] = bb2 * Vv[kk] + (1 - bb2) * g[kk] ** 2` |
| Corrected moments: $\hat m = m/(1-\beta_1^t),\ \hat v = v/(1-\beta_2^t)$ | `mh = M[kk]/(1 - bb1**t);  vh = Vv[kk]/(1 - bb2**t)` |
| Step update: $\theta \leftarrow \theta - \eta\,\hat m/(\sqrt{\hat v}+\epsilon)$ | `setattr(net, kk, getattr(net,kk) - lr*mh/(np.sqrt(vh)+eps))` |

---

## 5. File Map & Directory Structure

```
rion/
├── src/
│   ├── rion_transformer.py  # Decoder-only SwiGLU/RMSNorm/RoPE Transformer with KV-Cache
│   ├── tokenizer.py         # Custom BPE subword tokenizer (SentencePiece wrapper)
│   ├── seq_lm.py            # Legacy MLP character language model
│   ├── seq_rnn.py           # Legacy RNN character language model
│   └── gui/
│       ├── index.html       # C-Suite monitor panel markup
│       ├── style.css        # Glassmorphic dark-theme styles
│       └── app.js           # Client-side dynamic state updates
├── cycles/
│   ├── cycle21_ideal_model.py  # GPU-accelerated gated gradient training loop (CuPy)
│   ├── cycle26_kv_cache.py     # KV-Cache serialization and hot-loading
│   ├── cycle28_unified_mouth_stomach_csuite.py  # Integrated C-Suite multi-turn simulation
│   ├── cycle29_knn_benchmark.py # Latency benchmark for nearest-neighbor search
│   ├── cycle30_dynamic_spawning.py # Dynamic employee personas and Obsidian skill cards
│   ├── cycle31_batching_benchmark.py # GIL-free parallel batching IPC queue benchmark
│   ├── cycle32_gui_server.py   # HTTP API server backend for the C-Suite dashboard
│   ├── cycle33_plasticity_lifecycle.py # Matched-size training, pruning, and regrowth sweep
│   └── train_1b.py             # Multi-phase training script (125M / 350M / 1B profiles)
└── data/
    ├── cycle29_knn_benchmark.png
    ├── cycle31_batching_benchmark.png
    └── cycle33_plasticity_lifecycle.png # Evaluation output plot for Cycle 33
```
