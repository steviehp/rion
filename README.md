# Rion

Can a small **476M-parameter** language model built from scratch run fast *and* accurately on normal local hardware?

Commercial LLMs need tens of billions of parameters largely because they memorize world facts inside their weights. **Rion** tests a simpler split: keep the neural network small so it runs in milliseconds, push **facts** out to local search over a markdown vault, and push **math/system queries** out to Python tools — spending the model's weights on reasoning, formatting, and routing instead of memorization.

---

## Key Results

| Milestone | Measured Result |
| :--- | :--- |
| **Core Model (`rion-500m`)** | **475.9M params** built & pretrained from scratch in PyTorch (`24L × 1280D × 20H`, RMSNorm, SwiGLU, RoPE, 32k SentencePiece byte-fallback tokenizer) |
| **Factual Q&A Accuracy** | **92.5%** with gated 1-call local retrieval (`~180 ms/turn` on a single GPU), up from `14–35%` weights-only |
| **SFT Throughput** | **~21,000 tok/s** on a single 16 GB consumer GPU |
| **Function-Preserving Growth (`rion-4b`)** | Stretched trained `476M → 3.46B` (`66L × 2048D × 32H`, `4096` context) with **`max \|Δlogit\| = 6.0e-4`** and **100% argmax agreement** |
| **Single-GPU `3.46B` Training** | Fits inside **12–13 GiB VRAM** on a single 16 GB GPU using block-coordinate BAdam / rank-1 APOLLO, chunked cross-entropy, and gradient checkpointing |
| **kNN-LM Domain Split** | Drops in-domain vault perplexity **`13.1 → 3.9`** (no gain on out-of-domain general text) |

---

## How One Chat Turn Works

```text
User Question
     │
     ▼
1. Intent & Retrieval Gate (src/mouth.py, src/route_dispatch.py)
   ├─ Math expression?       ──► AST-safe Python calculator (skips LLM guesswork)
   ├─ Smalltalk / comparison? ──► Skip search (avoids retrieval distraction)
   └─ Factual / follow-up?    ──► Resolve pronouns ("when was IT founded?" -> active topic)
                                  and pull top-k chunks from the markdown vault
     │
     ▼
2. Rion Transformer + Task LoRA (src/rion_transformer.py, src/lora.py)
   └─ KV-cached streaming decode over retrieved context + Hot/Warm conversation memory
     │
     ▼
3. Grounded Vault Edits (src/mesh_ops.py)
   └─ Any proposed knowledge-graph link is rejected unless both notes appeared in that
      turn's retrieved chunks (prevents hallucination loops), logged to an undoable JSONL journal
```

---

## Lessons from 89 Experiment Cycles (`cycles/`)

Every major design choice was benchmarked before shipping — and ideas that lost were cut:

- **1-step gated search beat 3-step "Think → Search → Think" (`cycle77`, `cycle80`):** Having a 500M model rewrite its own search queries performed *worse* than searching the raw user question once, and cost `3×` the latency. Adding a retrieve-or-not gate in front of 1-call RAG hit **92.5%** at **0.18 s/turn**.
- **Data concentration beat raw dataset size (`rion-500m-rag-mt2`):** 186 multi-turn anti-echo examples (`0.2%` of the SFT mix) got drowned out; upsampling 138 entities to `4.1%` eliminated multi-turn parroting completely (`0/72` echo failures, `0/72` cross-turn contamination).
- **Two subtle PyTorch/math bugs caught during `500M → 3.46B` model stretching (`grow_rion.py`):**
  1. **RMSNorm $\epsilon$ scaling:** Widening hidden dimension `1280 → 2048` shifts `rsqrt(mean(x²) + eps)` unless `eps` scales by `d_old / d_new` (`1e-6 → 6.25e-7`).
  2. **Complex RoPE corruption:** Calling `model.to(torch.bfloat16)` casts `complex64` RoPE frequency buffers to real `bf16` and silently zeroes out the imaginary component (collapsing val loss `0.945 → 4.83`). Fixed via `cast_params_()` in `src/rion_transformer.py`.

---

## Project Layout

```text
src/
  rion_transformer.py   # Custom PyTorch Transformer (125M / 350M / 500M / 1B / 4B presets)
  lora.py               # Per-role LoRA adapters
  mouth.py              # Intent parser, pronoun resolver, and retrieval gate
  memory.py             # Hot / Warm / Cold conversation memory (compress-not-clear)
  mesh_ops.py           # Retrieval-grounded markdown knowledge-graph edits + undo journal
  tool_dispatch.py      # AST-safe calculator + runtime result override
  tool_shell.py         # Read-only shell tool allowlist
  optim/                # Block-coordinate BAdam + SOAP optimizers for 16 GB VRAM 4B runs
cycles/                 # 80+ standalone ablation scripts, trace generators, and pretrain loop
rion_memory/            # Local markdown knowledge vault (~220 linked notes)
docs/                   # Architecture specs, vault audits, and full training/ablation log
run_vault_indexer.py    # Embeds rion_memory/ into data/vault_index.pt
run_rag.py              # Interactive multi-turn RAG chat CLI
run_serving.py          # Local HTTP serving endpoint
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
# Linux (CachyOS / Arch / Ubuntu):
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch for your driver first, then project deps:
pip install -r requirements.txt
```

Optional Linux / Blackwell 16 GB training speedups:
```bash
pip install apollo-torch torchao
```

### 2. Copy Weights & Tokenized Corpus (Not Stored in Git)

Checkpoints (`*.pt`) and tokenized binary shards (`*.bin`) are gitignored due to GitHub's 100 MB file limit. When moving between machines (e.g., to a Linux eGPU worker), copy only what you need (~22 GB total):

- `checkpoints/rion-500m-rag-mt2/best.pt` (`1.9 GB`) — finished `500M` chat/RAG checkpoint
- `checkpoints/rion-4b-healed/step_25000.pt` (`6.8 GB`) — resumable `3.46B` (`ctx=4096`) healing checkpoint
- `data/pretrain_v2/` (`13.0 GB`: `train.bin`, `val.bin`, `meta.json`) — pre-tokenized 7B-token memmap corpus

### 3. Build the Vault Index & Chat (`rion-500m`)

```bash
python run_vault_indexer.py --vault rion_memory --output data/vault_index.pt
python run_rag.py
```

### 4. Resume `rion-4b` (`3.46B`) Healing Pretrain on Linux / CachyOS (16 GB eGPU)

If your machine has both an internal laptop GPU and an external 16 GB GPU (e.g., RTX PRO 2000 Blackwell over M.2/OCuLink), pass `--gpu "pro 2000"` so it pins directly to the 16 GB card:

```bash
# Option A: Resume exact BAdam run at step 25,000 with Linux per-block torch.compile + chunked loss
python cycles/pretrain_500m.py \
    --gpu "pro 2000" \
    --model 4b \
    --data data/pretrain_v2 \
    --resume checkpoints/rion-4b-healed/step_25000.pt \
    --out checkpoints/rion-4b-healed \
    --max-steps 150000 \
    --batch-size 1 \
    --accum 4 \
    --max-lr 1e-4 \
    --min-lr 1e-5 \
    --warmup 2000 \
    --badam \
    --compile \
    --ckpt-every 2

# Option B: Train all 66 layers every step (no BAdam block freezing) using APOLLO-Mini
python cycles/pretrain_500m.py \
    --gpu "pro 2000" \
    --model 4b \
    --data data/pretrain_v2 \
    --resume checkpoints/rion-4b-healed/step_25000.pt \
    --out checkpoints/rion-4b-healed \
    --max-steps 150000 \
    --batch-size 1 \
    --accum 4 \
    --max-lr 1e-4 \
    --min-lr 1e-5 \
    --warmup 2000 \
    --optimizer apollo \
    --compile
```
*(Add `--fp8` when `torchao` is installed on a Blackwell GPU to enable `Float8Linear` Tensor Core matmuls).*

To pause cleanly at any point without losing progress, create an empty `PAUSE` file inside the output checkpoint folder:
```bash
touch checkpoints/rion-4b-healed/PAUSE
```
