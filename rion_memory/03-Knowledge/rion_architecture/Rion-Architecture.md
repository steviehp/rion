---
type: knowledge
description: Rion is a parametric core + decoupled non-parametric memory system.
domain: deep_learning, systems
confidence: 100
---

# [[Rion]] Architecture

## Definition

[[Rion]] is a parametric core + decoupled non-parametric memory system. The parametric core is a decoder-only transformer trained to reason and generate language. The non-parametric memory is a kNN [[Concept-Vector-Database|vector database]] holding facts, updated independently of the core.

## Context

Standard [[Concept-Large-Language-Model|LLMs]] are large because they bake facts into weights during training. [[Rion]] separates concerns: the core learns *how* to reason, the kNN database stores *what* to know. This allows the core to stay small while knowledge scales independently.

## Architecture Components

### Parametric Core (rion_transformer.py)
- **RMSNorm**: Faster than LayerNorm, eliminates mean-centering
- **[[Concept-SwiGLU|SwiGLU]] FFN**: $\text{[[Concept-SwiGLU|SwiGLU]]}(x) = (\text{SiLU}(xW_{gate}) \odot xW_{up}) W_{down}$
- **[[Concept-RoPE|RoPE]]**: Rotary Positional Embeddings encoded into Q/K via complex polar rotation
- **Causal SDPA**: Flash-attention-compatible scaled dot-product attention
- **Weight Tying**: $W_{lm\_head} = W_{tok\_emb}$

### Scale Configs
| Model | Layers | Heads | d_model | d_ff | Params |
|---|---|---|---|---|---|
| [[Rion]]-125M | 12 | 12 | 768 | 3072 | ~125M |
| [[Rion]]-350M | 24 | 16 | 1024 | 2816 | ~350M |
| [[Rion]]-1B | 24 | 16 | 2048 | 5632 | ~1B |

### Non-Parametric Memory (kNN Database)
- Hidden states from training stored as keys
- CuPy GEMM-based parallel L2 distance search
- Gating coefficient $\lambda$ scales down gradients on tokens with close database matches

### [[Concept-C-Suite-Architecture|C-Suite]] Multi-Agent Layer
- Canonical roles (`docs/roles.md`): CIO=Mouth (input digest), CEO=dispatch/validate, CRO=retrieval, CTO=Stomach (generate), CFO=token metering, CPO=format
- Rules-based Mouth→CEO→Stomach pipeline (sequential on one GPU; per-role LoRA adapters)
- Memory compaction is infrastructure (`src/memory.py`, Hot→Warm), **not** the CFO — the CFO only meters tokens/latency/budget
- KV-cache serialized to `.kvc` files, hot-loaded to VRAM
- (Historical) an earlier design coordinated CEO/CFO/CTO/CMO over a JSON blackboard (Cycle 42 DAG)

## Examples

- Phase 1: [[Rion]]-125M trained 50k steps on TinyStories, val PPL 3.30
- Cycle 42: [[Concept-C-Suite-Architecture|C-Suite]] DAG achieved 1.24x speedup vs serial pipeline

## Related Concepts

- [[Concept-Memory-Gated-Training]]
- [[Concept-kNN-Retrieval]]
- [[Concept-Breathe-Cycle]]
- [[Concept-C-Suite-Architecture]]
- [[Concept-KV-Cache-Serialization]]

## Contradictions

None known. All components have been empirically validated across cycles 1–43.

## References

- `src/rion_transformer.py`
- `cycles/train_1b.py`
- `cycles/cycle21_ideal_model.py`
- [[Rion]]

## Linked Memories

- [[Rion-125M-Training]]
- [[Capabilities]]
- [[Purpose]]
