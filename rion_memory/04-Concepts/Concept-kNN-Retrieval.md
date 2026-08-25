---
type: knowledge
description: At inference time, the model queries a pre-built vector database of (hiddenstate → token) pairs using L2…
domain: retrieval, information_retrieval
confidence: 100
---

# Concept: kNN-LM Retrieval

## Definition

At inference time, the model queries a pre-built [[Concept-Vector-Database|vector database]] of (hidden_state → token) pairs using L2 nearest-neighbor search. Retrieved token distributions are interpolated with the model's own softmax output to produce the final prediction.

## Context

From Khandelwal et al. (kNN-LM, 2020). [[Rion]] uses this as the foundation for its non-parametric memory layer. The database holds hidden states from training (or from a curated knowledge corpus), and at inference the model blends its parametric distribution with a database-retrieved distribution.

## How It Works

1. Encode input context → hidden state $h$
2. Query kNN database: find K nearest neighbors by L2 distance to $h$
3. Retrieve associated tokens $y_1...y_K$ and distances $d_1...d_K$
4. Compute retrieval distribution: $p_{kNN}(y) \propto \sum_k \exp(-d_k) \cdot \mathbb{I}(y_k = y)$
5. Interpolate: $p_{final} = (1-\lambda) \cdot p_{LM} + \lambda \cdot p_{kNN}$

[[Rion]] extends this with **[[Concept-Memory-Gated-Training|memory-gated training]]** to actively prevent the core from re-learning what's in the database.

## Examples

- Cycle 29: CuPy GEMM kNN search benchmarked at varying database scales (10K, 100K, 1M tokens)
- Cycle 21: GPU-accelerated gated gradient training loop implemented

## Related Concepts

- [[Concept-Memory-Gated-Training]]
- [[Concept-C-Suite-Architecture]]
- [[FAISS-Obsidian-Integration]]
- [[Rion-Architecture]]

## Contradictions

- Retrieval latency grows with database size — see [[Limitations]] for the bottleneck issue.

## References

- `cycles/cycle21_ideal_model.py`
- `cycles/cycle29_knn_benchmark.py`

## Linked Memories

- [[Rion-125M-Training]]
- [[Purpose]]
