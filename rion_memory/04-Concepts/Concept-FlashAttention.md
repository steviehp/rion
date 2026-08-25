---
type: knowledge
description: An algorithm that reorders the attention computation to minimize GPU memory reads and writes, achieving significant speedups.
domain: deep_learning, attention
confidence: 100
---

# Concept: FlashAttention

## Definition
FlashAttention is an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU High Bandwidth Memory (HBM) and GPU SRAM, speeding up attention computation and reducing its memory footprint.

## Context
Standard [[Concept-Self-Attention|self-attention]] has $O(T^2)$ time and space complexity, which is dominated by memory bandwidth bottlenecks (memory-bound operations) rather than compute bottlenecks. FlashAttention solves this by computing the softmax reduction incrementally without materializing the full $T \times T$ attention matrix in HBM. [[Rion]] utilizes FlashAttention via PyTorch's `F.scaled_dot_product_attention`.

## How It Works
1. **Tiling**: Splits the Query ($Q$), Key ($K$), and Value ($V$) matrices into blocks and loads them from HBM to SRAM.
2. **Incremental Softmax**: Computes the softmax scaling factor and running sum of exponentials block-by-block, updating the output representation on the fly.
3. **Recomputation in Backpropagation**: Does not store the intermediate attention matrix from the forward pass. Instead, it recomputes it during the backward pass using the tiled activations in SRAM, saving massive amounts of VRAM.

## Related Concepts
- [[Concept-Self-Attention]]
- [[Concept-Transformer]]
- [[Rion-Architecture]]

## References
- Dao et al. (2022) "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
- `src/rion_transformer.py`
