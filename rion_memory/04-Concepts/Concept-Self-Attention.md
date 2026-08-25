---
type: knowledge
description: An attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence.
domain: deep_learning, attention
confidence: 100
---

# Concept: Self-Attention

## Definition

Self-attention (or intra-attention) is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. It calculates a weighted sum of values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

## Context

Self-attention is the core building block of the Transformer architecture. Instead of processing tokens sequentially (like LSTMs), it allows each token to attend to every other token in the sequence simultaneously, enabling highly parallel training.

## How It Works

1. **Linear Projections**: Map input representation $X$ to Query ($Q$), Key ($K$), and Value ($V$) matrices using learned weights $W_Q$, $W_K$, and $W_V$:
   $$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$
2. **Scaled Dot-Product**: Calculate similarity between queries and keys, scaled by the square root of the key dimension $d_k$ to prevent extremely large values:
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
3. **Multi-Head Attention**: Perform the attention function in parallel over $h$ different projection heads, concatenating the outputs and projecting them back.

## Examples

- Causal Self-Attention: In decoder models like [[Rion]], future tokens are masked out (using a lower-triangular mask $-\infty$ above the diagonal) to prevent looking ahead.
- Bidirectional Self-Attention: In encoder models like [[BERT]], tokens can attend to both left and right contexts.

## Related Concepts

- [[Concept-Transformer]]
- [[Rion-Architecture]]

## Contradictions

- High Memory Footprint: Storing the $N \times N$ attention matrix requires substantial VRAM, which scales quadratically with sequence length. Techniques like [[Concept-FlashAttention|FlashAttention]] (Causal SDPA) optimize this by computing softmax block-by-block.

## References

- Vaswani et al. (2017) "[[Attention-Is-All-You-Need]]"
- `src/rion_transformer.py`
