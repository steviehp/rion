---
type: concept
tags: [deep-learning, optimization]
---

# Concept: KV Cache

## Definition
The Key-Value (KV) Cache is an inference-time optimization that stores the computed Key ($K$) and Value ($V$) projection states of past tokens in the Transformer's [[Concept-Self-Attention|self-attention]] layers, avoiding redundant calculations for subsequent tokens.

## Context
During autoregressive generation, the model generates one token at a time. Without a KV cache, the model would have to recompute $Q$, $K$, and $V$ for all previous tokens in the sequence at every step, turning inference from $O(T)$ to $O(T^2)$ compute. [[Rion]] implements static KV-cache serialization (`.kvc` files) to bypass prefill latency.

## Memory Trade-off
While the KV cache saves massive computation, it consumes significant GPU memory. The size of the KV cache scales linearly with batch size, context length, number of layers, and hidden dimension, making it a primary VRAM bottleneck at scale.

## Related Concepts
- [[Concept-Self-Attention]]
- [[Rion-Architecture]]
