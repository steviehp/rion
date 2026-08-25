---
type: knowledge
description: A deep learning model architecture based on self-attention mechanisms, avoiding recurrence and convolution.
domain: deep_learning, architectures
confidence: 100
---

# Concept: Transformer Architecture

## Definition

The Transformer is a [[Concept-Artificial-Neural-Network|neural network]] architecture that relies entirely on [[Concept-Self-Attention|self-attention]] mechanisms to compute representations of its input and output without using sequence-aligned RNNs or convolution.

## Context

Introduced by Vaswani et al. in 2017 ("[[Attention-Is-All-You-Need]]"), it has become the dominant paradigm for natural language processing and has expanded into computer vision, audio, and multi-modal AI. [[Rion]]'s parametric core is a decoder-only Transformer.

## How It Works

1. **Multi-Head [[Concept-Self-Attention|Self-Attention]] (MHA)**: Allows the model to jointly attend to information from different representation subspaces at different positions.
2. **Positional Encoding**: Since there is no recurrence, positional information (like sinusoidal or [[Concept-RoPE|RoPE]]) is added to the input embeddings.
3. **Feed-Forward Networks (FFN)**: Applied to each position separately and identically (e.g., using [[Concept-SwiGLU|SwiGLU]] in [[Rion]]).
4. **Layer Normalization / RMSNorm**: Normalizes inputs to layers to stabilize training.
5. **Residual Connections**: Around each of the sub-layers, followed by normalization.

## Examples

- [[Rion]]-125M: A 12-layer decoder-only Transformer core.
- GPT-3 / [[GPT-4]]: Large-scale autoregressive decoder-only Transformers.
- [[BERT]]: An encoder-only Transformer for representation learning.

## Related Concepts

- [[Concept-Self-Attention]]
- [[Rion-Architecture]]
- [[Attention-Is-All-You-Need]]

## Contradictions

- Quadratic complexity: The [[Concept-Self-Attention|self-attention]] mechanism has $O(N^2)$ time and space complexity with respect to sequence length, which is a bottleneck for long contexts.

## References

- Vaswani et al. (2017) "[[Attention-Is-All-You-Need]]"
- `src/rion_transformer.py`
