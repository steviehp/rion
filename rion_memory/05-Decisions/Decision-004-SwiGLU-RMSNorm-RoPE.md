---
type: decision
description: Architectural Decision Record (ADR) detailing the selection of SwiGLU, RMSNorm, and RoPE for Rion's transformer architecture.
domain: machine_learning, architecture
confidence: 100
---

# Decision 004: [[Concept-SwiGLU|SwiGLU]], RMSNorm, and [[Concept-RoPE|RoPE]]

## Status
**APPROVED** (Date: 2026-06-26)

## Context
Traditional transformer architectures (such as GPT-2) utilize GELU/ReLU activations, standard LayerNorm, and absolute positional embeddings. These components are suboptimal for modern, high-efficiency models that need to generalize to long contexts while running on resource-constrained local hardware.

## Decision
We adopted the following modern transformer components for the [[Rion]] architecture:
1. **[[Concept-SwiGLU|SwiGLU]] Activation**: Replaced GELU with Swish-Gated Linear Units, which improve representation capacity and gradient flow.
2. **RMSNorm**: Replaced LayerNorm with Root Mean Square Normalization, which accelerates training and inference by omitting the mean calculation.
3. **[[Concept-RoPE|RoPE]] (Rotary Position Embedding)**: Replaced absolute positional embeddings with relative rotary embeddings, providing superior context-length generalization.

## Consequences
- **Faster Training/Inference**: RMSNorm reduces compute overhead per layer by ~10%.
- **Context Generalization**: [[Concept-RoPE|RoPE]] allows [[Rion]] models pretrained on 2K context windows to scale to 8K and beyond at inference time with minimal performance degradation.
- **Enhanced Capacity**: [[Concept-SwiGLU|SwiGLU]] provides higher training stability and faster convergence per parameter.

## Related Decisions
- [[Decision-003-TinyStories-Dataset]]
