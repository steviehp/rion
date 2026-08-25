---
type: concept
tags: [deep-learning, architecture]
---

# Concept: Mixture of Experts (MoE)

## Definition
Mixture of Experts (MoE) is a [[Concept-Artificial-Neural-Network|neural network]] design that replaces dense feed-forward network (FFN) layers with a sparse MoE layer containing multiple "experts." A gating network dynamically routes each token to one or more experts, activating only a fraction of the total parameters per forward pass.

## Context
MoE enables scaling a model's capacity (total parameters) without a proportional increase in computational cost (FLOPs per token). Models like [[Mixtral-8x7B]] use MoE to achieve GPT-3.5-class capability at a fraction of the active parameter footprint.

## Key Components
1. **Experts**: Independent feed-forward [[Concept-Artificial-Neural-Network|neural networks]] (FFNs).
2. **Gating Network (Router)**: A parameterized module (often a softmax over a linear projection) that decides which expert(s) should process a given token.
3. **Sparsity**: Only $K$ experts (usually $K=1$ or $K=2$) are active for any token, making the rest of the parameters computationally free for that step.

## Related Concepts
- [[Concept-Transformer]]
- [[Mixtral-8x7B]]
