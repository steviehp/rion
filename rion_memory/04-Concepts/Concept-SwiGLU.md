---
type: concept
tags: [deep-learning, architecture]
---

# Concept: SwiGLU

## Definition
SwiGLU is a Gated Linear Unit (GLU) activation function that uses the Swish (SiLU) activation function. It replaces traditional MLP activation blocks in Transformer feed-forward networks (FFN), improving learning capacity.

## Context
SwiGLU is used in modern high-performance architectures like [[Llama-3]] and [[Rion]]. It provides a more expressive gating mechanism, allowing the model to converge faster and achieve lower loss at equal parameter counts.

## Mathematical Formulation
A SwiGLU layer is defined as:
$$	ext{SwiGLU}(x) = \left(	ext{Swish}(x W_g) \odot (x W_u)
ight) W_d$$
where $W_g$ is the gating weight matrix, $W_u$ is the up-projection weight matrix, $W_d$ is the down-projection weight matrix, and $\odot$ represents element-wise multiplication.

## Related Concepts
- [[Concept-Transformer]]
- [[Rion-Architecture]]
