---
type: concept
tags: [deep-learning, architecture]
---

# Concept: Rotary Position Embedding (RoPE)

## Definition
Rotary Position Embedding (RoPE) is a relative position encoding method that encodes positional information by multiplying the Query and Key representations by a rotation matrix, rotating them in the 2D complex plane.

## Context
RoPE is the standard positional encoding used in modern [[Concept-Large-Language-Model|LLMs]], including [[Llama-3]] and [[Rion]]. It combines the absolute position encoding's simplicity with the relative position encoding's ability to generalize to longer context windows.

## Mathematical Formulation
For a vector $x$ at position $t$, RoPE applies a rotation:
$$R_{\Theta, t}^d x = 	ext{diag}\left(R_{	heta_1, t}, R_{	heta_2, t}, \dots, R_{	heta_{d/2}, t}
ight) x$$
where $R_{	heta_i, t}$ is a 2D rotation matrix with angle $t	heta_i$. This ensures that the dot product of queries and keys depends only on their relative distance $m - n$.

## Related Concepts
- [[Concept-Self-Attention]]
- [[Rion-Architecture]]
