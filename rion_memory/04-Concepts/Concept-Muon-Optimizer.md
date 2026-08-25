---
type: knowledge
description: An optimizer that orthogonalizes update directions using Newton's method for matrix polar decomposition.
domain: deep_learning, optimization
confidence: 100
---

# Concept: Muon Optimizer

## Definition
Muon is an optimization algorithm designed for deep learning that updates weights by orthogonalizing the update directions, typically using Newton's method to compute the polar decomposition of the gradient matrix.

## Context
In the [[Rion]] project, Muon was tested as a Category 1 (Better Learning) optimization probe. While most other optimization tricks failed to show compute-matched wins, Muon successfully survived the validity protocol, yielding a +0.83% to +2.46% performance gain over AdamW, with the edge growing as the model width increases.

## How It Works
1. **Momentum Accumulation**: Like Adam or SGD with momentum, Muon maintains a running average of the gradients.
2. **Orthogonalization**: Instead of scaling by the diagonal variance (like Adam), Muon computes the polar decomposition of the momentum matrix to extract its orthogonal component.
3. **Newton-Schulz Iteration**: A computationally efficient, GPU-friendly iterative method is used to approximate the polar decomposition.
4. **Weight Update**: The weights are updated using the orthogonalized momentum direction, ensuring that updates along different dimensions are orthogonal and have equal scale.

## Related Concepts
- [[Rion-Architecture]]
- [[Research-Strategy]]
- [[Research-Cookbook]]

## References
- `cycles/cycle63b_muon_bakeoff.py`
