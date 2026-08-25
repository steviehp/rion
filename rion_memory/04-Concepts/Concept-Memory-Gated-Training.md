---
type: knowledge
description: Memory-gated training is a modified backpropagation rule where gradient updates are scaled down on tokens whose hidden…
domain: deep_learning, training
confidence: 100
---

# Concept: Memory-Gated Training (Equation 3)

## Definition

Memory-gated training is a modified backpropagation rule where gradient updates are scaled down on tokens whose hidden states closely match an entry in the kNN database. This prevents the core from memorizing facts already stored externally.

## Context

Standard training updates weights for every token equally. Memory-gated training says: if the database already knows this fact (high similarity, low retrieval distance), shrink the gradient so the core doesn't bother learning it parametrically.

## The Math

**Gating Coefficient:**
$$\lambda_i = 0.85 \cdot \exp\left(-\frac{d_{\min,i}^2}{0.6}\right) \cdot \frac{H(P_{RNN})_i}{\log V}$$

**Gated Gradient:**
$$\delta_{gated} = \delta \cdot (1 - \lambda_i)$$

When $d_{\min}$ is small (database match nearby) and entropy is high (model is uncertain), $\lambda$ is high and the gradient is suppressed.

**Target-Aware Variant (Cycle 41):**
$$\lambda_t = \lambda_{base} \cdot \mathbb{I}(y_{db} == y_{true})$$

Only suppress gradients when the database label actually matches the ground truth. If the database is wrong, let the gradient through.

## Examples

- Cycle 41 showed target-aware gating achieved Val PPL 7.01 vs 7.24 for standard agnostic gating at 20% database contradiction rate.
- Standard gating incorrectly suppressed gradients 53% of the time even on corrupted database entries.

## Related Concepts

- [[Concept-kNN-Retrieval]]
- [[Rion-Architecture]]
- [[Lesson-003-Target-Aware-Gating-Beats-Agnostic]]

## Contradictions

None. Empirically validated.

## References

- `cycles/cycle21_ideal_model.py` lines 162–174
- [[TRAINING_LOG]] Cycle 41

## Linked Memories

- [[Decision-001-Decouple-Memory-From-Core]]
- [[Capabilities]]
