---
type: knowledge
description: "The Breathe Cycle is Rion's dynamic model sizing strategy."
domain: deep_learning, training
confidence: 90
---

# Concept: Breathe Cycle (Grow → Prune → Rewind)

## Definition

The Breathe Cycle is [[Rion]]'s dynamic model sizing strategy. Rather than fixing architecture dimensions upfront, the model grows capacity during exploration, prunes low-importance neurons, then rewinds weights to an earlier checkpoint to escape the damage caused by pruning.

## Context

Standard models have fixed sizes. [[Rion]]'s thesis is that $C_{learn} \gg C_{store}$: you need large capacity to find good circuits in a non-convex loss landscape, but the final useful circuits are much smaller. The Breathe Cycle operationalizes this.

## Phases

**Grow**: Add neurons/capacity during active learning (high entropy regions, high gradient magnitude)

**Prune**: Remove neurons with low Taylor importance score:
$$I_j = \sum_{seq} \left\| a_j \cdot \frac{\partial L}{\partial a_j} \right\|_2$$

**Rewind**: Reset surviving neuron weights to a saved early checkpoint (Linear Mode Connectivity):
$$W_j \leftarrow W_j^{(t=t_0)}$$
This avoids the "scar tissue" left by pruning-then-fine-tuning.

## Examples

- Cycle 33: Plasticity lifecycle sweep — matched-size training vs grow/prune/rewind
- Cycle 34: Dynamic entropy triggers for pruning initiation
- Cycle 35: Trajectory sweet spot scaling — finding optimal $t_0$ for weight rewind

## Related Concepts

- [[Rion-Architecture]]
- [[Concept-Memory-Gated-Training]]

## Contradictions

- Optimal $t_0$ (rewind point) scaling with model size is still an open research question.

## References

- `cycles/cycle33_plasticity_lifecycle.py`
- `cycles/cycle34_entropy_gated_breathing.py`
- `docs/TRAINING_LOG.md` Cycles 33–35

## Linked Memories

- [[Purpose]]
- [[Limitations]]
