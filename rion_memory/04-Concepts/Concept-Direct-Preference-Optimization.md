---
type: concept
tags: [deep-learning, alignment]
---

# Concept: Direct Preference Optimization (DPO)

## Definition
Direct Preference Optimization (DPO) is an alignment algorithm that optimizes a language model to match human preferences directly on pairwise comparison data, bypassing the need to train a separate reward model or use complex reinforcement learning ([[Concept-RLHF]]).

## Context
DPO provides a mathematically stable and computationally simple alternative to [[Concept-RLHF|RLHF]]. It derives an exact closed-form solution to the [[Concept-RLHF]] objective, showing that the policy model itself can act as the implicit reward model.

## Key Advantages
- **No Reward Model**: Eliminates the need to train and host a separate reward model.
- **No RL Loop**: Converts the reinforcement learning problem into a simple binary cross-entropy classification loss.
- **Stability**: Avoids the training instability and hyperparameter sensitivity of PPO.

## Related Concepts
- [[Concept-RLHF]]
- [[Concept-Supervised-Fine-Tuning]]
