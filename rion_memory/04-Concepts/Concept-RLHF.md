---
type: knowledge
description: A method to align language models with human preferences using reinforcement learning based on feedback from human evaluators.
domain: artificial_intelligence, reinforcement_learning
confidence: 100
---

# Concept: Reinforcement Learning from Human Feedback (RLHF)

## Definition

Reinforcement Learning from Human Feedback (RLHF) is an alignment technique that uses human preference ratings to train a reward model, which then guides the optimization of a language model's policy using reinforcement learning.

## Context

While [[Concept-Supervised-Fine-Tuning|SFT]] helps the model follow instructions, it is difficult to write exact supervised responses for complex goals like "be helpful, harmless, and honest." RLHF allows the model to learn from comparison feedback (e.g., "Option A is better than Option B").

## How It Works

1. **[[Concept-Supervised-Fine-Tuning|Supervised Fine-Tuning]] ([[Concept-Supervised-Fine-Tuning|SFT]])**: Start with an [[Concept-Supervised-Fine-Tuning|SFT]]-aligned model.
2. **Reward Model (RM) Training**: Present humans with multiple model outputs for a prompt. Humans rank the outputs. Train a separate [[Concept-Artificial-Neural-Network|neural network]] (the Reward Model) to output a scalar score reflecting human preference.
3. **Reinforcement Learning (RL)**: Fine-tune the [[Concept-Supervised-Fine-Tuning|SFT]] model's policy using an RL algorithm (typically PPO - Proximal Policy Optimization). The policy is rewarded for generating outputs that score highly on the Reward Model. A KL-divergence penalty is added to prevent the model from drifting too far from the original [[Concept-Supervised-Fine-Tuning|SFT]] model.

## Alternatives

- **[[Concept-Direct-Preference-Optimization|DPO]] ([[Concept-Direct-Preference-Optimization|Direct Preference Optimization]])**: A newer method that eliminates the need for a separate reward model or RL training loop, optimizing the policy directly on preference pairs using a closed-form loss.

## Related Concepts

- [[Concept-Large-Language-Model]]
- [[Concept-Supervised-Fine-Tuning]]

## Contradictions

- Reward Hacking: The agent may find loopholes in the reward model to achieve high scores without actually producing high-quality text.

## References

- Christiano et al. (2017) "Deep Reinforcement Learning from Human Preferences"
- Ouyang et al. (2022) "Training language models to follow instructions with human feedback"
