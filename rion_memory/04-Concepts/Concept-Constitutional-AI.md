---
type: knowledge
description: A method for training AI assistants to be helpful, honest, and harmless using a set of rules or principles as a constitution.
domain: artificial_intelligence, alignment
confidence: 100
---

# Concept: Constitutional AI

## Definition
Constitutional AI (CAI) is an unsupervised alignment methodology developed by [[Anthropic]] that trains a language model to adhere to a set of written principles (a "constitution") during [[Concept-Supervised-Fine-Tuning|SFT]] and [[Concept-RLHF]], minimizing the need for human preference labeling.

## Context
We integrated profiles for [[Anthropic]] and [[Claude]] into [[Rion]]'s memory. Constitutional AI is [[Anthropic]]'s signature contribution to AI safety. It provides a structured way to align models, which is highly relevant to [[Rion]]'s own [[Concept-C-Suite-Architecture|C-Suite]] agent alignment and sandbox safety.

## How It Works
1. **Supervised Learning ([[Concept-Supervised-Fine-Tuning|SFT]]) Phase**:
   - The model is asked to generate responses to harmful prompts.
   - The model is then asked to critique its own response based on a principle in the constitution and revise it.
   - The model is fine-tuned on the revised, safe responses.
2. **Reinforcement Learning (RLAIF) Phase**:
   - A feedback model (trained on the constitution) compares two outputs and selects the one that best follows the principles.
   - The model is fine-tuned using RL (similar to [[Concept-RLHF]], but using AI feedback instead of human feedback).

## Related Concepts
- [[Concept-Supervised-Fine-Tuning]]
- [[Concept-RLHF]]
- [[Anthropic]]
- [[Claude]]

## References
- Askell et al. (2022) "Constitutional AI: Harmlessness from AI Feedback"
