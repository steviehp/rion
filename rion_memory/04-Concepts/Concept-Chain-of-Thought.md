---
type: concept
tags: [deep-learning, prompting]
---

# Concept: Chain of Thought (CoT)

## Definition
Chain of Thought (CoT) is a prompting technique that encourages a language model to generate a sequence of intermediate reasoning steps before producing the final answer to a complex problem.

## Context
CoT significantly improves performance on symbolic, mathematical, and multi-step reasoning tasks. It allows the model to allocate more compute (in the form of generated tokens) to hard problems, aligning with [[Rion]]'s interest in variable/iterative compute.

## Variants
- **Few-Shot CoT**: Providing a few examples of question-thought-answer chains in the prompt.
- **Zero-Shot CoT**: Appending the phrase `"Let's think step by step"` to the prompt, which triggers the model's internal reasoning pathways.

## Related Concepts
- [[Concept-In-Context-Learning]]
- [[Concept-Self-Attention]]
