---
type: knowledge
description: The process of adapting a pre-trained language model to follow specific instructions or perform target tasks using labeled prompt-response pairs.
domain: deep_learning, training
confidence: 100
---

# Concept: Supervised Fine-Tuning (SFT)

## Definition

Supervised Fine-Tuning (SFT) is the second stage of training a language model, where the pre-trained model's weights are adjusted using a curated dataset of high-quality, human-labeled or synthetic instruction-response pairs.

## Context

Pre-trained base models excel at text completion but make poor assistants because they simply continue prompts rather than answering them. SFT aligns the model's behavior, turning a text predictor into a helpful chatbot.

## How It Works

1. **Dataset Curation**: Collect instruction prompts paired with ideal target responses (e.g., "Prompt: Explain [[Concept-Retrieval-Augmented-Generation|RAG]]. Response: [[Concept-Retrieval-Augmented-Generation|RAG]] stands for...").
2. **Training Objective**: The model is trained using standard cross-entropy loss (next-token prediction), but loss is typically calculated only on the response tokens, masking out the prompt tokens.
3. **Optimization**: Run gradient descent with a relatively low learning rate to adapt the weights without causing catastrophic forgetting of pre-trained knowledge.

## Examples

- [[Concept-Retrieval-Augmented-Generation|RAG]] SFT: Training [[Rion]] on retrieved contexts and conversational datasets to teach it how to cite and utilize context properly.
- Instruct Models: Models labeled as "-Instruct" or "-Chat" have undergone SFT.

## Related Concepts

- [[Concept-Large-Language-Model]]
- [[Concept-RLHF]]

## Contradictions

- Distribution Shift: If the SFT dataset is narrow, the model may lose general reasoning capabilities or become overly robotic.

## References

- Ouyang et al. (2022) "Training language models to follow instructions with human feedback"
- `data/rag_sft/`
