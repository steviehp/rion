---
type: concept
tags: [deep-learning, fine-tuning]
---

# Concept: Low-Rank Adaptation (LoRA)

## Definition
Low-Rank Adaptation (LoRA) is a Parameter-Efficient Fine-Tuning (PEFT) method that freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer, drastically reducing the number of trainable parameters.

## Context
LoRA allows fine-tuning large models on consumer hardware. Instead of updating all billions of parameters, LoRA updates a tiny fraction (often $<1\%$), reducing optimizer memory requirements and allowing fast switching of task-specific adapters.

## Mathematical Formulation
For a pre-trained weight matrix $W_0 \in \mathbb{R}^{d 	imes k}$, the update is represented by a low-rank decomposition $\Delta W = B \cdot A$:
$$W = W_0 + lpha rac{B \cdot A}{r}$$
where $B \in \mathbb{R}^{d 	imes r}$, $A \in \mathbb{R}^{r 	imes k}$, and the rank $r \ll \min(d, k)$.

## Related Concepts
- [[Concept-Supervised-Fine-Tuning]]
- [[Rion-Architecture]]
