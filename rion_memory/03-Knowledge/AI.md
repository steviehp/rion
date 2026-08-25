---
type: moc
description: Umbrella map of Rion's AI/ML knowledge — concepts, methods, and the model landscape, grouped by theme.
domain: artificial_intelligence
confidence: 100
---

# AI — Topic Map

Thematic entry point for everything Rion knows about AI/ML. This groups notes by **topic** (the flat
per-folder lists live in [[03-Knowledge]] and [[04-Concepts]]; Rion's own design lives in [[Rion]] and
`docs/roles.md`).

## Foundations & architecture
How modern models are built.

- [[Concept-Transformer]] · [[Concept-Self-Attention]] · [[Concept-FlashAttention]]
- [[Concept-RoPE]] · [[Concept-SwiGLU]] · [[Concept-KV-Cache]]
- [[Concept-Artificial-Neural-Network]] · [[Concept-Mixture-of-Experts]]

## Training & alignment
How models are taught and steered.

- [[Concept-Supervised-Fine-Tuning]] · [[Concept-Low-Rank-Adaptation]] · [[Concept-Chain-of-Thought]] · [[Concept-In-Context-Learning]]
- [[Concept-RLHF]] · [[Concept-Direct-Preference-Optimization]] · [[Concept-Constitutional-AI]]
- [[Concept-Scaling-Laws]] · [[Concept-Muon-Optimizer]]

## Efficiency & systems
Making models run on limited hardware.

- [[Concept-Quantization]] · [[Concept-FP8-Training]] · [[Concept-Triton-Kernels]]
- [[Concept-Asynchronous-IPC]] · [[Concept-KV-Cache-Serialization]]

## Knowledge & retrieval (Rion's core thesis)
Keeping facts out of the weights — the bet Rion is built on.

- [[Concept-Retrieval-Augmented-Generation]] · [[Concept-kNN-Retrieval]] · [[Concept-Vector-Database]]
- [[Concept-Memory-Gated-Training]] · [[Concept-Large-Language-Model]]

## Rion's own design
- [[Rion-Architecture]] — parametric core + decoupled kNN memory
- [[Concept-Breathe-Cycle]] — grow → prune → rewind dynamic sizing
- [[Concept-C-Suite-Architecture]] — the CIO/CEO/CRO/CTO/CFO/CPO pipeline (canonical roles: `docs/roles.md`)
- [[Gated-Parametric-Learning-Summary]]

## Model landscape & landmark papers
Full cards under [[03-Knowledge]] → `models/`. Highlights:

- Architectures: [[Attention-Is-All-You-Need]] · [[BERT]] · [[T5]] · [[ResNet]]
- Frontier LLMs: [[GPT-4]] · [[Claude]] · [[LLaMA]] · [[Llama-3]] · [[Mixtral-8x7B]]
- Scaling: [[Chinchilla]]
- Multimodal & other: [[Whisper]] · [[Sora]] · [[DALL-E-3]] · [[Stable-Diffusion]]
