---
type: knowledge
description: A family of open-weights large language models developed by Meta AI.
domain: artificial_intelligence, models
confidence: 100
---

# LLaMA

## Definition

LLaMA ([[Concept-Large-Language-Model|Large Language Model]] Meta AI) is a family of foundational large language models released by Meta AI starting in February 2023. They are released under open-weights licenses to foster open-science research.

## Context

Prior to LLaMA, the most powerful [[Concept-Large-Language-Model|LLMs]] were closed behind proprietary APIs (like [[OpenAI]]'s [[GPT-4]]). LLaMA democratized [[Concept-Large-Language-Model|LLM]] research by allowing researchers to run state-of-the-art models locally on accessible hardware.

## Evolution of LLaMA

- **LLaMA 1 (Feb 2023)**: Ranged from 7B to 65B parameters. Showed that smaller models trained on more data could outperform larger models (like GPT-3).
- **LLaMA 2 (Jul 2023)**: Released for free commercial and research use. Included chat-aligned models.
- **LLaMA 3 (Apr 2024)**: Trained on over 15T tokens, featuring 8B and 70B parameter models, with significantly improved reasoning and coding capabilities.

## Architecture Highlights

- **Pre-normalization (RMSNorm)**: Normalizes input of each transformer sub-layer instead of output.
- **[[Concept-SwiGLU|SwiGLU]] Activation Function**: Replaces standard ReLU/GELU.
- **Rotary Position Embeddings ([[Concept-RoPE|RoPE]])**: Replaces absolute positional embeddings.
- **Grouped-Query Attention (GQA)**: Used in LLaMA 2/3 to reduce KV-cache size and speed up inference.

## Related Concepts

- [[Concept-Large-Language-Model]]
- [[Concept-Transformer]]

## References

- Touvron et al. (2023). "LLaMA: Open and Efficient Foundation Language Models." arXiv:2302.13971.
