---
type: model
developer: Mistral AI
year: 2023
architecture: Sparse Mixture-of-Experts (SMoE)
---

# Mixtral 8x7B

## Overview
Mixtral 8x7B is a high-quality sparse mixture-of-experts model developed by [[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|[[Mistral-AI|Mistral]]-AI|Mistral AI]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]. It features 8 experts per feed-forward block, routing 2 experts per token.

## Technical Specifications
- **Total Parameters**: 46.7B
- **Active Parameters**: 12.9B per token
- **Context Window**: 32k tokens
- **Routing**: Top-2 gating across 8 experts.

## Notes
Mixtral popularized [[Concept-Mixture-of-Experts|MoE]] architectures in the open-weights community. It matches or outperforms Llama 2 70B and GPT-3.5 on most benchmarks while having much faster inference speeds due to routing only 12.9B active parameters per token.
