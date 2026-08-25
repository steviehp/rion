---
type: project
description: Specifications and training plan for the Rion-350M parameter model, designed for local edge deployment with advanced reasoning capabilities.
domain: machine_learning, pretraining
confidence: 100
---

# [[Rion]] 350M Training Plan

## Overview
The [[Rion]]-350M project is the next scaling step in the [[Rion]] model family. While the [[Rion-125M-Training]] run focused on grammatical fluency and basic instructions, the 350M model is designed to perform multi-step reasoning, basic coding tasks, and robust agentic coordination on local "shitboxes" (low-spec hardware).

## Architecture Specifications
- **Parameters**: ~350,000,000
- **Layers**: 24
- **Hidden Dimension**: 1024
- **Attention Heads**: 16
- **Intermediate Dimension (FFN)**: 2720 (using [[Concept-SwiGLU|SwiGLU]])
- **Position Embeddings**: [[Concept-RoPE|RoPE]] (Rotary Position Embedding)
- **Normalization**: RMSNorm (Root Mean Square Normalization)

## Dataset & Tokens
- **Dataset**: A curated, high-quality 4-billion-token subset of SlimPajama-6B combined with synthetic reasoning datasets.
- **Token Target**: 4.0 Billion tokens (exceeding [[Chinchilla]]-optimal ratios to maximize downstream inference efficiency).

## Related Projects
- [[Rion-125M-Training]]
- [[Rion]]
