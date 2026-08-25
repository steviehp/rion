---
type: model
developer: Meta AI
year: 2024
sizes: 8B, 70B, 405B
---

# Llama 3

## Overview
Llama 3 is Meta's flagship open-weights large language model family, featuring a standard decoder-only architecture trained on over 15 trillion tokens of high-quality data.

## Technical Specifications
- **Tokenizer**: 128k vocabulary size (Tiktoken-based), improving tokenization efficiency.
- **Attention**: Grouped-Query Attention (GQA) across all sizes to optimize KV-cache memory bandwidth at inference.
- **Context Window**: 8k tokens (extended to 128k in Llama 3.1).

## Notes
Llama 3 represents the pinnacle of highly-overtrained open models. The 8B model was trained on 15T tokens (nearly 1800 tokens per parameter), demonstrating that small models continue to improve long after [[Chinchilla]]-optimality is reached.
