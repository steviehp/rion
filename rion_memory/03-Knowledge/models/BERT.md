---
type: paper
author: Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova (Google)
year: 2018
citations: 100000+
---

# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

## Overview
BERT (Bidirectional Encoder Representations from Transformers) introduced a new paradigm in NLP by pre-training a bidirectional Transformer encoder on a masked language modeling objective, achieving state-of-the-art results on many tasks.

## Key Contributions
- **Bidirectional Context**: Unlike left-to-right models (like GPT) or concatenated left-to-right and right-to-left models, BERT conditions on both left and right context in all layers.
- **Masked Language Model (MLM)**: Randomly masks tokens in the input and trains the model to predict the original vocabulary ID of the masked token.
- **Next Sentence Prediction (NSP)**: A binary classification task to predict whether Sentence B follows Sentence A.

## Impact on [[Rion]]
BERT proved the power of encoder-only architectures for representation tasks. While [[Rion]] is a decoder-only model for autoregressive generation, its retrieval database uses embedding models (like `all-MiniLM-L6-v2`) which are distilled, bi-encoder variants of the BERT architecture.
