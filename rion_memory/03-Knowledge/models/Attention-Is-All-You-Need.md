---
type: knowledge
description: The seminal 2017 research paper by Vaswani et al. that introduced the Transformer architecture.
domain: deep_learning, publications
confidence: 100
---

# Attention Is All You Need

## Definition

"Attention Is All You Need" is a research paper published in June 2017 by researchers from Google Brain and Google Research. It introduced the Transformer, a novel sequence transduction architecture based entirely on [[Concept-Self-Attention|self-attention]], replacing recurrent [[Concept-Artificial-Neural-Network|neural networks]] (RNNs) like LSTMs.

## Context

Before this paper, state-of-the-art translation and sequence modeling relied on recurrent [[Concept-Artificial-Neural-Network|neural networks]] (e.g., LSTMs or GRUs) with encoder-decoder architectures. RNNs process tokens sequentially, which makes parallelization across time steps impossible. This paper showed that [[Concept-Self-Attention|self-attention]] alone could achieve superior results while being highly parallelizable.

## Key Contributions

1. **[[Concept-Self-Attention|Self-Attention]] Mechanism**: Replaced recurrence with multi-head [[Concept-Self-Attention|self-attention]].
2. **Transformer Architecture**: Established the standard encoder-decoder structure.
3. **Multi-Head Attention (MHA)**: Allowed the model to attend to information from different representation subspaces.
4. **State-of-the-Art Results**: Achieved new records on English-to-German and English-to-French translation benchmarks with significantly less training time.

## Related Concepts

- [[Concept-Transformer]]
- [[Concept-Self-Attention]]

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). "Attention Is All You Need." arXiv:1706.03762.
