---
type: concept
tags: [deep-learning, theory]
---

# Concept: Scaling Laws

## Definition
Scaling Laws describe the power-law relationship between a model's performance (usually cross-entropy loss) and its key scaling factors: compute budget ($C$), parameter count ($N$), and dataset size in tokens ($D$).

## Context
Understanding scaling laws is critical for allocating pretraining budgets. Originally formulated by Kaplan et al. (2020), they were later refined by [[Google-DeepMind|Google DeepMind]] in the [[Chinchilla]] paper, shifting the field toward training smaller models on much larger datasets.

## Power-Law Relationships
When performance is not bottlenecked by any single factor, the cross-entropy loss $L$ scales as:
- $L(N) pprox (N_c / N)^{lpha_N}$ (scaling parameters alone)
- $L(D) pprox (D_c / D)^{lpha_D}$ (scaling data alone)
- $L(C) pprox (C_c / C)^{lpha_C}$ (scaling compute budget)

## Related Concepts
- [[Chinchilla]]
- [[Llama-3]]
