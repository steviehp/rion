---
type: paper
author: Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, et al. (DeepMind)
year: 2022
---

# Chinchilla: Training Compute-Optimal [[Concept-Large-Language-Model|Large Language Models]]

## Overview
The "Chinchilla paper" analyzed the scaling behavior of [[Concept-Large-Language-Model|LLMs]] and showed that prior models (like GPT-3) were significantly undertrained. It established that for compute-optimal training, parameter count and training tokens should scale in equal proportion.

## Key Findings
- **Compute-Optimal Scaling**: If the compute budget increases by $X$, the model size should increase by $\sqrt{X}$ and the number of training tokens should also increase by $\sqrt{X}$.
- **Optimal Ratio**: Approximately 20 tokens per parameter are required for compute-optimality.
- **Chinchilla-70B**: Trained on 1.4 trillion tokens, it outperformed the 280B Gopher model while using the same compute budget, proving that smaller, longer-trained models are superior at inference.

## Impact on [[Rion]]
Chinchilla [[Concept-Scaling-Laws|scaling laws]] are fundamental to [[Rion]]'s philosophy. [[Rion]]-125M and [[Rion]]-350M are trained on token counts far exceeding the Chinchilla-optimal ratio to maximize inference efficiency on low-spec edge devices ("overtraining").
