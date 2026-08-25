---
type: concept
tags: [deep-learning, optimization]
---

# Concept: Quantization

## Definition
Quantization is the process of mapping continuous high-precision floating-point weights and activations (e.g., FP32 or FP16) to low-bitwidth discrete representations (e.g., INT8, FP8, INT4) to reduce memory size and accelerate inference.

## Context
Quantization is essential for running large models on consumer edge devices ("shitboxes"). By quantizing a model to 4-bit (e.g., using GPTQ or AWQ), the VRAM footprint is reduced by 75%, allowing an 8B model to fit comfortably in under 6GB of VRAM.

## Key Techniques
- **Post-Training Quantization (PTQ)**: Quantizing a pre-trained model using a calibration dataset without further training.
- **Quantization-Aware Training (QAT)**: Simulating quantization noise during training, allowing the model to adapt and minimize accuracy loss.
- **Formats**: FP8 (E4M3, E5M2), INT4, NF4 (NormalFloat4, optimized for zero-mean normal distributions).

## Related Concepts
- [[Concept-FP8-Training]]
- [[Rion-Architecture]]
