---
type: knowledge
description: A training methodology that utilizes 8-bit floating-point numbers to accelerate deep learning and reduce memory usage.
domain: deep_learning, systems
confidence: 100
---

# Concept: FP8 Training

## Definition
FP8 Training is a mixed-precision training methodology that uses 8-bit floating-point formats (E4M3 and E5M2) for activations, weights, and gradients, significantly increasing GPU throughput and reducing VRAM footprint compared to FP16 or BF16.

## Context
[[Rion]] utilizes mixed-precision and FP8 training in its larger configurations (like [[Rion]]-1B) to maximize training speed on modern GPUs (e.g. RTX Blackwell). However, as documented in [[Lesson-001-FP8-Only-Wins-At-Scale]], FP8 introduces [[Concept-Quantization|quantization]] noise and only yields net efficiency gains at large model scales where compute bound (GEMM) dominates over memory-bound operations.

## FP8 Formats
1. **E4M3 (1 sign bit, 4 exponent bits, 3 mantissa bits)**: Offers higher precision but lower dynamic range. Typically used for forward-pass weights and activations.
2. **E5M2 (1 sign bit, 5 exponent bits, 2 mantissa bits)**: Offers higher dynamic range (matching FP16) but lower precision. Typically used for gradients and backward-pass activations.

## Related Concepts
- [[Rion-Architecture]]
- [[Lesson-001-FP8-Only-Wins-At-Scale]]

## References
- Micikevicius et al. (2022) "FP8 Formats for Deep Learning"
- `cycles/train_1b.py`
