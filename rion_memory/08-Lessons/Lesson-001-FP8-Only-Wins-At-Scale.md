---
type: lesson
description: FP8 training is 2x slower than BF16 at 1.3M parameter scale (Cycle 43).
category: training_optimization
confidence: 95
---

# Lesson 001: FP8 Is Only Net-Positive at Large Matrix Sizes

## Observation

[[Concept-FP8-Training|FP8 training]] is 2x *slower* than BF16 at 1.3M parameter scale (Cycle 43).

## What Happened

Implemented FP8 via custom `torch.autograd.Function` wrapper (required because `aten::_scaled_mm` has no registered backward). Benchmarked against BF16 baseline on a 1.3M-param [[Rion]] model.

Result: 17.30ms/step (FP8) vs 8.55ms/step (BF16). FP8 is 49% slower.

## Why It Happened

The Python-level overhead of the custom `FP8LinearFunction` (dynamic scaling, [[Concept-Quantization|quantization]], 3 separate `_scaled_mm` calls in backward) dominates at small matrix sizes. FP8 hardware acceleration only amortizes this overhead when matrices exceed ~4096×4096.

## Future Guidance

- Use BF16 for all training below ~500M parameters.
- Revisit FP8 when scaling to [[Rion]]-1B where d_model=2048 produces large enough matrices.
- On WSL2/Linux, `torch.compile()` + [[Concept-Triton-Kernels|Triton]] could compile FP8 kernels with zero Python overhead — revisit then.

## Related Memories

- [[Decision-002-BF16-For-125M-Training]]
- [[Limitations]]
- [[Rion-125M-Training]]

## Related Decisions

- [[Decision-002-BF16-For-125M-Training]]
