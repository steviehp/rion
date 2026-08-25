---
type: decision
description: The RTX Blackwell supports native FP8 Tensor Cores, which could theoretically halve memory footprint and double…
date: 2026-06-04
status: active
impact: 3
---

# Decision 002: Use BF16 (not FP8) for 125M Training

## Context

The RTX Blackwell supports native FP8 Tensor Cores, which could theoretically halve memory footprint and double compute throughput. We investigated [[Concept-FP8-Training|FP8 training]] in Cycle 38 and Cycle 43.

## Decision

Use BF16 for Phase 1 (125M) training. Do not use FP8.

## Alternatives Considered

- **FP8 with custom autograd**: Tried in Cycle 43. Python-level wrapper overhead makes it 2x *slower* at 1.3M param scale. Only net-positive at matrix sizes >4096×4096.
- **torch.compile + BF16**: Would give 30–50% speedup but [[Concept-Triton-Kernels|Triton]] is unavailable on Windows.

## Consequences

- Training runs at 8.55ms/step on BF16 baseline ✅
- No precision-related convergence degradation ✅
- Missing potential FP8 speedup — revisit at 1B scale ⚠️

## Related Projects

- [[Rion-125M-Training]]

## Related Conversations

- [[TRAINING_LOG]] Cycles 38, 43
