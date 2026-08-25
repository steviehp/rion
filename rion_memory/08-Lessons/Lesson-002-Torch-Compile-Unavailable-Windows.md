---
type: lesson
description: torch.compile() fails with TritonMissing on Windows.
category: platform_constraints
confidence: 100
---

# Lesson 002: torch.compile() Is Unavailable on Windows

## Observation

`torch.compile()` fails with `TritonMissing` on Windows. This blocks 30–50% training speedup.

## What Happened

Attempted `torch.compile(mode="reduce-overhead")` in Cycle 43. [[Concept-Triton-Kernels|Triton]] (the backend kernel compiler for PyTorch Inductor) does not ship natively on Windows. All compile-based optimization paths fail.

## Why It Happened

[[Concept-Triton-Kernels|Triton]] is a Linux-native compiler. [[Anthropic]]/[[OpenAI]]/Meta all develop on Linux. Windows support is a community afterthought.

## Future Guidance

- **Don't attempt torch.compile() on Windows** — it will always fail until [[Concept-Triton-Kernels|Triton]] ships officially.
- If 30–50% speedup is needed, migrate training to WSL2 (Ubuntu). WSL2 has full native RTX 5070 Ti and Blackwell GPU access.
- Alternative: community [[Concept-Triton-Kernels|Triton]] Windows wheels (`pip install triton-windows`) — brittle, not recommended for production training.

## Related Memories

- [[Limitations]]
- [[Decision-002-BF16-For-125M-Training]]

## Related Decisions

- [[Decision-002-BF16-For-125M-Training]]
