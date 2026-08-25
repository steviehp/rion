---
type: memory
description: Known hard constraints and soft weaknesses in the current Rion system.
importance: 4
confidence: 95
created: 2026-06-08
updated: 2026-06-08
source: todo_list.md, futureplans.md, TRAINING_LOG.md
status: active
---

# Limitations

## Summary

Known hard constraints and soft weaknesses in the current [[Rion]] system.

## Details

### Hardware / Platform
- `torch.compile()` is **unavailable on Windows** — [[Concept-Triton-Kernels|Triton]] does not support Windows natively. This blocks 30–50% training speedup potential. Fix: migrate to WSL2 or use community [[Concept-Triton-Kernels|Triton]] wheels.
- [[Concept-FP8-Training|FP8 training]] (`aten::_scaled_mm`) has **no registered backward derivative** — requires custom `torch.autograd.Function`. Only net-positive at matrix sizes >4096×4096.
- Standard PyTorch DDP **assumes homogeneous GPUs** — the 5070 Ti (0.16s/step) and Blackwell (0.39s/step) have different speeds. Custom asymmetric gradient accumulation needed.

### Memory / Retrieval
- **Retrieval latency bottleneck**: step-by-step kNN lookup slows token/s generation. Batch query search not yet implemented.
- **Factual blindspots**: anything not in the local kNN database is invisible. No hybrid router to a general-knowledge fallback yet.
- **Index drift**: fine-tuning the core shifts hidden state representations, making existing kNN database keys stale. No projection alignment layer yet.
- **Silent hallucinations**: no mechanism for [[Rion]] to flag when local database lacks factual backing.

### Cognitive Scale
- 125M parameters **cannot match zero-shot reasoning** of large frontier models. Complex multi-step logic (e.g., LeetCode medium) is near the ceiling.
- No task-expert [[Concept-Low-Rank-Adaptation|LoRA]] adapters compiled yet.

### Context
- Context window is **1024 tokens** — long conversations will overflow without the CFO compaction pipeline.

## Why It Matters

Limitations should be checked before making any capability claim. They also define the research backlog.

## Related Memories

- [[Capabilities]]
- [[todo_list]]
- [[Lesson-001-FP8-Only-Wins-At-Scale]]
- [[Lesson-002-Torch-Compile-Unavailable-Windows]]
- [[Decision-002-BF16-For-125M-Training]]
- [[FAISS-Obsidian-Integration]]

## Timeline

- Date learned: 2026-06-08
- Last verified: 2026-06-08

## Confidence

95 — Directly observed during training cycles 38, 43. Platform constraints confirmed empirically.
