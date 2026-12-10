---
type: memory
description: What Rion can currently do, at what scale, and with what hardware.
importance: 4
confidence: 90
created: 2026-06-08
updated: 2026-06-08
source: PROJECT.md, TRAINING_LOG.md
status: active
---
> **Out of date (June 2026, the 125M TinyStories phase).** The current self-description is [[About-Rion]].

# Capabilities

## Summary

What [[Rion]] can currently do, at what scale, and with what hardware.

## Details

### Trained Model Capabilities (Phase 1 Complete)
- **Language generation** on TinyStories domain (children's story style)
- **125M parameter** decoder-only transformer, fully trained
- **Val PPL ~3.30** — coherent short-form text generation
- **Context length**: 1024 tokens
- **Vocabulary**: 32,000 tokens (SentencePiece BPE)

### Architecture Capabilities
- RMSNorm, [[Concept-SwiGLU|SwiGLU]] FFN, [[Concept-RoPE|RoPE]] positional encoding, weight tying
- KV-cache serialization and hot-loading from disk (`.kvc` files)
- Memory-gated gradient discounting (Equation 3, target-aware variant)
- GPU-accelerated kNN search via CuPy GEMM

### Multi-Agent ([[Concept-C-Suite-Architecture|C-Suite]]) Capabilities
- Canonical roles (see `docs/roles.md`): CIO (Mouth/input), CEO (dispatch/validate), CRO (retrieval), CTO (Stomach/generate), CFO (token metering), CPO (format) — no CMO
- Rules-based Mouth→CEO→Stomach routing wired into `run_rag`
- (Historical, Cycle 42) DAG blackboard prototype, 1.24x speedup — superseded by the current inline pipeline
- Socket-based GIL-free IPC for parallel batch queues
- Dynamic employee spawning from markdown skill cards

### Hardware
- **Primary GPU**: NVIDIA GeForce RTX 5070 Ti
- **Secondary GPU**: NVIDIA RTX PRO 2000 Blackwell
- Training pinned to 5070 Ti via UUID-level CUDA device selection

## Why It Matters

Knowing current capabilities prevents [[Rion]] from over-promising and helps scope what's achievable in the next build cycle.

## Related Memories

- [[Limitations]]
- [[Rion-125M-Training]]
- [[Rion-Architecture]]
- [[Concept-Memory-Gated-Training]]
- [[Concept-C-Suite-Architecture]]

## Timeline

- Date learned: 2026-06-08
- Last verified: 2026-06-08

## Confidence

90 — Based on completed training run and validated cycle results. PPL may update as best.pt improves.
