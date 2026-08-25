---
type: project
description: Pre-train a 125M parameter decoder-only transformer (Rion-125M) on the TinyStories dataset as the parametric core for…
status: completed
priority: 5
owner: Steve
---

# [[Rion]]-125M Training (Phase 1)

## Objective

Pre-train a 125M parameter decoder-only transformer ([[Rion]]-125M) on the TinyStories dataset as the parametric core for the [[Rion]] system.

## Current State

**COMPLETE.** Training finished at 50,000 steps.

Best checkpoint stats (best.pt):
- **Step**: 20,500 (best val loss achieved here; training continued to 50k)
- **Val Loss**: 1.1929
- **Val PPL**: 3.30
- **Tokens seen**: ~10.7B

## Requirements

- Architecture: 12 layers, 12 heads, d_model=768, d_ff=3072, context=1024, vocab=32k
- Dataset: TinyStories (roneneldan/TinyStories via HuggingFace)
- ~892M training tokens (train_tokens.pt)
- Effective batch size: 64 (batch=8, grad_accum=8)
- LR: 6e-5 to 6e-4, cosine decay, 500-step warmup
- 50,000 total steps
- Hardware: RTX 5070 Ti

## Decisions

- [[Decision-001-Decouple-Memory-From-Core]]
- [[Decision-002-BF16-For-125M-Training]]
- [[Decision-003-TinyStories-Dataset]]
- [[Decision-004-SwiGLU-RMSNorm-RoPE]]

## Related Knowledge

- [[Rion-Architecture]]
- [[Concept-Memory-Gated-Training]]
- [[Concept-Breathe-Cycle]]

## Related People

- [[Steve]]

## Timeline

- Training started: ~2026-06-04
- Phase 1 complete: 2026-06-08
- best.pt checkpoint: step 20,500 (val loss 1.1929)
- Final checkpoint: step_17500.pt (last logged), training continued beyond

## Lessons Learned

- [[Lesson-001-FP8-Only-Wins-At-Scale]]
- [[Lesson-002-Torch-Compile-Unavailable-Windows]]
- [[Lesson-003-Target-Aware-Gating-Beats-Agnostic]]
- [[Lesson-004-DAG-Parallelism-Saves-19pct-Latency]]

## Open Questions

- What is the final step_50000 val loss?
- Does the model generalize well enough for the [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]] retrieval integration?
- Should Phase 2 (350M) begin immediately or wait for [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]] integration first?
