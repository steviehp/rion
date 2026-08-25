---
type: memory
description: Full training history for the Phase 1 (125M) pre-training run on TinyStories.
importance: 3
confidence: 95
created: 2026-06-08
updated: 2026-06-08
source: TRAINING_LOG.md, checkpoints
status: active
---

# Timeline: [[Rion]]-125M Training Run

## Summary

Full training history for the Phase 1 (125M) pre-training run on TinyStories.

## Training Progress Log

| Step | Val Loss | Val PPL | Date |
|---|---|---|---|
| 500 | 2.0433 | 7.72 | ~2026-06-04 early |
| 2,500 | 1.5062 | 4.51 | 2026-06-04 01:02 |
| 5,000 | 1.4128 | 4.11 | 2026-06-04 05:09 |
| 7,500 | 1.3482 | 3.85 | 2026-06-04 07:20 |
| 10,000 | 1.2934 | 3.65 | 2026-06-04 09:30 |
| 12,500 | 1.2590 | 3.52 | 2026-06-04 11:41 |
| 15,000 | 1.2916 | 3.64 | 2026-06-04 13:52 |
| 17,500 | 1.2390 | 3.45 | 2026-06-04 16:04 |
| **20,500** | **1.1929** | **3.30** | ~2026-06-04 17:00 |
| 50,000 | TBD (run complete) | TBD | 2026-06-08 |

*Step 20,500 = best.pt (lowest val loss achieved)*

## Research Cycle Timeline

| Cycle | Topic | Key Result |
|---|---|---|
| 1–10 | Toy models (RNN, MLP, Shakespeare) | Baseline memory gating validated |
| 11–20 | Transformer architecture | RMSNorm, [[Concept-SwiGLU|SwiGLU]], [[Concept-RoPE|RoPE]] implemented |
| 21 | GPU kNN (CuPy GEMM) | Real-time vector search at scale |
| 26 | KV-cache serialization | Hot-load system prompts to VRAM |
| 28 | [[Concept-C-Suite-Architecture|C-Suite]] multi-turn | Unified Mouth-Stomach-CEO pipeline |
| 29 | kNN benchmark | Latency profiled at 10K/100K/1M |
| 30 | Dynamic spawning | [[FAISS-Obsidian-Integration]] skill card hiring protocol |
| 31 | GIL-free IPC batching | Parallel batch queue benchmark |
| 32 | GUI server | [[Concept-C-Suite-Architecture|C-Suite]] dashboard with live state |
| 33 | Plasticity lifecycle | Grow/Prune/Rewind sweep |
| 34 | Dynamic entropy triggers | Pruning trigger calibration |
| 35 | Trajectory scaling | $t_0$ sweet spot at 125M |
| 36 | NL gating | Ported entropy triggers to TinyStories |
| 37 | Asymmetric DDP | 5070 Ti + Blackwell load balancing |
| 38 | FP8 precision | Benchmarked on Blackwell |
| 39 | Index drift realignment | Projection layer experiments |
| 40 | Hybrid regrowth loss | Breathing with hybrid objectives |
| 41 | Gating conflict | Target-aware > agnostic under corruption |
| 42 | DAG blackboard | 19.2% latency reduction |
| 43 | Compiled FP8 extension | torch.compile unavailable on Windows |

## Related Memories

- [[Rion-125M-Training]]
- [[Steve]]
- [[Capabilities]]
