---
type: memory
description: Active work items as of 2026-06-08, post Phase 1 training completion.
importance: 4
confidence: 100
created: 2026-06-08
updated: 2026-06-08
source: futureplans.md, todo_list.md
status: active
---

# Current Tasks

## Summary

Active work items as of 2026-06-08, post Phase 1 training completion.

## Immediate (This Session)

- [x] Check training checkpoint stats (best.pt, step_17500.pt)
- [x] Convert data/*.txt → data/*.md
- [x] Scaffold rion_memory [[FAISS-Obsidian-Integration]] vault
- [ ] Build [[FAISS-Obsidian-Integration]] watchdog + vector index system ([[FAISS-Obsidian-Integration]])

## Short-Term (Next Few Sessions)

- [ ] `watchdog` directory monitor for `.md` file changes
- [ ] [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]] index builder with `all-MiniLM-L6-v2` embeddings
- [ ] Retrieval prompt wrapper for inference
- [ ] Test end-to-end: edit a note → auto-indexed → retrieved at inference

## Medium-Term

- [ ] Batch query vector search (parallel generation threads)
- [ ] Hybrid routing gateway (local kNN → general knowledge fallback)
- [ ] Fast re-indexing script post-[[Concept-Low-Rank-Adaptation|LoRA]] fine-tune
- [ ] Task-expert [[Concept-Low-Rank-Adaptation|LoRA]] adapters for reasoning
- [ ] Phase 2: [[Rion]]-350M training (`python run.py --phase 2`)

## Long-Term

- [ ] Migrate training to WSL2 for `torch.compile()` + [[Concept-Triton-Kernels|Triton]] support
- [ ] Asymmetric DDP load balancing (5070 Ti: 5 batches, Blackwell: 2 batches per step)
- [ ] [[Concept-FP8-Training|FP8 training]] integration at 1B scale
- [ ] Phase 3: [[Rion]]-1B training

## Related Memories

- [[FAISS-Obsidian-Integration]]
- [[Rion-125M-Training]]
- [[Limitations]]
- [[Conversation-2026-06-08-Training-Status]]
