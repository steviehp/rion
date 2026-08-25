---
type: project
description: "Build the live-retrieval interface that connects Rion's trained core to Steve's Obsidian vault, creating a persistent,…"
status: next_up
priority: 5
owner: Steve
---

# FAISS + Obsidian Live-Retrieval Integration

## Objective

Build the live-retrieval interface that connects [[Rion]]'s trained core to [[Steve]]'s Obsidian vault, creating a persistent, private, locally-running personal assistant that updates as new notes are added.

## Current State

**NOT STARTED.** This is the immediate next milestone after Phase 1 training completion.

## Requirements

1. **Directory Monitor** — Python `watchdog` service listening for `.md` file changes in the Obsidian vault
2. **FAISS Vector Index** — Lightweight local vector store encoding notes as 384-dim embeddings using `all-MiniLM-L6-v2`
3. **Retrieval Gating** — Prompt template wrapper that queries the index and injects retrieved context into the [[Concept-Large-Language-Model|LLM]] context window at runtime

## Decisions

*(none yet — to be made during implementation)*

## Related Knowledge

- [[Rion-Architecture]]
- [[Concept-kNN-Retrieval]]
- [[Concept-Memory-Gated-Training]]

## Related People

- [[Steve]]

## Timeline

- Target start: 2026-06-08 (immediately post Phase 1)
- Depends on: [[Rion-125M-Training]] ✅

## Lessons Learned

*(populate as project progresses)*

## Open Questions

- Which embedding model? `all-MiniLM-L6-v2` is the plan but `bge-small-en` may be faster.
- Run the watchdog as a Windows service or a background terminal process?
- Should the FAISS index live inside `rion_memory/` or a separate `rion_index/` directory?
- How to handle chunking of long `.md` files — by heading, by paragraph, or fixed token windows?
- What's the retrieval prompt template format?
