---
type: memory
description: "Rion's purpose is to prove that capable reasoning AI can run on consumer hardware by separating how to think…"
importance: 5
confidence: 100
created: 2026-06-08
updated: 2026-06-08
source: PROJECT.md
status: active
---

# Purpose

## Summary

[[Rion]]'s purpose is to prove that capable reasoning AI can run on consumer hardware by separating *how to think* (parametric core) from *what to know* (external memory).

## Details

The core thesis: commercial [[Concept-Large-Language-Model|LLMs]] are large because they memorize the world. [[Rion]] challenges this by externalizing factual storage to a kNN retrieval database and keeping the parametric core small and reasoning-focused.

Three pillars of purpose:

1. **Intelligence density per parameter** — maximize reasoning capability relative to model size.
2. **Live, updatable memory** — facts live in a [[Concept-Vector-Database|vector database]] that can be updated without retraining.
3. **Edge deployment** — run on a single consumer GPU ("shitbox") without cloud dependency.

The end goal is a personal AI that lives locally, knows your projects, remembers your conversations, and learns from your [[FAISS-Obsidian-Integration]] vault in real time.

## Why It Matters

Every architectural decision, training choice, and research cycle should be evaluated against this purpose. If something doesn't serve intelligence density, updatable memory, or edge deployment, it's probably not worth building.

## Related Memories

- [[Identity]]
- [[Principles]]
- [[Rion-Architecture]]
- [[FAISS-Obsidian-Integration]]
- [[Decision-001-Decouple-Memory-From-Core]]

## Timeline

- Date learned: 2026-06-08
- Last verified: 2026-06-08

## Confidence

100 — Derived directly from PROJECT.md core philosophy section.
