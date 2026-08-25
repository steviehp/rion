---
type: decision
description: LLMs are large primarily because they memorize facts in weights.
date: 2026-01-01
status: active
impact: 5
---

# Decision 001: Decouple Factual Memory from Parametric Core

## Context

[[Concept-Large-Language-Model|LLMs]] are large primarily because they memorize facts in weights. For edge deployment, this is the key bottleneck — you can't fit a [[GPT-4]]-class model on a single consumer GPU.

## Decision

Store facts in a non-parametric kNN database. Train the core only to reason and compose language. Use [[Concept-Memory-Gated-Training|memory-gated training]] (Equation 3) to actively prevent the core from re-learning what's already in the database.

## Alternatives Considered

- **Full parametric (standard [[Concept-Large-Language-Model|LLM]])**: Requires massive scale for good factual accuracy. Not viable for edge deployment.
- **[[Concept-Retrieval-Augmented-Generation|RAG]] without gating**: Retrieval at inference only, but core still memorizes during training. Wastes parameter capacity.
- **Adapter-only ([[Concept-Low-Rank-Adaptation|LoRA]])**: Good for task specialization, but doesn't solve the memory decoupling problem at training time.

## Consequences

- Core stays small and reasoning-focused ✅
- Facts can be updated without retraining ✅
- Retrieval latency becomes a runtime bottleneck ⚠️
- Index drift after fine-tuning requires re-indexing ⚠️

## Related Projects

- [[Rion-125M-Training]]
- [[FAISS-Obsidian-Integration]]

## Related Conversations

- [[Conversation-2026-06-08-Training-Status]]
