---
type: decision
description: Phase 1 training is complete.
date: 2026-06-08
status: active
impact: 5
---

# Decision 005: [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]] + [[FAISS-Obsidian-Integration]] Integration Is the Next Milestone

## Context

Phase 1 training is complete. Two paths forward exist: (a) immediately start Phase 2 (350M training), or (b) build the live-retrieval integration using the trained 125M core.

## Decision

Build the [[FAISS-Obsidian-Integration]] + [[FAISS-Obsidian-Integration]] integration first. The 125M model is capable enough (PPL 3.30) to validate the retrieval system. Scaling to 350M before the retrieval layer is proven would be premature.

## Alternatives Considered

- **Start 350M training immediately**: More compute time but no new capability validation. Phase 2 can run in background once [[FAISS-Obsidian-Integration]] integration is working.
- **Build [[Concept-Low-Rank-Adaptation|LoRA]] adapters first**: Useful but premature without the retrieval layer to feed context.

## Consequences

- Short-term: lower model quality but real system integration ✅
- Validates the core thesis (parametric + non-parametric) end-to-end ✅
- Phase 2 delayed by weeks ⚠️

## Related Projects

- [[FAISS-Obsidian-Integration]]
- [[Rion-125M-Training]]

## Related Conversations

- [[Conversation-2026-06-08-Training-Status]]
