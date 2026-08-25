# Rion C-Suite — Canonical Roles (single source of truth)

One role per real component. **If any other doc, comment, or assistant uses a different label, THIS
file wins.** Supersedes the drift: Cycle 22 called the memory/retrieval subagent "CFO"; a later pass
called the coordinator "CFO" and the generator "CRO" — both wrong per the mapping below.

## Request flow

```
user turn → CIO digests → CEO dispatches → CRO gathers (if the route needs it) → CTO generates
          → CPO formats → reply     (CFO meters the whole turn)
```

## The roles

| Role | = real component | Responsibility |
|---|---|---|
| **CEO** | `src/route_dispatch.py` + the CEO verify gate | **Coordinate.** Read the CIO's ticket, dispatch to the right worker, validate the result. The dispatcher *is* the CEO. |
| **CIO** | the **Mouth** — `src/mouth.py` (+ `src/keyword_mouth.py`) | **Digest input.** Raw turn → clean ticket: intent, route, entities, cleaned search query. Rules-based today; a LoRA intent adapter is the later upgrade. |
| **CRO** | `VaultRetriever` + the (future) `web` tool | **Gather information.** Vault RAG retrieval now; web / deep-research later. |
| **CTO** | the **Stomach** — `rion-500m-rag` (+ task LoRA adapters) | **Reason & generate.** Answers, code, synthesis. The 500M core. |
| **CFO** | the CFO desk / accounting code | **Meter resources.** Per-turn token usage, latency, budget. No model. |
| **CPO** | the CPO desk / formatter | **Format & present** the final output to the user. |

## Rules of thumb (to stop the drift)

- **Mouth = CIO, Stomach = CTO** — those are aliases (the input-digester / reasoning-core split from
  Cycle 27). Both names are fine; they mean the same components.
- **CEO ≠ CFO.** Coordination/dispatch is the CEO. The CFO only counts tokens.
- **CTO ≠ CRO.** Generation is the CTO. Research/retrieval is the CRO.
- On one GPU the roles run **sequentially** (shared 500M base, swap the per-role LoRA adapter). A truly
  "parallel C-suite" needs multiple GPUs or adapter-batching — aspirational for now.

_Established 2026-06-30. Grounded in Cycle 22 (CEO=coordinator, CTO=coder) and the Cycle-61 GUI desks
(CRO=research, CFO=token usage, CPO)._
