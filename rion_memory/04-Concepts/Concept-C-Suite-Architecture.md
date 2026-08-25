---
type: knowledge
description: Rion's C-Suite — six specialized roles (CIO, CEO, CRO, CTO, CFO, CPO) that pipeline a turn from input digest to formatted reply.
domain: multi_agent, systems
confidence: 95
---

# Concept: C-Suite Multi-Agent Architecture

## Definition

A multi-role coordination system that pipelines each user turn through six specialized roles. The canonical definitions live in `docs/roles.md` (the single source of truth): CIO digests input, CEO dispatches and validates, CRO retrieves facts, CTO reasons and generates, CFO meters resources, and CPO formats the reply. On one GPU the roles run sequentially, sharing the 500M base and swapping a per-role LoRA adapter.

## Context

Single-model inference on a small core has cognitive limits. The C-Suite architecture compensates by decomposing tasks across specialized roles, similar to how a company decomposes work across departments.

## Roles

| Role | = component | Responsibility |
|---|---|---|
| **CIO** | the Mouth (`src/mouth.py`) | Digest the raw turn → clean ticket (intent, route, entities, query) |
| **CEO** | `src/route_dispatch.py` | Dispatch the ticket to the right worker; validate the result |
| **CRO** | `VaultRetriever` (+ future web) | Gather information: vault RAG now, web later |
| **CTO** | the Stomach (`rion-500m` + LoRA) | Reason & generate: answers, code, synthesis |
| **CFO** | accounting code | Meter per-turn tokens, latency, and budget (no model) |
| **CPO** | formatter | Format & present the final reply |

## Key Mechanisms

- **Inline sequential pipeline**: CIO→CEO→CRO→CTO→CPO run in order per turn (CFO meters throughout); rules-based routing wired into `run_rag`
- **Compress-not-clear memory** (`src/memory.py`): Hot verbatim turns; on a topic shift the old topic is demoted to a compact Warm one-line memory (infrastructure, not the CFO)
- **KV-Cache Hot-Loading**: static system prompts prefilled once, serialized to `.kvc`, loaded directly to VRAM
- **(Historical) JSON Blackboard + DAG**: an earlier prototype coordinated CEO/CFO/CTO/CMO over `workspace.json` with DAG-parallel tasks (1.24x speedup, Cycle 42); superseded by the inline pipeline above

## Examples

- Cycle 28: Unified Mouth-Stomach C-Suite multi-turn simulation
- Cycle 31: GIL-free parallel batching IPC benchmark
- Cycle 32: GUI server with real-time C-Suite dashboard
- Cycle 42: DAG blackboard achieved 19.2% latency reduction

## Related Concepts

- [[Rion-Architecture]]
- [[Concept-KV-Cache-Serialization]]
- [[Concept-kNN-Retrieval]]

## Contradictions

- Multi-agent latency adds user-facing delay. Parallel DAG mitigates but doesn't eliminate.

## References

- `cycles/cycle28_unified_mouth_stomach_csuite.py`
- `cycles/cycle32_gui_server.py`
- `cycles/cycle42_dag_blackboard.py`

## Linked Memories

- [[Capabilities]]
- [[Limitations]]
- [[Lesson-004-DAG-Parallelism-Saves-19pct-Latency]]
