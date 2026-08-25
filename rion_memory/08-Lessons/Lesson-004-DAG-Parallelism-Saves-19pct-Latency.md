---
type: lesson
description: Replacing the hardcoded serial C-Suite pipeline with a JSON blackboard DAG reduced total task execution latency by…
category: multi_agent_systems
confidence: 95
---

# Lesson 004: DAG-Driven [[Concept-C-Suite-Architecture|C-Suite]] Parallelism Saves 19% Wall-Clock Latency

> **Historical (Cycle 42).** Uses the old C-Suite labels (CEO/CFO/CTO/CMO + JSON blackboard). Current canonical roles are CIO/CEO/CRO/CTO/CFO/CPO — see `docs/roles.md`. The DAG blackboard was later superseded by the inline sequential pipeline; the latency result below still stands as recorded.

## Observation

Replacing the hardcoded serial [[Concept-C-Suite-Architecture|C-Suite]] pipeline with a JSON blackboard DAG reduced total task execution latency by 19.2% (4.902s → 3.963s, 1.24x speedup).

## What Happened

Cycle 42 implemented a DAG-driven blackboard where each task declares its dependencies. Four concurrent worker threads (CEO, CFO, CTO, CMO) poll the board and claim tasks atomically when dependencies are satisfied.

CTO (1.5s) and CMO (1.0s) ran in parallel after CFO completed — saving 1.0s of overlap time.

## Why It Happened

Serial pipelines leave GPUs and CPU threads idle while one agent finishes. The DAG scheduler exposes independent branches and fills idle time with parallel work.

## Future Guidance

- Always model [[Concept-C-Suite-Architecture|C-Suite]] tasks as a DAG before implementing. Hardcoded serial order is almost always suboptimal.
- Real [[Concept-Large-Language-Model|LLM]] inference calls (10–30s each) will produce dramatically larger speedups than the simulated 0.3–1.5s used in Cycle 42.
- Thread-safe atomic `try_claim_task()` prevents race conditions. 20ms polling overhead is negligible.

## Related Memories

- [[Concept-C-Suite-Architecture]]
- [[Capabilities]]

## Related Decisions

*(none — architectural finding, not a decision point)*
