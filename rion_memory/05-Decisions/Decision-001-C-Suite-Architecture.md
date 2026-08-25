---
type: decision
description: Architectural Decision Record (ADR) detailing the adoption of the C-Suite multi-agent orchestration pattern for Rion.
domain: agentic_systems, architecture
confidence: 100
---

# Decision 001: [[Concept-C-Suite-Architecture|C-Suite]] Multi-Agent Architecture

## Status
**APPROVED** (Date: 2026-06-20)

## Context
Running a single-agent reasoning loop on resource-constrained local hardware ("shitboxes") often leads to context window saturation, cognitive drift, and failure in complex reasoning or code-execution tasks. A single model trying to orchestrate, retrieve, write code, and debug simultaneously becomes overwhelmed.

## Decision
We decided to adopt a multi-agent **[[Concept-C-Suite-Architecture|C-Suite]] Architecture** where a single local model ([[Rion]]) dynamically assumes specialized roles with tailored system prompts and memory constraints:
1. **CEO (Chief Executive Officer)**: The central orchestrator that decomposes user requests, delegates tasks to other roles, and synthesizes the final output.
2. **CFO (Chief Financial Officer)**: The memory and context manager responsible for vector retrieval, context window monitoring, and sliding-window compaction.
3. **CTO (Chief Technology Officer)**: The technical specialist responsible for writing code, running it in the local sandbox, and debugging errors.

## Consequences
- **Context Efficiency**: The CFO can prune and compact history, keeping the active context window clean for the CEO and CTO.
- **Role Specialization**: Tailored system prompts for each role improve task success rates compared to a single generic prompt.
- **Modularity**: New specialist roles can be dynamically spawned and hired by the CEO as needed.

## Related Decisions
- [[Decision-003-TinyStories-Dataset]]
