---
type: knowledge
description: The Explore-mode assumptions and probes for the Rion project, attacking the static-weights paradigm.
domain: research, deep_learning
confidence: 100
---

# Project Assumptions

## Definition
A set of core assumptions about deep learning and language models that the [[Rion]] project actively questions and tests via cheap, falsifiable probes.

## Context
[[Rion]]'s core research strategy is to challenge the sacred assumption that "intelligence must be compressed into static weights." By decoupling knowledge from weights, [[Rion]] explores alternative paradigms like continual learning, online knowledge editing, and variable/iterative compute.

## Core Assumptions Under Attack

1. **Knowledge Lives in Weights**: [[Rion]] bet: Knowledge lives in an external store; weights only compute.
2. **Parameter Count Scales with Knowledge**: [[Rion]] bet: Decoupled knowledge allows parameters to stay constant while memory grows.
3. **One Network for Storage & Computation**: [[Rion]] bet: Separate substrates (a reasoning core + a knowledge store).
4. **Inference = Fixed Compute per Token**: [[Rion]] bet: Variable/iterative compute (thinking longer on harder tokens).
5. **Frozen Model at Inference**: [[Rion]] bet: Continual test-time writes into memory.
6. **Memory = Passive Retrieval**: [[Rion]] bet: Memory writes itself, storing only novel or useful items.

## Related Concepts
- [[Concept-Memory-Gated-Training]]
- [[Concept-kNN-Retrieval]]
- [[Rion-Architecture]]
- [[Research-Strategy]]
- [[Research-Cookbook]]

## References
- `docs/ASSUMPTIONS.md`
