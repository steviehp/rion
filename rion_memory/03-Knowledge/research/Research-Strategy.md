---
type: knowledge
description: The strategic synthesis and long-term vision of the Rion project, prioritizing decoupled memory over training speed.
domain: research, strategy
confidence: 100
---

# Research Strategy

## Definition
The high-level strategic roadmap of the [[Rion]] project, focusing on externalizing knowledge from weights to bypass the parameter scaling bottleneck.

## Context
[[Rion]]'s research strategy shifted from trying to speed up SGD training to questioning why we pay SGD to memorize facts in the first place. By shifting facts to a non-parametric store, [[Rion]] aims to train a compact 500M reasoning core rather than a massive 7B memorizer.

## Three Categories of Optimization
1. **Better Learning**: Modifying weight updates (optimizers, schedules). Most ideas died here, but [[Concept-Muon-Optimizer|Muon]] survived as a key asset.
2. **Better Utilization**: GPU engineering (kernel fusion, [[Concept-FlashAttention|FlashAttention]]). Untouched but represents literal speedups.
3. **Stop Training So Much**: Decoupling memory from the core. This is where [[Rion]] lives and has returned the strongest signal.

## Related Concepts
- [[Rion-Architecture]]
- [[Project-Assumptions]]
- [[Research-Cookbook]]

## References
- `docs/RESEARCH_STRATEGY.md`
