---
type: knowledge
description: Guidelines and lab notebook for running 1-day probes in the Rion project.
domain: research, methodology
confidence: 100
---

# Research Cookbook

## Definition
The operational methodology for the [[Rion]] project, emphasizing rapid-fire 1-day experiments ("probes") that end in a definitive **KILL** or **KEEP** decision.

## Core Principles
1. **Ship Probes, Not Theories**: Focus on cheap, falsifiable experiments rather than elaborate philosophical ideas.
2. **The Three Layers**:
   - **Assets**: Things that survived reality (e.g., [[Concept-Muon-Optimizer|Muon]] optimizer).
   - **Detectors**: Protocols that prevent self-deception (e.g., [[RESULTS_VALIDITY_PROTOCOL]]).
   - **Assumptions**: Deep learning assumptions under attack (e.g., [[Project-Assumptions]]).
3. **The Validation Loop**: Every probe must pass convergence, compute-matching, paired-seed checks, and anti-tautology controls.

## Key Probes
- **Probe A (Online Editing)**: Evaluates if a model can learn and reason over a new fact after training with zero weight updates. Status: **KEEP** (scoped).
- **Probe B (Variable Compute)**: Evaluates if a weight-shared cell can compose to arbitrary depths at inference time. Status: **KEEP** (robustness requires intermediate re-discretization).

## Related Concepts
- [[Research-Strategy]]
- [[Project-Assumptions]]
- [[Rion-Architecture]]

## References
- `docs/COOKBOOK.md`
- `docs/logs/RESULTS_VALIDITY_PROTOCOL.md`
