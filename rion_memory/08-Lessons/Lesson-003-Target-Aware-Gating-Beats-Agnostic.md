---
type: lesson
description: Standard target-agnostic memory gating incorrectly suppresses gradients 53% of the time when the database has…
category: training_research
confidence: 95
---

# Lesson 003: Target-Aware Gating Outperforms Standard Gating Under Database Conflict

## Observation

Standard target-agnostic memory gating incorrectly suppresses gradients 53% of the time when the database has corrupted entries. Target-aware gating drops this to 7–11%.

## What Happened

Cycle 41 tested both gating variants under 20% and 50% database contradiction rates on a character-level SeqRNN trained on Tiny Shakespeare.

Standard gating: $\lambda \approx 0.54$ even on corrupted database steps → core underfits, PPL 10.15
Target-aware gating: $\lambda \approx 0.07–0.11$ on corrupted steps → core re-activates gradients, PPL 10.00

Hybrid PPL improvement: 7.01 vs 7.24 at 20% corruption rate.

## Why It Happened

Standard gating uses only distance and entropy signals — it has no way to know if the database is lying. Target-aware gating adds a ground-truth match check: only suppress if `y_db == y_true`.

## Future Guidance

- Always use target-aware gating variant when the kNN database may contain noise or contradictions.
- For clean, curated databases (like the [[FAISS-Obsidian-Integration]] vault integration), standard gating may still be fine.
- The target-aware variant is strictly better and has no downside when ground truth is available.

## Related Memories

- [[Concept-Memory-Gated-Training]]
- [[Rion-Architecture]]

## Related Decisions

- [[Decision-001-Decouple-Memory-From-Core]]
