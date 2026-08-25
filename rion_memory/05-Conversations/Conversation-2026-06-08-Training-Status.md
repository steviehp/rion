---
type: conversation
description: Steve checked in on the Rion-125M training run.
date: 2026-06-08
participants: [Steve, Rion]
---

# Conversation: Training Status Check — 2026-06-08

## Summary

[[Steve]] checked in on the [[Rion]]-125M training run. [[Rion]] read checkpoint files directly from binary (no torch installed in sandbox), extracting training stats. Training was still running, then completed. [[Steve]] asked about next steps and [[Rion]] found the docs outlining the [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]]/[[FAISS-Obsidian-Integration]] integration as the immediate priority.

## Key Facts Learned

- Phase 1 (125M) training at step 17,500 had val loss 1.2390, PPL 3.45
- best.pt (most recent check) shows step 20,500, val loss 1.1929, PPL 3.30
- Training subsequently finished all 50,000 steps
- 9 `.txt` files in `data/` were converted to `.md`
- Next milestone is [[FAISS-Obsidian-Integration]] + [[FAISS-Obsidian-Integration]] live-retrieval integration
- [[Steve]] uses [[FAISS-Obsidian-Integration]]; the vault is at `rion/rion_memory/`

## Decisions Made

- [[Decision-005-FAISS-Integration-Next-Milestone]]

## New Relationships

- Confirmed: [[Relationship-Steve-Rion]]

## New Tasks

- Build [[FAISS-Obsidian-Integration]] watchdog + vector index system
- Scaffold `rion_memory` [[FAISS-Obsidian-Integration]] vault with full memory structure

## Important Quotes

> "lowkey the model finished training but i forgot what i was supposed to do with it"

> "do me a favor, rewrite all the .txt documents as .md files"

## Follow-Up Items

- Start [[FAISS-Obsidian-Integration]] project
- Optionally kick off Phase 2 (350M) training in parallel
- Re-check best.pt once training fully settles for final val loss
