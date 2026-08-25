---
type: example
category: conversation, cfo, memory
description: Few-shot demonstration of the CFO performing context compaction on a conversation.
---

# Example: CFO Context Compaction

> **Superseded labels.** This demonstrates memory/context compaction, but in the current design that is infrastructure (`src/memory.py`), **not** the CFO — the CFO only meters tokens/latency. Canonical roles: `docs/roles.md`.

## Raw Conversation History
```
User: Let's start training Rion-125M. We should use a learning rate of 6e-4.
Agent: Got it. I will initialize the training script with a learning rate of 6e-4.
User: Wait, also make sure we use a batch size of 8 and 8 gradient accumulation steps.
Agent: Understood. Effective batch size will be 64. I have updated the config.
User: Let's run it for 50,000 steps.
Agent: Starting the pretraining run for 50,000 steps.
```

## CFO Compaction Process

### 1. Hot Verbatim (Last 2 turns preserved exactly)
- User: "Let's run it for 50,000 steps."
- Agent: "Starting the pretraining run for 50,000 steps."

### 2. Warm Summaries (Recent turns compacted)
- **Turn 1-2**: User requested starting [[Rion]]-125M training. Agreed on a learning rate of `6e-4`.
- **Turn 3-4**: User specified a batch size of `8` with `8` gradient accumulation steps (effective batch size of `64`). Config was updated accordingly.

### 3. Cold Backstory (Historical facts consolidated)
The user initiated a pretraining run for the [[Rion-125M-Training|Rion-125M]] model config. The training hyperparameters were set to: learning rate = `6e-4`, batch size = `8`, gradient accumulation steps = `8` (effective batch size = `64`), and total training steps = `50,000`.

## Resulting State
The CFO writes this structured memory back to `workspace.json`, keeping the context footprint minimal and avoiding KV-cache explosion.
