---
type: knowledge
description: An inter-process communication pattern used to exchange data between isolated processes without blocking the main execution thread.
domain: systems, parallel_programming
confidence: 100
---

# Concept: Asynchronous IPC

## Definition
Asynchronous Inter-Process Communication (IPC) is a systems programming pattern where separate processes exchange data (e.g. via sockets, shared memory, or message queues) without waiting for a response, allowing parallel execution.

## Context
[[Rion]]'s [[Concept-C-Suite-Architecture|C-Suite]] multi-agent layer requires running code validation in an isolated sandbox (CTO) and handling parallel batching. To bypass Python's Global Interpreter Lock (GIL), [[Rion]] implements socket-based IPC queues, allowing the orchestrator to dispatch tasks and receive results asynchronously.

## Benefits in [[Rion]]
- **GIL Elimination**: By running agents in separate processes, [[Rion]] utilizes multiple CPU cores fully.
- **Non-blocking Execution**: The main orchestrator can compile documents or handle user interaction while the CTO executes code in the background.
- **Process Isolation**: If the CTO runs buggy or malicious code in the sandbox, it cannot crash the main [[Rion]] process.

## Related Concepts
- [[Concept-C-Suite-Architecture]]
- [[Rion-Architecture]]

## References
- `cycles/cycle31_batching_benchmark.py`
- `cycles/cycle28_unified_mouth_stomach_csuite.py`
