# [[Concept-C-Suite-Architecture|C-Suite]] Multi-Agent Architecture

[[Rion]] achieves local edge deployment by combining the parametric core with an asynchronous multi-agent coordination system.
The system features a CIO (the Mouth) that digests each turn into a clean ticket, a CEO that dispatches the ticket and validates the result, a CRO that retrieves facts from the vault, a CTO (the Stomach — the 500M core) that reasons and generates, a CFO that meters tokens and latency, and a CPO that formats the reply. Canonical role definitions live in `docs/roles.md`.
An earlier prototype coordinated CEO/CFO/CTO/CMO through a shared JSON blackboard; the current design runs the roles as an inline sequential pipeline (memory compaction is separate infrastructure in `src/memory.py`, not the CFO).

