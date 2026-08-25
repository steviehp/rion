---
type: reference
source: docs/plans/context_contamination_mitigation.md
---

# Context Contamination & Attention Leakage Mitigation Plan

## 1. Problem Statement
During multi-turn Retrieval-Augmented Generation (RAG) conversations, small local models (e.g., Rion-500M) exhibit **Context Contamination**. When the user shifts the topic (e.g., from *Porsche* to *Ferrari* to *Ford*), the model's self-attention heads fail to isolate the current retrieved context from the historical context in the conversation history. This causes the model to mix up facts, such as stating that Ford is headquartered in Stuttgart (Porsche) or was founded in 1947 (Ferrari).

---

## 2. Root Cause Analysis
*   **Weak Entity Binding**: Small models (under 1B parameters) have fewer attention heads and lower capacity to maintain distinct token-entity bindings over long contexts.
*   **Prompt Boundary Blurring**: Standard text-based turn markers (e.g., `### User:`, `### Assistant:`) do not provide strong enough structural boundaries. The model treats the entire prompt as a single flat document.
*   **History Pollution**: Unrelated historical turns act as semantic "distractors," pulling the model's attention away from the newly retrieved facts.

---

## 3. Mitigation Strategies

### A. Strict XML Context Isolation
We will modify `src/rag_prompt.py` to wrap the retrieved context, system instructions, and conversation history in clear, high-contrast XML tags. This provides a strong structural cue for the model's attention heads.

```xml
<system_instructions>
...
</system_instructions>

<retrieved_context>
...
</retrieved_context>

<conversation_history>
...
</conversation_history>
```

### B. Entity-Grounding Prompt Updates
We will update the `SYSTEM_PROMPT` to explicitly instruct the model to bind facts strictly to the current retrieved context:
*   *"Never mix specifications, years, founders, or locations of different companies or products."*
*   *"Do not carry over facts from the conversation history if they are not supported by the current retrieved context."*

### C. Topic-Shift History Pruning
We will modify the history management in `run_rag.py`. When a new query is received:
1.  The Mouth/CIO extracts the keywords of the current query.
2.  The CIO compares these keywords to the keywords of the previous turn.
3.  If a **topic shift** is detected (e.g., no overlapping entities or categories), the CIO prunes the history (or clears it) so that old, unrelated facts do not pollute the active context window.

---

## 4. Verification Plan
We will write a simulation script `scratch/test_context_contamination.py` that:
1.  Simulates the user's exact conversation sequence (Porsche $\rightarrow$ 911 $\rightarrow$ Ferrari $\rightarrow$ Ford).
2.  Runs the sequence under the old prompt structure and logs the mixed-up outputs.
3.  Runs the sequence under the new XML-isolated and pruned structure and logs the corrected outputs.
