# Plan: Agentic RAG (Think-Search-Answer-Verify) + retrain

Status: **designed, not built** (2026-07-01). Build `gen_tst_traces.py` → retrain → measure. Owner: Steve.

## Goal
Make the multi-call pipeline actually work on the 500M:

```
CIO (Mouth, rules) digests → CTO thinks + emits <search>query</search>
   → CRO retrieves → context into hot memory → CTO answers → CEO verifies coherency → reply
```

## Why it's blocked (the evidence)
Cycle 77 ablation (`cycles/cycle77_tst_ablation.py`, results in `results/tst_ablation.json`, 2026-07-01, pre-retrain):

| arm | accuracy | retr-hit | search-fire |
|---|---|---|---|
| A no-retrieval, 1 call | 13.9% | 0% | — |
| **B 1-call RAG on raw Q (the bar)** | **94.4%** | 100% | — |
| C TST 3-call (Cycle 76) | 11.1% | 0% | 0% |
| C+ TST + fallback retrieval | 47.2% | 100% | 0% |

- The model never emits `<search>` (0% fire) → C collapses to no-retrieval.
- Even with perfect retrieval (C+ 100% retr-hit), prefilling the model's garbage "thoughts" **halves** accuracy vs B. The extra call is net-negative until trained.
- **Root cause: the model has never seen the think/search/answer format.** One unlock (format training), not three.

## Design decisions already settled
1. **Rules/embeddings do what they can; the model does only what they can't.** Every model call is a failure point and they multiply — a 3-touchpoint chain at 80%/link ≈ 50% end-to-end.
2. **Add one model-driven link at a time; keep it only if Cycle 77 shows it beating B's 94%.** No blind 5-step chain.
3. **Hot memory = in-RAM (`src/memory.py`) for the turn.** `scratch.md` only for cross-session persistence, and it must stay `type: thinking` so the retriever ignores it (already excluded) — do not re-poison the vault.
4. **CEO coherency gate starts as rules** (non-empty, not a bare greeting, contains a retrieved token). Promote to a model call only if rules miss failures and the model version beats the bar.
5. Retrieve on the Mouth's cleaned query by default; model-generated queries only need to prove out on vague/multi-hop questions.

## Build: `cycles/gen_tst_traces.py` (model on `cycles/gen_tool_traces.py`)
Synthesize SFT traces from the vault so the format is learned:
```
### User: {question}
### Assistant:
### Thoughts: The user is asking about {entity}. <search>{good query}</search>
### Context: {retrieved chunk(s)}
### Answer: {answer grounded in the chunk}
```
- Source questions/answers from the vault the same way Cycle 77 does (company-note facts: founded/founder/HQ; plus concept notes).
- The `<search>` query = a clean keyword query (teach good query-writing, not the raw question parroted).
- Optional verify tail for the CEO gate: `### Verify: grounded=yes` style, only if we decide to train that link.
- Fold into the pending **conversational retrain** (also fixes the greeting / "I am looking for my help" mirroring) — one run covers persona + TST format.

## Success criteria (re-run Cycle 77 after retrain)
- C+ **search-fire** climbs from 0% → high.
- C / C+ **accuracy crosses B's 94%**. If it only ties B via fallback, decomposition isn't earning its 3× cost → keep 1-call B in production and shelve TST.

## Related
- Harness: `cycles/cycle77_tst_ablation.py`; TST loop: `cycles/cycle76_think_search_think.py`
- Retriever is now metadata-aware (`run_rag.py` VaultRetriever, excludes `type: thinking`) — **re-index before running** (`python run_vault_indexer.py --vault rion_memory --output data/vault_index.pt`).
- Canonical roles: `docs/roles.md`. Trace pattern precedent: `cycles/gen_tool_traces.py`.
