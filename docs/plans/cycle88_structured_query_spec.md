# Cycle 88 Spec — Structured Query Representation for Retrieval

**Status: MEASURED (2026-08-26) — `cycles/cycle88_structured_query.py`, retrieval-only,
deterministic, no GPU. Result: `entities + field` beats the raw sentence by +4.8pp on gold-note
recall while using half the words. NOT shipped into `run_rag` — see Acceptance below.**

## Why this cycle exists

Steve's proposal: instead of embedding a sentence, break the input into the *things* it mentions
and the *relation* it asks for — "I walk the dog" → (I, walk, dog); "Who founded Ferrari?" →
(Ferrari, founders) — and operate on that tuple. The analogy offered was IP addresses: short,
structured, hierarchical symbols instead of prose.

That analogy is closer than it looks. The literature term is **semantic IDs** (RQ-VAE style):
an item becomes a tuple of codebook indices, `(12, 87, 3, 45)`, and — exactly like IP subnets —
**shared prefixes mean semantic proximity**. Retrieval by prefix rather than by full-vector
similarity is a real technique (TIGER and related generative-retrieval work).

The reason to test it here is that **rion already computes the decomposition and then throws it
away.** `src/mouth.py` extracts entities/intent/route on every turn, and `src/fact_lookup.py`
(Cycle 85) classifies which FIELD a question asks for. Retrieval then ignores both and embeds the
raw sentence. So the structured query costs nothing extra — it is already sitting there.

## What was measured

Gold-note recall in top-k over cycle77's question bank (facts + hard, n=42 with a resolvable
company). Retrieval only: no generation, no sampling, no GPU.

| retrieval query | gold in top-3 | mean words |
|---|---|---|
| raw question | 39/42 = 92.9% | 4.7 |
| entities only | 39/42 = 92.9% | 1.4 |
| **entities + field** | **41/42 = 97.6%** | **2.4** |
| field only | 1/42 = 2.4% | 1.0 |
| mouth `search_query` | 39/42 = 92.9% | 1.4 |

Three things fall out:

1. **Everything in the sentence except the entities is dead weight for retrieval.** "entities
   only" ties the raw question at a third of the length. The verbs, articles and question words
   contribute nothing the embedding needed.
2. **Adding the relation is what wins.** +4.8pp over the sentence, still half the words. The
   field ("founded", "headquarters") disambiguates *which chunk of the right note* to surface.
3. **The relation alone is worthless** (2.4%) — it retrieves "founded" chunks belonging to
   arbitrary companies. The tuple only works as a tuple, which is the point of the proposal.

## Where the idea stops working

The same decomposition applied to the *utterance* loses what an assistant cannot afford:

```
"I walk the dog"        -> (I, walk, dog)
"I walked the dog"      -> (I, walk, dog)     tense gone
"I will walk the dog"   -> (I, walk, dog)     aspect gone
"I didn't walk the dog" -> (I, walk, dog)     NEGATION gone
"Should I walk the dog" -> (I, walk, dog)     modality gone
```

Four distinct meanings, one tuple. Fatal for conversation. But **stored knowledge has no tense**
— `(Ferrari, founded_by, Enzo Ferrari)` is timeless — which is exactly why the vault mesh
(Cycle 84) uses typed triples and works.

So the line is: **structured for retrieval and memory, surface for utterances.** rion already
draws that line correctly; this cycle only shows the retrieval side is under-exploited.

Also worth stating: this cannot help throughput. Cycle 87 measured prefill at 5–11% of a turn
against decode's 89–95%, so shortening the query is a precision play, not a speed one.

## Acceptance / why it is not shipped yet

+4.8pp is **2 questions out of 42**. Retrieval is deterministic so it is not sampling noise, but
it is a small sample, and the last change to the retrieval corpus (entity promotion) looked good
on every intermediate metric and then cost 9.4pp on cycle79.

Before wiring `entities + field` into `run_rag`'s `search_query`:

1. Re-run on a larger/held-out question set — the current bank is 42 items built from the same
   company notes being retrieved.
2. Run `cycle79 --live` end-to-end. Top-3 recall is a proxy; answer accuracy is the target, and
   Cycle 85 already showed the two can diverge (the model had both founding years in context and
   still answered the wrong field).
3. Check the failure mode when the Mouth extracts NO entity — the query collapses to the field
   alone, which measured 2.4%. Needs a fallback to the raw sentence.

Point 3 is the blocking one: a silent collapse to a 2.4% query is worse than never changing
anything.

## Reproduce

```
python cycles/cycle88_structured_query.py --json results/cycle88_structured_query.json
```

## Related
- Cycle 85 (`docs/…`, `src/fact_lookup.py`) — the field classifier reused here
- Cycle 84 (`src/mesh_ops.py`) — typed triples for stored knowledge
- Cycle 87 (`cycles/cycle87_offload_feasibility.py`) — prefill/decode split
- `rion_memory/04-Concepts/Concept-Efficiency-Methods.md`
