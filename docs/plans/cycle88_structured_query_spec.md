# Cycle 88 Spec — Structured Query Representation for Retrieval

**Status: MEASURED, THEN RE-MEASURED — NOT SHIPPING (2026-08-26).**
`cycles/cycle88_structured_query.py`, retrieval-only, deterministic, no GPU.

The original +4.8pp was measured on 12 of 95 company notes. At full coverage it is **+1.0pp
(3 questions in 312)**, and the "half the words" saving turns out to cost nothing to save —
the retrieval query is embedded, never prompted, so shortening it frees zero model context.
See *Re-measured at full coverage* below. The first table is kept as written so the size of
the correction stays visible.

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

## Re-measured at full coverage (2026-08-26, same day)

The bank above came from `cycle77.build_qbank`, which does `sorted(files)` and then breaks once
it has `n_companies` notes. At the default of 12 that is **AMD..BYD — 12 of 95**. The same flaw
invalidated Cycle 85's headline number, so every retrieval cycle sharing that bank was re-run at
`--n-companies 95`.

| retrieval query | n=45 (12 notes) | n=312 (95 notes) | mean words |
|---|---|---|---|
| raw question | 97.8% | 97.4% | 4.9 |
| entities only | 97.8% | 97.4% | 1.7 |
| **entities + field** | **100.0%** | **98.4%** | 2.7 |
| field only | 2.2% | 3.8% | 1.0 |
| mouth `search_query` | 97.8% | 97.4% | 1.7 |

**+4.8pp → +1.0pp.** Two separate effects were being read as one:

1. *Small sample.* The original 42-item bank had a raw-question baseline of 92.9%. At 312 items
   the same baseline is 97.4%. Most of the "gain" was the baseline being unluckily low on 42
   questions, not the structured query being good.
2. *A confounded entity extractor.* The 42-item measurement ran against a `FactStore` whose alias
   map let one note's `[[wikilink]]` claim another note's name. Part of what `entities + field`
   appeared to fix was bad entity resolution, which is now fixed at the source.

### The token saving is not a saving

The original write-up sold `entities + field` on "half the words". That column measures the
**retrieval query**, and in `run_rag.py` `search_query` is passed to `retriever.search()` and
nowhere else — `build_prompt` receives the question, the retrieved chunks and the history. The
query is embedded, never prompted. Shortening it frees **zero** of the 1024-token window.

So the whole case for this change is +1.0pp, which is 3 questions out of 312, and buying those 3
requires adding a raw-sentence fallback to avoid collapsing to 3.8% whenever the Mouth extracts
no entity. That is a lot of new failure surface for 3 questions.

### Postscript: +1.0pp → +0.0pp

After the indirect question generator was cleaned (`cycle77.build_hard_qbank` was
emitting category "products" like *fuels* and *coffee*, and auto-satisfiable golds), the
remaining +1.0pp went to zero — `entities + field` and the raw question now tie at 96.9%
on the 350-question bank. The effect measured on 42 questions was, end to end, an artifact
of the bank.

**Decision: not shipping.** `entities + field` is real but marginal, and the mechanism it was
supposed to exploit (shorter queries → more context for chunks) does not exist. Recorded here so
it is not re-proposed. Cycle 89's per-entity budget is the change from this family that survived
full coverage — it got *stronger*, not weaker.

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

## Acceptance — resolved, and the answer was no

The original gate was three items. Item 1 settled the question on its own:

1. ~~Re-run on a larger question set~~ — **done.** 42 → 312 questions. +4.8pp → +1.0pp.
2. ~~Run `cycle79 --live`~~ — **not worth the GPU time.** Top-3 recall is a proxy for answer
   accuracy, and at +1.0pp the proxy is already inside the range where Cycle 89 showed a real
   retrieval improvement producing exactly zero benchmark movement (49/53 before and after).
3. ~~Fallback for zero-entity questions~~ — **moot.** This was the blocking item; there is now
   nothing to unblock.

The standing lesson from the entity-promotion revert applies in reverse here. That change looked
good on every intermediate metric and cost 9.4pp live. This one looks marginal on the intermediate
metric and would add a fallback path to protect a 3.8% collapse. Neither direction is worth
shipping on a 42-question bank.

**The generalisable finding is not about structured queries.** It is that `build_qbank` breaking
at 12 of 95 notes silently shrank every measurement in this family — Cycle 85 (6/6, which hid five
companies answered as the wrong company), Cycle 88 (+4.8pp → +1.0pp) and Cycle 89 (which held).
`cycle88` and `cycle89` now default to `--n-companies 95`; `cycle77`'s default stays at 12 because
`cycle79` generates against it on the GPU.

## Reproduce

```
python cycles/cycle88_structured_query.py --json results/cycle88_structured_query.json
python cycles/cycle88_structured_query.py --n-companies 12    # the original, small bank
```

## Related
- Cycle 85 (`docs/…`, `src/fact_lookup.py`) — the field classifier reused here
- Cycle 84 (`src/mesh_ops.py`) — typed triples for stored knowledge
- Cycle 87 (`cycles/cycle87_offload_feasibility.py`) — prefill/decode split
- `rion_memory/04-Concepts/Concept-Efficiency-Methods.md`
