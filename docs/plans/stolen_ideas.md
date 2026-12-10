# Ideas taken from the repo screenshots (2026-12-10)

Ideas only. Nothing below copies code from those projects (Odysseus is AGPL-3.0, and the rest
weren't read beyond their READMEs). Every item had to pass three rules before it got built tonight:
no new downloads or packages, no use of the PRO 2000 while healing runs, and no edits to
`cycles/pretrain_500m.py` or `src/rion_transformer.py`.

## The list

| # | Idea | Where it came from | Verdict |
|---|------|--------------------|---------|
| 1 | Capture good answers as training data, rated by you | Trace-distillation repos (Hermes agent, Strata) | **Build** |
| 2 | Auto-ontology: grow the fact store's names from the vault | NVIDIA Auto Ontology | **Build**, small version |
| 3 | Read answers and documents aloud | sherpa-onnx (offline voice) | **Build** with the browser's own voice; sherpa-onnx needs a download |
| 4 | Skills: a `/` menu of ready-made prompts | Astra skills, taste-skill | **Build** |
| 5 | Import files into Documents | ragflow, Odysseus | **Build** for text, Markdown, HTML and CSV; no PDF (no PDF library installed) |
| 6 | Looped middle layers | Inkling 2 Mini | **Experiment** on the T2000 toy model (Cycle 99) |
| 7 | Ternary / 2-bit weights so the 4B fits the T2000 | Bonsai 2.5 | **Plan only**: needs the PRO 2000 after healing |
| 8 | Offline speech-to-text | sherpa-onnx | **Plan only**: needs a model download and your OK |
| 9 | Pack the context by sentence instead of by chunk | context-compress (MIT) | **Built, now default**: Cycle 100, 85.1% → 88.6% |
| 10 | Order the evidence on purpose | MORSE (arXiv 2609.27380) | **Measured, lost**: best-last 82.6%; best-first stays |
| 11 | Long-term memory as dated notes | ReMe (Apache-2.0), recall (MIT SDK / FSL server), mnemon (Apache-2.0) | **Built** (v0.12.0) |

Not taken: Basalt (a custom architecture with nothing that transfers), and the Blender and CAD MCP
servers (the 500M can't plan multi-step 3D tool use).

---

## 1. Rated answers as training data

**Idea.** Every research part and every file or tool answer is a (question, context, answer)
example in exactly the format Rion is fine-tuned on. Keep them, let you mark the good ones, and
export only those, so the next fine-tune learns from answers you approved.

**Plan.**
- `src/traces.py`: `log(kind, q, ctx, a, meta)` appends a JSON line to
  `data/traces/YYYY-MM.jsonl` and returns an id. `rate(id, +1|-1)` appends a rating line.
  Append-only, so it never rewrites or corrupts a file.
- `rion_web.py`: log each research part (question, the notes it read, the text) and each
  chat turn answered from a file or tool result. The `done` event carries the trace id.
- UI: thumbs up and down on those answers and on research reports, sent to `POST /api/rate`.
- Settings → Research → "Save answers for training" (on by default; everything stays on this
  machine).
- `cycles/traces_to_sft.py`: read the traces, keep the ones rated up, and pack them with
  `build_prompt` and `pack()` exactly like `gen_external_traces.py`, into `data/rag_sft_traces/`.

**Audit.**
- *Risk: self-distillation of bad answers.* The 500M's raw answers are often weak, and training on
  them unfiltered would reinforce mistakes. **Fix:** export only what you rated up. Unrated is the
  default and is never exported.
- *Risk: plain chat turns from the vault.* `rion_web` only sees the question and the sources'
  file names, not the retrieved text, so a chat turn's context can't be rebuilt exactly.
  **Fix:** log only turns whose context the server actually has (research parts, files, tools).
  Plain vault chat waits until `run_rag` prints its context.
- *Risk: disk growth.* A research run is a few KB. **Acceptable**, and it's one file per month.
- *Privacy:* local only and visible in Settings. **OK.**

## 2. Auto-ontology (short names)

**Idea.** The fact store only knows full names, so "Tell me about Ford" found nothing: the note is
"Ford Motor Company". Grow the alias table from the vault itself.

**Plan.** A sixth, lowest tier in `FactStore`: the first word of a multi-word company name
becomes an alias when no other company name starts with or contains that word, it's at least
3 letters, and it isn't a common word (general, american, united, the, …). Lowest tier means it can
never take a name another note already owns (see the tier-order story in `FactStore`'s docstring).

**Audit.**
- *Risk: hijacks.* For example "general" → General Motors would answer "general questions". **Fix:**
  a stopword list, plus a check that the word is unique across all company names. Tier 6 also
  loses every conflict.
- *Risk: changing answers that already worked.* **Check:** every alias that existed before must
  still map to the same company. This is tested by comparing the alias table before and after.
- `src/fact_lookup.py` isn't used by the healing run. **Safe.**

## 3. Read aloud

**Idea.** A speaker button on answers and in Documents' read mode.

**Plan.** The browser's built-in `speechSynthesis`: no download, works offline with the system
voices. It strips Markdown before speaking. Pressing the button again stops it.

**Audit.**
- *Risk: no voices on Linux.* Chromium on Linux may have none without speech-dispatcher.
  **Fix:** hide the button when `speechSynthesis.getVoices()` stays empty.
- *Speech-to-text* through the Web Speech API sends audio to Google in Chrome. **Rejected** on
  privacy grounds. That's what item 8 would solve offline.

## 4. Skills: a `/` menu

**Idea.** Type `/` in the chat box for ready-made prompts.

**Plan.** `skills/*.md` in the repo, each with frontmatter (`name`, `description`, `action`)
and a body template using `{input}`. `GET /api/skills` lists them. In the composer, `/` at the
start opens a filtered menu, and picking a skill fills in the template. Some skills are actions
instead of prompts: `/research` opens Research and `/doc` starts a new document.

**Audit.**
- *Risk: the 500M follows instructions poorly.* **Fix:** templates use the question shapes it was
  trained on ("Tell me about …", "Compare … and …", "Summarize this.") rather than elaborate
  instructions.
- *Risk: clashing with the REPL's own commands* (`/set`, `/gen`, `/ctx` …). A chat message that
  starts with `/` would be run as a command by `run_rag`. **Fix:** the server quotes any chat
  message that starts with `/`, the same way it already guards `exit`/`quit`.

## 5. Import into Documents

**Plan.** An Import button and drag-and-drop on the Documents list. `.md`/`.txt` go in as they
are, `.html` is converted to Markdown in the browser (headings, paragraphs, lists and links,
using the browser's own HTML parser), and `.csv`/`.tsv` becomes a Markdown table. Everything
else gets a clear "can't read this" toast.

**Audit.** No PDF: `pypdf` and friends aren't installed and downloads need your OK. **Noted** in
the toast. Max 2 MB.

## 6. Looped middle layers (Cycle 99)

**Idea.** Run the middle blocks more than once with shared weights, so the model gets more depth
for the same parameters.

**Plan.** `--loop-mid K` in `autoresearch/train.py`. Queue on the T2000, 2 seeds, 300 s each, on
top of the current best flags (`--canon --gated-attn`): loop 2, loop 3, and 4 layers with loop 2
(fewer parameters, the same compute as 6).

**Audit.** Same wall-clock budget, so looping trades tokens seen for depth. A tie is a real
result. Only the T2000 is used (the harness refuses the PRO 2000 while healing runs).

## 7. Ternary / 2-bit weights (plan only)

After healing: quantization-aware fine-tuning of the 500M first (absmean ternary weights with a
straight-through estimator, keeping embeddings and norms in bf16), then measure the quality drop
on cycle79's eval. Only if the 500M survives, try the 4B, targeting about 1.2 GB so it fits the
T2000's 4 GB. Needs the PRO 2000 for a few hours. It's not started tonight.

## 8. Offline speech-to-text (plan only)

sherpa-onnx with a small streaming model (about 40 to 70 MB) would give offline dictation. It needs a
`pip install` and a model download, so it waits for your OK.


---

# Round 2: context size and memory recall (2026-12-10)

Searched for memory and context-compression repos from 2026 and read the READMEs and abstracts of
SimpleMem, context-compress, recall, ReMe, mnemon, MORSE and the edge-RAG compression paper (2608.19535).
These are ideas only. No code was copied, and nothing new gets installed.

**Where Rion actually runs short.** The 500M has a 1,024-token window. After the answer (`max_new`) and
192 tokens of prompt, notes get half of what's left: about 300 to 400 tokens. `fit_context` fills that
with whole index chunks of up to 600 characters. Chunks overlap by 100 characters, so neighbouring chunks
repeat each other. Usually 2 or 3 chunks fit, and most of each one has nothing to do with the question.
Memory is per chat: `ConversationMemory` keeps 6 verbatim turns plus a one-line list of earlier topics,
and nothing carries over to a new chat. The biggest real fix for context size is still the 4B healing
at 4,096 tokens, which gives notes about 1,800 tokens. The ideas below help the 500M now, and the 4B
later.

**Not taken.**
- SimpleMem and recall's memory writing: both have a large LLM distill each conversation into facts. A
  500M would invent facts, and a "memory" that invents facts is worse than none.
- LLMLingua-2-style token pruning: it needs a model download, and it leaves broken half-sentences, which
  a small model reads badly.
- mnemon's importance decay: at a few hundred memories, quietly forgetting things you asked Rion to keep
  costs more than it saves.

## 9. Sentence-level context packing

**Idea (context-compress).** Don't truncate. Split the context into units, score them against the
question, drop near-duplicates, fill the budget greedily, and put the survivors back in their original
order. On its own synthetic benchmark this kept every fact at 48% fewer tokens, where plain truncation
kept 22%.

**Plan.**
1. `src/context_pack.py` (pure Python, no torch):
   - Split each retrieved chunk into sentences; tables and list items stay whole.
   - Score each sentence with BM25 against the question and the entity names, plus a bonus for the
     first sentence of a note (usually "X is a … founded in …").
   - Drop a sentence when its 3-gram Jaccard similarity to one already kept is above 0.7. This removes
     the chunk overlap.
   - Fill the token budget greedily, using real tokenizer counts.
   - Output: one block per note, sentences in their original order, notes ordered by best score.
2. `run_rag.py`: `fit_context(..., pack=True)` behind `--pack {chunks,sentences}`. The default stays
   `chunks` until Cycle 100 says otherwise. The per-entity budget (Cycle 89) runs first and is unchanged.
3. **Cycle 100, part A (CPU, no model):** the cycle 89 bank (312 questions) at the real budget. Measure
   the share of questions whose gold answer is in the packed context, and the tokens used, for `chunks`
   vs `sentences`, at budgets of 128, 256 and the actual one.
4. **Cycle 100, part B (500M, T2000):** answer accuracy on the cycle 77 bank, `chunks` vs `sentences`.
   Ship as the default only if A is no worse and B is no worse.

**Audit.**
- *Distribution shift:* the 500M was tuned on whole-paragraph contexts. Sentence-picked context reads
  differently and could hurt even when the answer is on screen, so part B is a hard gate rather than a
  nice-to-have.
- *Pronouns:* a kept sentence like "It was founded in 1903" loses its subject. The note-first-sentence
  bonus helps, and each note block starts with the note's title so "it" has an anchor.
- *Tool results* (`/ctx`) are left alone: they're already capped separately, and the user chose them.
- *Cost:* BM25 over about 20 sentences per turn is microseconds, so there's no latency risk.

## 10. Evidence ordering (folded into Cycle 100)

**Idea (MORSE).** Where evidence sits in the context changes what survives and what the model uses.
MORSE scores permutations with the model's likelihood. That costs several forward passes per question,
which is too much for the T2000.

**Plan.** The cheap version: in Cycle 100 part B, also compare best-first ordering with best-last
(nearest the question). One flag and no new code path.

**Audit.** It can only win or tie, and it costs one extra eval run. If neither order wins clearly, keep
best-first.

## 11. Long-term memory as dated notes

**Ideas.**
- *ReMe:* memory is plain Markdown in a folder, searched by the same BM25 and wikilink graph as
  everything else.
- *recall:* each fact carries the date it became true and its source. When a fact changes, the old one
  is closed rather than contradicted.
- *Night shift (recall, ReMe):* a periodic pass merges duplicates.

**Plan.**
1. A **"Remember"** action on any chat answer (and a `remember …` / `/remember` skill) writes a card to
   `rion_memory/memory/<slug>.md`. The card has frontmatter `subject`, `since` (today), `source` (chat
   id and turn) and `until` (empty), a one-line body, and a `[[wikilink]]` to the subject's note when
   one exists. You choose what's remembered, so Rion never invents its own memories.
2. **Superseding:** a new card with the same `subject` and the same first few words of the fact
   ("my sister lives in …") sets `until:` on the old card. Retrieval skips cards that have an `until`.
3. **Indexing:** add one file to the index instead of a full re-index (step 0 below). Recall then comes
   free through the normal retrieval, Cycle 89's per-entity budget and the PPR graph (Cycle 91). The
   wikilink connects the memory to the entity it's about.
4. **Viewing:** memories already show in Documents → Notes under a `memory` folder. Add a "Forget"
   button there, which sets `until`. Add a Settings toggle for "Use my memories in answers".
5. **Night shift (deterministic):** a daily job merges cards with the same subject whose text is 3-gram
   Jaccard > 0.8, keeping the newest. No LLM.

**Audit.**
- *Step 0 is a real unknown:* `run_vault_indexer.py` today re-embeds the whole vault (the web app's
  re-index can take many minutes). Before building, check whether the index can take an append
  (embedding plus metadata row, plus a graph edge). If it can't, memory waits for the next full
  re-index, which is acceptable but slower to feel.
- *GPU:* embedding one card is tiny, and it must run on the T2000 like the rest of the web app, never
  on the PRO 2000 while healing runs.
- *Privacy:* cards are plain files in your own vault. Nothing leaves the machine, and "Forget" is a
  soft delete you can see.
- *Wrong recall:* a memory competes with notes for the same 300 tokens. Cards are one line, so the cost
  is small, and per-entity budgeting keeps one memory from crowding out the note it's about.
- *Training data:* memory cards and their answers are excluded from trace export by default, since
  they're about you, not general knowledge.

## Order

9 first: it's CPU-measurable tonight, behind a flag, and fixes the waste in every answer. Then 10 inside
the same cycle. Then 11, starting with the step 0 check on the indexer.

## Round 2: what happened (built 2026-12-10, v0.12.0)

- **9:** built and shipped as the default after Cycle 100 (see TRAINING_LOG). The audit's distribution-shift
  worry was the right gate to set: part A alone looked like +6 points, the real answer gain is +2.6 to +3.5.
- **10:** best-last ordering lost (82.6%). Best-first stays.
- **11:** built as planned, with these changes:
  - Cards live in `Remembered/` with `type: remembered`, because the vault already used `type: memory` for
    Rion's identity notes.
  - Duplicates are caught when a card is written, so there's no nightly job.
  - Answer cards are keyed by their whole question: the first version keyed "Where is Toyota headquartered?"
    as "where is", which would have replaced every other "Where is…?" answer. A test caught it.
  - Not done: the `[[wikilink]]` from a card to its subject's note (rion_web has no fact store loaded to name it).
- **Step 0 (indexer):** a full re-index wasn't needed. The running model process embeds new cards itself and saves
  the index file.
- Seen while testing, not caused by this work: with no relevant note, the 500M answered "What is my test cat
  called?" with "Fluffy" instead of saying it doesn't know.
