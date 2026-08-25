---
type: reference
source: docs/plans/cycle61_gui_v2_spec.md
---

# Cycle 61 Spec — GUI v2: The Second-Brain Control Panel

**Status: SPEC (2026-06-14). Pre-registered before any code is run. Pure GUI/serving-layer
cycle — touches `src/gui/` and a new `cycles/cycle61_gui_server.py` only. No training,
no model weights, no `cycle60` gating work, no Blackwell pretrain touched.**

## Why this cycle exists

Cycle 32 (`cycle32_gui_server.py` + `src/gui/`) gave RION a working control panel:
[[Concept-C-Suite-Architecture|C-Suite]] Office, Pretrain Console, and a read-only Library Explorer over the
`rion_memory/` [[FAISS-Obsidian-Integration]] vault. It works, but the vault is treated as a passive file
browser. Meanwhile three mature open-source projects — `kepano/obsidian-skills`,
`breferrari/obsidian-mind`, and `eugeniughelbur/obsidian-second-brain` — have
converged on a set of patterns that make an [[FAISS-Obsidian-Integration]] vault *active*: a brain an agent
grounds itself in, edits, and links, rather than a folder it reads.

This cycle ports the **concepts** those projects do right into RION's GUI. It does
**not** vendor their code. They are CLI-agent skill bundles (markdown `SKILL.md`,
slash commands, hooks); RION's GUI is a vanilla JS SPA over a Python `http.server`.
We borrow the design, not the dependency.

The build is a copy-and-extend of cycle 32, kept on the same zero-framework stack
(vanilla JS, hand-rolled CSS, `SimpleHTTPRequestHandler`). Anything that would pull
in a frontend framework, a graph DB, or a build step is explicitly out of scope.

## Source patterns (what we're stealing, and from where)

| # | Pattern | Origin | One-line essence |
|---|---------|--------|------------------|
| P1 | Progressive disclosure | agentskills.io spec; second-brain; obsidian-mind templates | Every note carries a one-line `description`; show the summary, expand on demand |
| P2 | Session grounding | obsidian-mind (North Star + SessionStart hook) | Inject goals + vault map into every model turn; keep them visible |
| P3 | Visible, editable, owned memory | all three (Memories.md / Index.md as plain files) | The user can see, edit, and prune exactly what RION remembers |
| P4 | Backlinks / graph that compounds | all three (wikilinks + backlinks panel) | Surface `[[links]]` and reverse-links; navigate the graph |
| P5 | Named, discoverable commands | second-brain (44 commands + `/create-command`) | A command palette of reusable workflows, authored as vault files |
| P6 | Self-rewriting with review | second-brain (auto-synthesis, contradictions reconcile) | RION proposes edits to notes; user approves a diff before commit |
| P7 | Separation of AI-generated content | obsidian-mind (`thinking/`); James Bedford | RION's drafts live in a visually distinct scratch space, not in committed memory |

## Substrate (what already exists — do not rebuild)

- **Frontend:** `src/gui/index.html` (3 views: `#view-csuite`, `#view-pretrain`,
  `#view-library`), `src/gui/app.js` (1126 lines, vanilla, polling via `setInterval`),
  `src/gui/style.css` (glassmorphism, CSS custom props in `:root`).
- **Backend:** `cycles/cycle32_gui_server.py` — `CSuiteDashboardHandler(SimpleHTTPRequestHandler)`.
  Existing endpoints (reuse, do not duplicate):
  - GET `/api/board`, `/api/employees`, `/api/code`
  - GET `/api/pretrain/{status,history,logs,checkpoints}`
  - GET `/api/vault/files`, `/api/vault/file`, `/api/vault/search`
  - POST `/api/generate` ([[Concept-Retrieval-Augmented-Generation|RAG]] chat), `/api/run` ([[Concept-C-Suite-Architecture|C-Suite]]), `/api/pretrain/{toggle,action}`
- **Vault:** `rion_memory/` — numbered folders `00-Core` … `10-Timelines`, `Templates/`,
  `rion_persona.md`. Frontmatter today: `type, importance, confidence, created, updated,
  source, status`. **No `description` field yet.** Wikilinks already used heavily:
  28 of 37 notes contain `[[links]]` (e.g. `[[Rion-125M-Training]]` x14). Backlinks are
  computable from existing content — no migration needed for P4.
- **Retrieval:** `run_vault_indexer.py` (sentence-transformers + [[FAISS-Obsidian-Integration]]), `search_vault.py`,
  `run_rag.py` already power `/api/generate` and `/api/vault/search`.

## Assumptions (flag if wrong before Phase 1)

1. GUI v2 ships as a **new** `cycles/cycle61_gui_server.py` copied from cycle 32, serving
   the **same** `src/gui/` files (extended in place). Cycle 32 stays runnable as a fallback.
2. We are porting **patterns**, not loading `SKILL.md` files into RION's runtime. RION's
   chat backend (`run_rag.py`) is not an Agent-Skills host. (Open question OQ-1 below if
   you want to change this.)
3. No new heavyweight deps. Graph is parsed in-memory from `[[wikilinks]]`; rendered with
   inline SVG/canvas (same approach as the existing pretrain loss chart). No d3/cytoscape
   unless Phase 4 proves it necessary.
4. Vault writes are git-tracked; "owned, reversible" = the user can `git diff`/revert.
   Server never deletes a note without an explicit POST from the UI.

## Scope ranking (impact per effort)

Phase 1 is the MVP and delivers the three highest-value patterns (P1, P3, P6) plus the
grounding (P2) that makes them cohere. Phases 2–4 are independently shippable.

---

## Phase 1 — Grounding + Visible Memory + Description layer (MVP)  [SHIPPED 2026-06-14]

Delivers P1, P2, P3. This is the cycle's core; the rest is gravy. Built:
`cycle61_gui_server.py` (GET `/api/grounding`, POST `/api/vault/file`, description in
`/api/vault/files`), `scripts/add_descriptions.py` (27 notes migrated), grounding strip +
editable Library viewer. Tests: `cycles/test_cycle61_endpoints.py` 16/16.

### 1a. Description frontmatter (P1)
- One-off migration script `scripts/add_descriptions.py` (new): for each
  `rion_memory/**/*.md` lacking `description:`, generate a ≤120-char summary (first
  non-heading sentence, or RION-generated via the existing model) and insert into
  frontmatter. Idempotent; skips notes that already have one.
- Add `description` to `rion_memory/Templates/*.md` so new notes inherit the field.
- **Verify:** `grep -rL "^description:" rion_memory --include=*.md` returns only
  intentional exclusions; re-running the script changes 0 files.

### 1b. Grounding endpoint + panel (P2)
- New GET `/api/grounding` in the server: returns `{north_star, core_notes[], file_map}`
  where `north_star` = `rion_memory/00-Core/Purpose.md` + `Principles.md` summaries,
  `core_notes` = `00-Core/*` (title + description only), `file_map` = vault tree
  (path + description, no bodies — progressive disclosure).
- Frontend: a collapsible "What [[Rion]] knows right now" strip pinned above the [[Concept-C-Suite-Architecture|C-Suite]]
  dashboard. Collapsed by default; remembers state in `localStorage`.
- Backend: `/api/generate` ([[Concept-Retrieval-Augmented-Generation|RAG]] chat) prepends the grounding summary block to the
  system context on every turn. (This is the SessionStart-hook idea, applied per-request
  since the GUI is stateless.)
- **Verify:** chat answers reflect Purpose/Principles without the user pasting them;
  panel renders Core notes with descriptions, not full bodies.

### 1c. Editable memory (P3)
- New POST `/api/vault/file` (write): body `{path, content}`. Path-sandboxed to
  `rion_memory/` (reject `..`, absolute paths, symlinks). Writes atomically (temp + rename).
- Library Explorer viewer gains an **Edit / Save** toggle on the existing
  `#library-file-content` pane (currently read-only `<pre>`). Save posts to the new endpoint.
- New "Memory" sub-filter in the Library tree: render notes as cards showing
  `importance`, `confidence`, `status` badges (already in frontmatter) so the user can
  scan and prune.
- **Verify:** edit a note in the GUI → file on disk changes → `git diff` shows exactly
  that edit, nothing else. Path-traversal attempts (`../run.py`) are rejected with 400.

**Phase 1 success criteria:** All three verifies pass; cycle 32 still launches unchanged;
no new pip deps; `app.js` stays framework-free.

---

## Phase 2 — Backlinks + Graph (P4)  [SHIPPED 2026-06-14]

Built: `build_graph()` + GET `/api/vault/graph` (37 nodes, 115 edges from existing wikilinks);
Library viewer Note/Graph tabs; circular SVG graph (degree-sized nodes, click → open note);
linked-mentions panel (forward links + backlinks, unresolved links flagged). Tests:
`cycles/test_cycle61_graph.py` 11/11. Title-only link resolution (OQ-3) — unique titles today.


- New GET `/api/vault/graph`: parse `[[wikilinks]]` across the vault → `{nodes[], edges[]}`
  (node = note path/title/description; edge = source→target). Also returns per-note
  `backlinks[]` (reverse index). Pure Python, in-memory, no DB.
- Library viewer: a "Linked mentions" section under each note (forward links + backlinks),
  each a click-through. Reuse existing `openVaultFile(path)`.
- New "Graph" tab in the Library view: inline SVG force-ish layout (same rendering family
  as `drawPretrainChart`). Click a node → opens the note. Keep it small; this is
  navigation, not a research-grade graph.
- Resolve link targets by note title (matches how the vault writes `[[Capabilities]]`,
  not full paths) — build a title→path map.
- **Verify:** backlinks panel on `Capabilities.md` lists the ~9 notes that link to it;
  clicking a graph node opens the right file; unresolved links are shown but flagged.

---

## Phase 3 — Command palette + authored commands (P5)  [SHIPPED 2026-06-14]

Built: `13-Commands/` (4 seed commands), GET `/api/commands` + POST `/api/commands/create`;
Ctrl-K palette with filter, run (dispatches client-side to existing `/api/run` / `/api/generate`),
and a + New command form. Names slugified (escape-safe). Tests: `cycles/test_cycle61_commands.py` 12/12.


- New vault folder `rion_memory/13-Commands/` (`11-References/`, `12-Archives/` already exist; or use `Commands/`); each command is a markdown
  file with frontmatter `{name, description, trigger, body}` — the progressive-disclosure
  pattern again.
- New GET `/api/commands` (list, description-first) and POST `/api/commands/run`
  (executes a named command = dispatches to existing `/api/run` or `/api/generate` with the
  command's body as the prompt template).
- Frontend: Ctrl/Cmd-K command palette overlay; fuzzy-filter by name/description; Enter runs.
  Seed with wrappers for actions that already exist (factor task, vault search, summarize
  open note, start/pause pretrain).
- A guided "New Command" form (the `/create-command` interview idea) that writes a new
  command file to the vault.
- **Verify:** palette opens with Ctrl-K, lists seeded commands; running "summarize this
  note" produces output; a command created via the form appears on next palette open.

---

## Phase 4 — Synthesis-with-review + Thinking pane (P6, P7)  [SHIPPED 2026-06-14]

Built: P6 — POST `/api/vault/propose` returns a unified diff (no write); Library editor gains a
🔍 Diff button → review modal → Approve & Save (reuses the secure POST `/api/vault/file`).
The "RION drafts the edit" half is intentionally deferred until the 500M model (the 125M can't
synthesize useful edits); the diff/approve mechanism is model-agnostic and ready to receive
model-proposed content later. P7 — `_thinking/` scratch folder excluded from files/search/graph/
grounding; a 🧠 Thinking tab surfaces it distinctly. Tests: `cycles/test_cycle61_phase4.py` 14/14.


- **P6 (review):** New POST `/api/vault/propose` → RION drafts an edit to a note (e.g.
  fold a new fact into an existing note instead of appending) and returns a unified diff
  **without writing**. New POST `/api/vault/commit` applies an approved diff. Frontend:
  a diff viewer with Approve / Reject. This is auto-synthesis, gated by human approval —
  the safe version of "the vault rewrites itself."
- **P7 (separation):** RION's drafts/reasoning render in a visually distinct "Thinking"
  pane (tie to existing `scratch/` dir or a new `rion_memory/_thinking/` excluded from the
  [[Concept-Retrieval-Augmented-Generation|RAG]] index). Committed memory and AI scratch are never visually conflated.
- **Verify:** a proposed synthesis shows a correct diff and does NOT alter disk until
  Approve; rejected proposals leave the note untouched; thinking-pane content is excluded
  from `/api/vault/search` and the [[FAISS-Obsidian-Integration]] index.

---

## Phase 5 — Vault Deep Research tab (P8, added 2026-06-14)  [SHIPPED 2026-06-14]

Beyond the original 7 patterns. A "Deep Research" sidebar view that runs multi-pass
retrieval over the existing [[FAISS-Obsidian-Integration]] vault index: POST `/api/research` expands the question
into sub-queries (deterministic, model-light), retrieves top-k per sub-query via
`src.retrieval_gate.retrieve`, dedupes/ranks, and assembles a cited markdown briefing
(passages grouped by source note, each as a `[[wikilink]]` so reports join the graph).
Returns a `suggested_path` under `14-Research/`; Save writes it via the secure
`/api/vault/file`. Live retrieval needs torch+[[FAISS-Obsidian-Integration]]+MiniLM on the GPU box (untestable in
sandbox, like chat) — so retrieval is isolated in `_research_retrieve` and tests monkeypatch
it. Tests: `cycles/test_cycle61_research.py` 14/14 (incl. report assembly, save round-trip,
and graph-backlink integration). **Web deep research deferred** (needs a web-search provider
+ a strong synthesis model; 125M/500M too weak) — `_research_retrieve` is the seam to add it.

## Out of scope (do not build this cycle)

- Loading/executing `kepano/obsidian-skills` `SKILL.md` files inside RION's runtime
  (that's OQ-1, a separate cycle if pursued).
- Any frontend framework, bundler, or TypeScript. Stay vanilla to match cycle 32.
- A real graph database or external graph lib (unless Phase 4 demonstrably needs it).
- Scheduled background "agents" and multi-persona presets — noted as future P8/P9, not
  this cycle. (Role presets partly exist already as the [[Concept-C-Suite-Architecture|C-Suite]] desks.)
- Auto-deleting or auto-rewriting notes without explicit UI approval.

## Open questions (decide before the relevant phase)

- **OQ-1 (before any future skill work):** Do we ever want RION's agent backend to
  actually consume Agent-Skills-format `SKILL.md` files (real interop with the three
  repos), or is borrowing the patterns sufficient? Phase 1–4 assume "borrow only."
- **OQ-2 (before Phase 1):** New cycle file `cycle61_gui_server.py`, or version cycle 32
  in place? Spec assumes new file, shared `src/gui/`.
- **OQ-3 (before Phase 2):** Wikilink resolution by title only, or support folder-scoped
  duplicates? Spec assumes unique titles (true today).

## Verification harness (whole cycle)

- Cycle 32 must still boot and serve after all changes (regression check).
- No new entries in `pip freeze` diff.
- Every new GET endpoint returns valid JSON for an empty/edge vault.
- Every new POST endpoint rejects path traversal and oversized bodies.
- Manual: run through each phase's "Verify" line; screenshot each new panel.
- Suggested: a small `cycles/test_cycle61_endpoints.py` hitting each new route against a
  temp vault fixture.

## File-change map (planned)

- `cycles/cycle61_gui_server.py` — NEW (copy of cycle 32 + new routes)
- `src/gui/index.html` — EDIT (grounding strip, edit toggle, graph tab, palette overlay, diff viewer, thinking pane)
- `src/gui/app.js` — EDIT (fetchers + renderers for new endpoints; Ctrl-K handler)
- `src/gui/style.css` — EDIT (reuse existing custom props; new component classes only)
- `scripts/add_descriptions.py` — NEW (one-off P1 migration)
- `rion_memory/Templates/*.md` — EDIT (add `description` field)
- `rion_memory/13-Commands/` — NEW (Phase 3)
- `cycles/test_cycle61_endpoints.py` — NEW (verification)
