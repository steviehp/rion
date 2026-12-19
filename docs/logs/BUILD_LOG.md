# Rion build log

Every change to Rion gets a version number and an entry here, newest first.
The current version is in [`VERSION`](../../VERSION). The web app shows it under Settings → About.

**How versions go up** (`MAJOR.MINOR.PATCH`, still 0.x while Rion is pre-release):
- **MINOR** (0.16.4 → 0.17.0): a new feature or new ability.
- **PATCH** (0.17.0 → 0.17.1): a bug fix, a test fix or a small tweak.
- **MAJOR** (0.x → 1.0.0): the first release you'd hand to someone else; only when Steve says so.
- History: up to 0.16.0 features got a minor bump; 0.16.1–0.16.4 were patch-only (features included); from 0.16.4 on it's minor for features, patch for fixes again.

**To bump:** `python scripts/bump_version.py minor "New feature"` or `... patch "Fix X"` (major needs `--release`). It updates `VERSION` and
`frontend/package.json`, and adds a dated entry to the top of this file. Then fill in the bullets.
Training and research results still go in [`TRAINING_LOG.md`](TRAINING_LOG.md). This file only lists what changed in the build.

<!-- entries below; newest first; keep the "## vX.Y.Z (YYYY-MM-DD): title" heading format (the web app parses it) -->

## v0.33.1 (2026-12-19): 8K scorer, GGUF theta/ctx flags
- `cycles/cycle110_eval.py`: scores with `answer_losses()`, which runs the layers itself, drops each layer's key/value copy and runs the output head in chunks over the scored tokens only. Same numbers as `model(x)`; the 4B now fits at 8K on 16 GB.
- `src/export_gguf.py`: new `--ctx` and `--rope-theta` flags, for checkpoints that save no config (Stage 1 needs `--ctx 8192 --rope-theta 40000`).

## v0.33.0 (2026-12-16): Relative retrieval cutoff (Cycle 111)
- Note retrieval now also drops chunks more than 0.10 below the question's best match (`--rel-margin`, default 0.10; 0 turns it off). The fixed 0.30 cutoff stays as a floor, so this only ever removes chunks. Questions naming two or more companies keep their old path (one note per company). See Cycle 111.
- `cycles/cycle111_score_norm.py`: tests retrieval cutoffs (fixed, relative to the best match, z-score) on the company, note and numbered-note question banks, a new bank of questions about companies not in the vault, and the vault-then-web gate.

## v0.32.0 (2026-12-14): Aligned windows, Liger fused loss, real 8K training, Cycle 110 eval
- `cycles/aligned_windows.py`: packs whole documents into fixed rows of ctx+1 tokens (best fit, PAD 3 at row ends, pad targets ignored by the loss). `aligned_batch` trains on whole rows. Tests in `tests/test_aligned_windows.py`.
- `cycles/liger_patch.py`: Liger fused kernels (RMSNorm, SwiGLU, fused linear + cross-entropy) patched in at runtime. The fused loss runs outside torch.compile. A self-check compares the gradients against fp32.
- `cycles/long_ctx_train.py` now loads the trainer as a module and adds `--aligned`, `--liger PARTS` and `--fresh` (weights only, step 0, so the LR schedule starts over). The trainer file is still untouched.
- `cycles/stage1_build_mix.py`: `--far-max` and `--far-k`, so far-back notes can reach 8K for an 8K run (`data/stage1_mix8k`).
- `cycles/cycle110_eval.py`: loss on the last answer of each held-out document read whole, per source. Results go to `data/cycle110/eval.jsonl`.

## v0.31.0 (2026-12-14): Stage 1 mix builder
- New `cycles/stage1_build_mix.py`: builds the Stage 1 training set for the 4B in `data/stage1_mix/`. It's 300M tokens:
  - 50% knowledge, in Cycle 105's recommended mix;
  - 35% conversation: UltraChat 200k, SmolTalk without its tool-calling and code parts, and English OASST2, in Rion's chat format;
  - 15% Rion's answer-from-notes set, plus far-back copies where the right note sits among 4–10 others.

  It also writes held-out val files per source.
- Downloaded SmolTalk, UltraChat 200k and OASST2 (pinned revisions) into `data/raw/`, which is now git-ignored.
- 13 new tests in `tests/test_stage1_mix.py`.

## v0.30.0 (2026-12-14): Long-context tools: trainer wrapper and needle test
- New `cycles/long_ctx_train.py`: runs `cycles/pretrain_500m.py` at any context length and RoPE base (`--ctx 8192 --rope-theta 40000 -- <trainer args>`) without editing the trainer or the model file.
- New `cycles/cycle109_needle.py`: a needle-recall test for any GGUF through llama-server, at set fill lengths and depths, with any llama.cpp RoPE flags. Results go to `data/cycle109/needle.jsonl`.
- Cycle 109 (training log): YaRN 8K is the setting to serve the 4B with.

## v0.29.3 (2026-12-14): Decode benchmark: 4B model option
- `cycles/cycle93_fast_decode.py` takes `--model 500m|4b`, and records the model and checkpoint in its JSON. It used to always build the 500M.
- The post-heal autopilot's speed-test step now benchmarks the winning 4B checkpoint. Last night it measured the 500M by mistake.

## v0.29.2 (2026-12-13): Review fixes; Cycle 108 harness switches
- Cycle 108 tooling (shipped in v0.29.1's commit without its own entry): `autoresearch/train.py` gained six architecture switches (`--diff-attn`, `--ngpt`, `--hc N`, `--engram`, `--titans`, `--blt`) and `--device cpu` for smoke tests; all off = the old baseline. New scripts `cycles/cycle108_kvtc.py`, `cycle108_search_headroom.py`, `cycle108_kv_knowledge.py`.
- The byte-level arm (`--blt`) now reports `bytes` separately, and `tokens` / `tok_s` as token-equivalents (bytes ÷ the validation text's bytes per token), so its speed compares with the token arms. It used to report bytes as tokens, about 4.6× too high.
- "How old is X?" gives a company's age only when X is the company's own name. "How old is ChatGPT?", "the CEO of Ford?" and "the Ford Mustang?" used to get the maker's founding age; now they go to the notes.
- `grep` stops walking folders once it has counted 10,000 matches. Before, only the current folder stopped.
- The repeat-call check trims only the ends of a tool's input. `grep a  b` and `grep a b` are different calls again.
- Lessons no longer fails on a usage line whose prompt `ctx` isn't a positive number.
- 4 new tests (written first). 215 tests pass.

## v0.29.1 (2026-12-13): Fact store: 'when did X start' wording
- The fact store answers founding years asked with other verbs: "In what year did X start?", "When did X begin?", "When was X established / incorporated?", "When did X get started?". Cycle 108 found it declined all 20 such questions (it was right on every one it did answer). Now 60/60 on that set.
- Only when the whole subject is one company's name, so "When did the Ford strike start?" and "When did Ford start making the Model T?" still go to the notes.
- "Where did X start?" now declines, like "Where was X founded?" already did: it asks for a founding place, and answering with today's headquarters would be the wrong fact.
- 3 new tests in `tests/test_tools_harness.py` (written first). 211 tests pass; routing scorecard still 48/48.

## v0.29.0 (2026-12-13): Repeat tool calls handled by kind, prompt log
- A repeated tool call is handled by what kind of tool it is. Before, any repeat with the same input inside one answer silently got the first result back. That was wrong for the clock (`now` returned the old time) and for MCP tools that do something ("add milk to the list" twice only added it once, and the model was told it worked). Now:
  - Tools that only read (calc, read, grep, find, ls, wc, MCP tools whose server marks them read-only) still reuse the first result, and now add `error="REPEAT: same call as before; use this result or try something else"` so the model moves on.
  - Everything else (the clock, MCP tools that write, the generic `mcp` caller) runs every time, up to 3 identical calls in a row. A 4th gets `REPEAT_BLOCKED` without running. A different call in between resets the count. The 8-call and 15-second limits per answer still apply.
  - A call that failed (timeout, tool error) is no longer reused, so a retry really runs again. Extra spaces in the input don't make a call new.
  - `ToolSpec` has a new `pure` field (default True). `tool_shell` sets it False for `now`; `tool_mcp_bridge` takes it from the server's read-only flag.
- Per-turn prompt log. After each answer the model writes, run_rag prints `[prompt] tokens= prefill_ms= ctx= dropped= tool_calls= tool_ms=`: how long the prompt was, how long reading it took (GPU-synced), the context size, how many older chat turns were dropped to fit, and the tools' count and time. The web app keeps it in the usage log under `prompt` (with `fill`, the share of the context used). Calc, fact and date answers have none. Settings → Data → Lessons shows the typical prompt size and read time, the fullest context and how many answers dropped turns, with a tip when 30% or more did. This is the baseline gem #41 (cache reuse, compaction) gets measured against.
- 11 new tests in `tests/test_tools_harness.py` (written first). 208 tests pass.

## v0.28.0 (2026-12-13): Dates from the clock, tools that say when they cut
- New `src/date_tool.py`: date and time questions are answered from the clock, like calc and the fact tool, before the model is asked. Before this, "what's the date today?" went to web search and "what day is it?", "how many days until Christmas?" or "how old is Ford?" went to the notes, so the 500M guessed. Handles today, the time, year and month, the weekday of a date ("what day is January 1 2027?"), days until, since and between two dates (holidays like Christmas, New Year's and Halloween included), "how many years ago was 1903?", and "how old is <company>?" from the company note's founding year. Anything else ("what day did WW2 end?", "how many days until the launch?") goes on as before. Shows as a fact answer (field: date) in the chat.
- Tools say when they cut something off, and how to get the rest. `read` used to stop at 200 lines without a word; now it ends with "[lines 1-200 of 500; next: file.md:201-400]". `grep`, `find` and `ls` give the total ("[first 50 of 240 matches; narrow it with ford::<file pattern>]"), and grep stops counting at 10,000. A tool result cut by the dispatcher says "showing 4000 of 9500 characters". A backwards line range (`read file.md:9-3`) is refused.
- From a list of local-harness tool ideas (output caps with a pointer to the rest, date arithmetic, get_datetime). The others are either already in Rion (line-ranged reads, grep/glob, calc sandbox, web search, no tool schemas in the prompt, memory cards for facts) or need a model trained to call them (ask_user, todo scratchpad, state_patch); file editing and shell exec stay deferred on purpose.
- `tests/test_tools_harness.py`: 15 tests (written first). 197 tests pass.

## v0.27.2 (2026-12-13): Bug pass, round two
- About Rion: "what do you know about Ferrari?", "how do you work out compound interest" and "what can you do with Python" were treated as questions about Rion and skipped the notes. "What do you know?", "how do you work?" and "what can you do?" on their own still are.
- Deep research: one long web snippet no longer wipes out the rest of a part's evidence (it's skipped, and if nothing fits the first is cut at a word). Web and Wikipedia titles with brackets and URLs with brackets or spaces ("Ford_(company)") no longer break the report's links.
- Memory cards: a card you edit by hand (Obsidian or Notes) is re-indexed with its new text instead of being searched by its old one.
- Dreams: a note of your own saved in `rion_memory/Dreams/` is never deleted by the dream pass and is not indexed as a dream card.
- Time questions: "who was CEO after 2015?" asks about 2016 (only "before 2015" was handled).
- Lessons: answers rated down count only within the same window as the chats (not all time). A chat you leave or stop mid-answer is now logged as "stopped" instead of not at all.
- Settings: NaN or Infinity (which JSON parsing accepts) is refused for live model settings and research numbers, and a document edit's `temp`/`max_new` are checked before they reach the sampler. A research switch sent as the text "false" is off, not on.
- Answers stopped mid-thought no longer save the half-written `<thinking>` text as the answer (usage log, rated answers).
- A broken PDF gives "couldn't read this PDF" instead of a server error; a web cache file in an old or broken shape is ignored instead of crashing the search.
- `tests/test_gem_edges.py`: 11 more tests. 182 tests pass.

## v0.27.1 (2026-12-13): Bug pass over the built gems
- Memory cards (gem #27): "I like jazz" no longer replaces "I like pizza". For verbs you can have many of (like, love, have, own, use, want, need...) and a bare "I am ...", the card's key now also takes the thing ("i like pizza", "i am vegetarian"). "I live in ..." and "I am 31 years old" still replace the old card. Cards saved with Windows line endings keep their status, so a forgotten card can't come back.
- Dream cards (gem #20): "Tbilisi, Georgia" is the country, not the US state; the state's card is now "Companies headquartered in Georgia, USA". "Trinidad and Tobago" is no longer split in two ("and" only splits two full places). A place name with no Latin letters gets its own card file instead of a shared one.
- Ask the cloud (gem #33): the API key is no longer forwarded if the provider redirects; a key echoed back in an error is hidden; an empty (null) reply is an error, not "None"; only the first line of the key file is used; a cloud fallback that isn't set up answers 409 before anything is sent.
- Usage log (gem #31): bookkeeping can no longer break a chat turn (any error saving or reading an event is caught and printed). Lessons now spots names with accented capitals ("École", "Škoda") and says "typically", not "on average", for a median.
- Morning summary: the dreams line no longer quotes a note ("a note says Porsche was founded in ...") over ntfy, counts only. No topic file or no internet prints a clear message and keeps the last state for the ETA instead of crashing.
- Chat: "Ask the cloud" only shows under a reply to a plain question (not a tool or file question, whose question alone would go out without the file); regenerate doesn't show on a cloud reply.
- `tests/test_gem_edges.py`: 14 new tests for these. 172 tests pass.

## v0.27.0 (2026-12-13): Lessons from past chats, ask the cloud when stuck
- Gem #31, lessons from past chats: a new usage log (`src/usage_log.py`) notes how each chat, file and tool turn went (where the answer came from, refused or not, tools called, retries, time) in `data/usage/` (git-ignored, local only). `src/lessons.py` turns it into tips: topics your notes keep missing (with a "write a note about X" nudge), tools Rion never calls, web retries that rarely help, thinking-mode retries, the slowest kind of answer, answers rated down. It only reports; it changes nothing by itself and adds nothing to the model's prompt.
- Settings → Data: a "Keep a usage log" switch (on) and a "Lessons from past chats" card. New route `GET /api/lessons`. The morning summary gets a counts-only Lessons line (no topics or question text go through ntfy).
- Gem #33 part two, ask the cloud when stuck (`src/cloud_llm.py`): off by default. Settings → Answers takes an OpenAI-compatible URL and model (OpenRouter, OpenAI, Groq, or Ollama on your own machines). When Rion can't answer, an "Ask the cloud" button appears under the reply; only the question is sent, never notes or chat history, and the reply is marked "From <model> (cloud)". The API key is read from `~/.config/rion/cloud_key` or `RION_CLOUD_KEY` and never passes through the page or the settings file. Plain http is refused except to your own machines (localhost, LAN, Tailscale).
- Gem #23 (GGUF export) was already built and tested in Cycle 94; the plan now marks it done.
- `tests/test_lessons_cloud.py`: 28 tests (routes and outcomes, broken log lines, topic extraction, every tip, URL and key rules, error messages never show the key, the new web routes). 158 tests pass.

## v0.26.2 (2026-12-12): Personal info out of the repo
- Removed an email address from `rion_memory/01-People/Steve.md` and from the old FAISS index metadata (`data/rion_index_meta.json`).
- `cycles/cycle37_asymmetric_ddp.py`: the LAN IP is gone; the DDP host now comes from `RION_DDP_HOST` (default 127.0.0.1).
- A Windows username in a plan doc and a home path in `HANDOFF.md` are replaced with placeholders.
- `.gitignore`: `rion_memory/Remembered/` (memory cards hold personal facts) is now ignored. None were tracked.
- Checked: no ntfy topic, keys or tokens in the repo or its history.

## v0.26.1 (2026-12-12): Security pass: model tool calls, checkpoint choice, framing, SearXNG port
- Audit of the web server, the model's tools, file handling, outbound requests, the front end and the repo. Fixed:
- **Model MCP calls (most serious):** the model could call any connected MCP tool mid-answer, and its context holds untrusted text (web results, PDFs, imported notes) that could talk it into a write or delete. Now it may only call tools the server marks read-only (MCP `readOnlyHint`). A server can opt in with `"model_tools": "all"` or out with `"none"` in `~/.config/rion/mcp.json`. The web server enforces this itself, not just the bridge. Calls you make from the MCP panel are unchanged. No MCP servers are configured right now, so nothing changes today.
- **Checkpoint choice:** `/api/model` and the saved settings accepted any existing file as the checkpoint, including paths outside the repo, and a `.pt` is a pickle, so loading one runs code. Only the default or a model listed from `checkpoints/` is accepted now. The GPU choice must be CPU, 0 or 1.
- **Framing:** every response now says `X-Frame-Options: DENY`, `frame-ancestors 'none'`, `nosniff` and `no-referrer`, so another site can't load the app in a hidden frame and trick clicks in the MCP panel.
- **SearXNG compose file** published port 8080 on every network interface with the bot limiter off, and Docker's published ports skip the firewall. It now binds `127.0.0.1:8892`, matching what Rion expects. Your running container was already local-only. The README's port and variable name are corrected too.
- **Small ones:** the internal token is compared in constant time; a wrongly typed request field (e.g. `"rate": [1]`) gets a clean error instead of a dropped connection.
- Checked and fine: Host/Origin/JSON-only guard, static files, doc/note/memory paths, the shell tool's jail, the calculator's power guard, web links (http/https only), markdown rendering (no raw HTML, `javascript:` links stripped), outbound requests (SearXNG and Wikipedia only), no secrets in git, `mcp.json` saved as 0600.
- Left as is, by design: anyone on your tailnet can use the whole app, MCP panel included, when Tailscale serve is on.
- 8 new tests in `tests/test_security.py`, including a live-server test that a write tool is refused for the model.

## v0.26.0 (2026-12-12): Folders: frontend/ and backend/ at the top level
- The web app's front end moved from `src/webui/` to a top-level `frontend/` folder.
- The programs you run moved from the repo root to `backend/`: `rion_web.py` (web server), `run_rag.py` (chat engine), `run_vault_indexer.py`, `search_vault.py` and `run_serving.py`. Start them from the repo root, e.g. `python backend/rion_web.py`. Both servers now switch to the repo root on start, so data paths work from anywhere.
- `src/` stays where it is: it's the shared model and retrieval library, and the running mix-sweep jobs import it.
- `run.py`, `get_best.py` and the two Cycle 60 pause/resume PowerShell scripts moved into `scripts/`.
- Paths updated in: the cycles and tests that import `run_rag` (now `backend.run_rag`), `bump_version.py`, `scorecard.py`, the pre-commit hook, `README.md`, `CLAUDE.md` and the Windows setup guide (`docs/plans/HANDOFF.md`).
- **Windows side:** `git pull` moves only tracked files, so `src\webui\node_modules` and `src\webui\dist` stay behind. Run `cd frontend; npm install; npm run build` once (then delete the leftover `src\webui` folder), and start the app with `python backend\rion_web.py`.

## v0.25.1 (2026-12-12): Dreams no longer flags a year that belongs to another company
- Dreams' "things that don't add up" report wrongly flagged a plan note for saying Porsche was founded in 1947. The sentence names several companies, and 1947 was Ferrari's year.
- The checker now skips a year when another company is named between the company and the year, or right after the year in brackets ("founded in 1947 (Ferrari)"). It then checks the nearer company instead.
- New test in `tests/test_dreams.py`. On the real vault the report now says "Nothing found"; the 17 dream cards are unchanged.

## v0.25.0 (2026-12-11): Morning summary to the phone at 08:30 (gem #33)
- New `scripts/morning_digest.py`: one short ntfy message each morning, built from files only (no note text or questions in it):
  - the 4B heal: step, val, best, and an ETA from the step rate since the last digest; "NOT RUNNING" if the unit stopped;
  - the post-heal autopilot's last line, once healing is over;
  - Cycle 105/106 runs and the current phase, plus any code verdicts so far;
  - yesterday's new memory cards and logged or rated answers;
  - the dream pass's card count and the first thing that doesn't add up.
  `--send` pushes it; without it the summary only prints.
- New user units `~/.config/systemd/user/rion-morning.{service,timer}`: daily at 08:30, `Persistent=true` (a missed one goes out at the next boot). To turn it off: `systemctl --user disable --now rion-morning.timer`. The first summary was sent on Dec 11 at 22:47 as a test.
- Not built: the "ask a cloud model when stuck" half of #33. It would send questions off the machine and needs a provider and your OK.
- Tests: `tests/test_morning_digest.py` (2).

## v0.24.0 (2026-12-11): Rion dreams while idle: many-note answers as cards (gem #20)
- New `src/dreams.py`: a dream pass that works out answers spread over many notes and writes each as a short card in `rion_memory/Dreams/` (`type: dreamed`). Cards: oldest/newest by group (all companies, car makers, AI, chips, finance, tech), companies by country and US state (3–30 companies), people who founded more than one company, and companies by owner. No model is used: every card comes from company frontmatter, with the answer line first so the context budget can't cut it. Cards are rewritten only when they change, and removed when their answer no longer exists. Run it by hand with `python -m src.dreams`.
- It also reports things that don't add up in `data/dreams_report.md`: a note that gives a company a different founding year than the company's own note. First finding: `11-References/plans/context_contamination_mitigation.md` says Porsche was founded in 1947, while Porsche.md says 1931. Reported only, never edited.
- `rion_web.py`: a background dreamer runs after 10 quiet minutes whenever a company note changed, then has the model re-read memory. `--no-dreams` turns it off.
- `run_rag.py`: `sync_cards` indexes dream cards (a changed card is dropped and re-added). Search only uses dream cards for ranking, list, place and count questions (`dreams.asks_many`). Without that rule, "Who founded the maker of the PCs?" lost HP's note to the founders card.
- `src/fact_lookup.py`: "Which car company is the oldest?" was answered as "Porsche was founded in 1931". "car" is a Porsche alias (Porsche.md links [[Car]]) and "oldest" read as a founding question. A group ranking that names one company now goes to search. 796 fact-table answers are unchanged.
- Measured: 10 many-note questions 6/10 → 10/10 with the answer in the top 3 (the earlier hits were partial, e.g. 3 of the 6 German companies). Cycle 103 checks unchanged with dreams on: company 99.4%, gate 32/32, Decision/Lesson 10/10. All 17 dream cards are found by their own title. Live: "Which car company is the oldest?" → "The oldest car company is Renault." Limit: for "Who founded more than one company?" the right card came first, but the 500M answered "The Coca-Cola Company".
- `.gitignore`: generated files stay local (`rion_memory/Dreams/`, `data/dreams_*`, `data/mix_domains/`).
- Tests: `tests/test_dreams.py` (7).

## v0.23.0 (2026-12-11): Vault glossary: other names find the note (gem #30)
- New `src/glossary.py`: a list of other names for vault notes. Sources: a hand-written `rion_memory/00-Core/Glossary.md` (`- **Note title**: alias, alias`; optional, not created), `aliases:` frontmatter, short forms in headings ("Concept: Supervised Fine-Tuning (SFT)"), `[[Note|shown]]` links used at least twice, and initials of 3–5 word titles that the vault itself writes. Names shared by two notes are dropped. Short forms (SFT, RAG, LoRA, RoPE, CoT, MoE) match only as written, so "rag doll", "jump rope" and "a cot" don't count. Subtitles like "(Phase 1)" and phrase-like link text don't count either.
- Vault search widens the question with the real name: "What is SFT?" also searches "Supervised Fine-Tuning". On by default; `--no-glossary` turns it off. The note-name cutoff and past-tense check still use the question as asked. `define()` gives a note's description or first sentence.
- Fix: a memory-card sync rebuilt the keyword index without the note-name weight, so `--title-weight` silently fell to 0 until restart. It's kept now, and the glossary refreshes on sync.
- Measured on the current vault: 14 other names over 14 notes (11 short forms like SFT, RLHF, LoRA, plus Google, Facebook, Hewlett Packard). Alias questions "What is <alias>?" ×3 phrasings: 40/42 → 41/42 at top 3. The Cycle 103 checks are unchanged (company 99.4%, note@1 98.2%, gate 32/32, Decision/Lesson 10/10). Small, because most notes already put the short form in their heading.
- Tests: `tests/test_glossary.py` (6).

## v0.22.0 (2026-12-11): Strict code-ablation test (Cycle 106)
- `cycles/cycle105_mix_sweep.py`: new `--mixes` (another mix file), `--rag-n` and `--dom-n` (bigger eval sets). Defaults unchanged, so Cycle 105 runs as before.
- New `cycles/cycle106_code.py`: builds 10 mixes where only code moves (0/5/10/20/30% added to two no-code bases). The analysis gives mean ± sd over seeds and a paired difference against 0% code. A difference only counts if it passes a 95% t-test over seeds and is at least 0.01.
- New `cycles/cycle106_run.sh`: waits for Cycle 105 phase C, pauses it before phase D, runs Cycle 106 (25M × 3 seeds, 100M × 2 seeds, 12M tokens each), then resumes phase D.

## v0.21.1 (2026-12-11): Company names in brackets resolve (gem #30, first part)
- Gem #30, first part (a different name for the same company still finds it): notes titled like "Alphabet (Google)", "Meta Platforms (Facebook)" or "HP (Hewlett-Packard)" were only known by the whole title, so "Who founded Google?", "When was Alphabet founded?" and "Where is Hewlett-Packard headquartered?" got no fact answer. Each part of a bracketed heading is now a name of its own (`src/fact_lookup.py`, tier 2b).
- The longest name in a question wins, so "Google" inside "Google DeepMind" doesn't also count as Alphabet (which would have made it look like two companies and abstain).
- Same 680 of 767 known questions answered with identical answers; no new alias conflicts (30 before and after). 1 new test.

## v0.21.0 (2026-12-11): Facts that change over time (gem #27)
- Gem #27 (idea from getzep/graphiti's validity windows, no code taken): facts that change over time.
  - Fact table (`src/fact_lookup.py`): a note's frontmatter value can carry its history, e.g. `ceo: Alan Mulally (2006-2014); Jim Farley (2020-)` or `headquarters: Highland Park (1903-1917); Dearborn (1917-present)`. "Who is the CEO?" gets the current one, "Who was the CEO in 2010?" the one in office then, plus "first" and "previous". New `ceo` and `parent` fields.
  - It abstains (hands the question to the model) on a gap, a handover year, a year before anything known, and on any question about the past where the note only holds today's value, so "Where was Ford headquartered in 1910?" no longer gets today's HQ as history. Years inside names ("Bronco SEL 2023") don't count as dates.
  - No vault note has dated values yet, so today's answers are unchanged: 767 known questions, 680 answered, identical before and after.
  - Memory cards (`src/memory_cards.py`, `run_rag.py`): a question about the past ("where did I use to live?", "my old…", an earlier year) brings back replaced cards, labelled "[No longer true: …]", and the card that replaced it steps aside so the 500M sees only the old fact. Forgotten cards stay hidden.
  - Live check with two throwaway cards (deleted after): "Where do I live?" → Denver, "Where did I use to live?" → Austin.
  - 6 new tests (`tests/test_fact_timeline.py`, `tests/test_memory_cards.py`).

## v0.20.0 (2026-12-11): Data-mix sweep (Cycle 105)
- New data-mix sweep tooling (Cycle 105), RegMix-style: which pretraining mix makes the best Rion?
  - `cycles/cycle105_build_domains.py` streams and tokenizes 8 domains into `data/mix_domains/` (FineWeb-Edu, DCLM, Wikipedia, Cosmopedia, FineMath, Python code, reading-comprehension QA, TinyStories).
  - `cycles/cycle105_mix_sweep.py` trains small Rion models from scratch at 25M and 100M, one per mix (8 designed + 40 random), and scores each on every domain plus Rion's RAG answer set (held out).
  - `cycles/cycle105_analyze.py` ranks the mixes, checks whether the 25M ranking holds at 100M, fits a regression and suggests a mix (`data/mix_domains/report.md`).
  - `cycles/cycle105_run.sh` runs it all in phases on the T2000 only, with a phone ping after each phase.

## v0.19.0 (2026-12-10): Hover help in Settings
- Settings: hold the pointer on any setting (or tab to it) and a help bubble fades in after a moment. It says what the setting does, and for sliders and switches what each end does (◀ lower / off, ▶ higher / on), plus a tip where one helps.
- Covers all 29 settings across Appearance, Model, Answers, Notes & facts, Research, Tools and Your data. The bubble sits under the row (above it near the bottom of the screen) and hides when you scroll.

## v0.18.0 (2026-12-10): Deep research: long cited report pages
- The Research tab writes a long page per topic now, instead of one sentence per part (idea from Odysseus's
  deep research, AGPL, ideas only). New default style "Deep"; the old one is still there as "Short"
  (Settings → Research → Report style). A one-topic page runs about 10k characters in 60–85 s; two topics run about 20k in about 140 s.
- New `src/deep_report.py`. Code does the planning: each topic gets 4/7/9 parts (Depth 1/2/3–4) with 1–3
  questions each. Companies get Overview, History, Products, People, Business, Recent news,
  Controversies, Competition and Legacy; other topics get Overview, Origins, How it works, Facts, Uses, Debates, Outlook and Related.
- Rion answers each question from its own evidence: the matching sentences of the topic's whole Wikipedia
  article (new `web_search.wikipedia_article`, cached a week), web results for news, controversies and competitors,
  and the vault for the Overview.
- What Rion writes is kept only if it's grounded. Every number must be in what it read, and most of its words too.
  Founding years that contradict the article are dropped. So are near-repeats anywhere on the page, refusals,
  copied search snippets, lists (it drifts there), thin fragments and pronoun openers. At most 3 sentences per answer.
  Short list answers ("pacemakers, RFIDs, wearables") are put into a sentence.
- The page also has parts taken straight from the sources, never generated: an "At a glance" table
  (first sentence, founded, founder, headquarters), "From the sources" quotes per part (each quoted once per page),
  a timeline (one dated sentence per year), numbered sources (notes and web links), and "Collected findings"
  (the raw web results, Odysseus-style).
- Settings: new "Report style" (Deep/Short) and "Use the web" toggle. The research view shows web sources as link
  cards and keeps "Collected findings" on the page. Report chips count sources, not notes.
- Tests: `tests/test_deep_report.py` (9).

## v0.17.0 (2026-12-10): Phone pings for healing through ntfy (gem #28)
- Phone pings through ntfy (gem #28): `scripts/heal_notify.sh`, running as the user unit `rion-heal-notify`.
  It pings when healing finishes, stops, stalls 25 min or goes NaN, every 25k steps (with val loss), when a
  post-heal step fails, and when the post-heal autopilot is done.
- The topic is a random name in `~/.config/rion/ntfy_topic`, not in git. Messages hold only step and loss numbers.
  Each ping goes out once, even across restarts. `--test` sends a test ping.
- Separate from the old chat's watchdog, which keeps running unchanged.

## v0.16.9 (2026-12-10): About-me questions keep the Rion search; Cycle 104 as served
- About-me questions keep searching for "Rion", as before v0.16.6. Everything else searches on the question.
  Cycle 104 rerun as served (PageRank off): company answers 97.4% → 99.4%, nothing lost.
- `cycles/cycle104_mouth_query.py` now has a `served` mode and runs without PageRank, like the app.

## v0.16.8 (2026-12-10): Web answers must say what was asked
- Web lookups refuse when no result says what was asked (`lookup_gate.unanswered`). "What is the capital of
  Mars?" found Wikipedia's Mars, moons and novel articles, which "agreed" on words like Earth, and the 500M answered
  "Mars is the capital of the Roman Empire". Now none of them says "capital", so Rion says it doesn't know.
  On the scorecard's real web questions it flags none.
- Search results with no host (`http:///go/v1/...` redirect links from one engine) are dropped. Copies of one
  press release behind those links counted as separate sources.
- Strict live scorecard with search back up: 83.3% (was 74.4% while blocked). This run's misses: Mars
  (now fixed), Siemens (right on retry), Atlantis (the web really has a "President of Atlantis", the Dubai resort),
  stock price/newest iPhone/Japan population (the 500M garbles live pages), Bugatti/Patagonia (flaky).

## v0.16.7 (2026-12-10): Security pass on the web app (gem #26)
- Gem #26 security pass on the web app. Already in place: the Host/Origin guard, the localhost bind, path checks
  on note/doc/memory routes, upload size caps, no raw HTML in the UI, safe link URLs, one chat turn at a time.
- Fixed: notes and web pages can no longer fake a chat turn. `### User:` / `### Assistant:` inside the context
  block are defanged (`src/rag_prompt.defang`).
- Fixed: web results go through the same tool-marker filter as notes and tool output.
- Fixed: only `http(s)` web result links are kept; a `javascript:` link from a search result can't become a chip.
- Fixed: request bodies over 32 MB are refused with 413 before anything is read.
- Fixed: the static-file check uses `is_relative_to` instead of a string prefix (`dist-old/` would have passed).
- New `tests/test_security.py` (8 tests; 87 in total).

## v0.16.6 (2026-12-10): Vault search uses the question, not just the names in it
- The vault search and the web search now use the question itself (Cycle 104). Before, they used the
  Mouth's search query, which kept only the vault names it found: "Who founded the maker of the Model T?"
  searched for "Model" and "What is the C-Suite architecture?" for "Suite Architecture".
- Company answers found in the top 3 chunks: 97.4% → 99.4%. Note and gate checks unchanged.
- Fixes the C-Suite regression from v0.16.2: the answer now explains the roles instead of repeating a title.
- New benchmark `cycles/cycle104_mouth_query.py` compares the question with the Mouth's query, as served.

## v0.16.5 (2026-12-10): Versioning: minor for features, patch for fixes
- From here on a new feature is a minor bump (next one: 0.17.0) and a bug fix is a patch. Major (1.0) stays the first real release, only when Steve says so.
- `bump_version.py` accepts `minor` freely; `major` needs `--release` (replaces `--new-generation`). CLAUDE.md, this file's header and HANDOFF.md say the same.

## v0.16.4 (2026-12-10): Scorecard and a retrieval test run on Windows
- `scripts/scorecard.py` runs on Windows: it finds the venv's Python in `.venv\Scripts\python.exe` as well as `.venv/bin/python`, and finds `npx` through PATH (it is `npx.cmd` on Windows). Linux behaviour is unchanged.
- `tests/test_hybrid_retrieval.py`: the "question that names a note" test had an exact rank tie (Zorbalite's cosine 0.8 = the named note's 0.3 + 0.5 bonus), which `torch.topk` breaks differently per platform, so it failed on Windows. The fixture moves Zorbalite off the tie; retrieval code unchanged.
- First Windows setup done from `docs/plans/HANDOFF.md`: 79 tests pass, scorecard routing 100%, web app serves on :8770.

## v0.16.3 (2026-12-10): Web app and git hook run on Windows
- `rion_web.py` runs on Windows: it finds the venv's Python in `.venv\Scripts\python.exe` as well as `.venv/bin/python`, uses the `systemd-run` memory cap only where it exists (Linux), and runs the model child with `PYTHONUTF8=1` so the pipes are UTF-8 on Windows too. Linux behaviour is unchanged (checked: same memory-capped child, same answers).
- The pre-commit hook finds the Windows venv too.
- `docs/plans/HANDOFF.md`: step-by-step setup for the Windows desktop, and the stale parts brought up to date. Not yet tried on Windows.

## v0.16.2 (2026-12-10): Questions that name a note find it
- Retrieval: a note's name counts as much as its body in the keyword score (`--title-weight`, default 1.0), and when a note's name contains every keyword of the question ("What was Decision 003 about?" → `Decision-003-TinyStories-Dataset`), its chunks are ranked in and pass the 0.30 cutoff even though their embedding score is ~0.0. `VaultRetriever.keep()` is the cutoff now (app and scorecard). The reported score is still raw cosine.
- Cycle 103b: right note first 71.1% → 98.2%, in the top 3 90.4% → 99.1%; "What was Decision/Lesson 00N about?" 0/10 → 10/10; company answers 99.4% and vault-or-web decisions 32/32 unchanged. A cosine floor for strong keyword hits was tried and added nothing on top, so it's not in.
- Known gap: "What is the C-Suite architecture?" now answers with the note's title instead of a description (the named note's first chunk is mostly heading).
- README brought up to date: web app, vault-then-web lookup, hybrid retrieval, self-knowledge, dictation, PDF import, scorecard, SearXNG setup.

## v0.16.1 (2026-12-10): Hybrid keyword + vector retrieval
- Versioning: every change is now a patch (0.16.x); `bump_version.py` refuses minor/major without `--new-generation`, which is for when Steve starts a new model generation.
- Vault retrieval is hybrid (futureplans gem #25, idea from txtai): chunks are ranked by cosine + 0.3 × a keyword (BM25) score over the chunk text and its note's name. Only the ranking changes; the reported score is still raw cosine, so the 0.30 cutoff and the vault-then-web gate behave as before. `--bm25-weight` (0 = embeddings only); the scorecard ranks the same way.
- Cycle 103: right note in the top 3 for non-company notes 72.8% → 91.2% (23 fixed, 0 broken); company answers in the top 3 98.9% → 99.4%; gate decisions 32/32 unchanged. Costs 0.3 s at load and under 1 ms per question.
- Known gap: a keyword hit whose cosine is under 0.30 is still cut ("What was Decision 003 about?": the right note ranks third but scores 0.27).

## v0.16.0 (2026-12-10): Rion knows about itself
- New `src/self_knowledge.py`. Questions about Rion ("what are you?", "who made you?", "what version are you?", "can you search the web?") are caught by the Mouth (step 1b) and never go to the web.
- Exact self-facts are answered straight from live values (the VERSION file, the loaded checkpoint and its parameter count, whether web search and dictation are on). Open-ended ones ("what are you?", "tell me about yourself") are answered by the model from an "About Rion" block built at answer time, so the version is never stale and nothing needs re-indexing.
- `qa_pairs()` gives question/answer pairs for training the same facts into the 4B.
- Vault: new `00-Core/About-Rion.md`; `Identity` and `Capabilities` (June, 125M TinyStories) flagged as out of date and pointing to it.
- Scorecard: new `self` kind, 5 cases (m01–m05); routing 100% (48/48).
- Live check: 10/10 self-questions answered right. Before the direct answers, the 500M got 5/9: "what version are you?" got the who-made-you line, and "how big are you?" got "4 billion", taken from the line about the coming 4B.

## v0.15.0 (2026-12-10): Stricter scorecard; search cache, Wikipedia fallback, throttle
- Scorecard now checks the answer, not just that Rion searched: the live/news cases have dated expected answers (`expect`/`expect_re`, `as_of`, `stale_after`; it warns when one expires). New grades: `looked_up_wrong`, `looked_up_refused`, `search_down` (a search outage, counted apart from model mistakes). Paced 1.5 s between cases, and a SearXNG health check up front.
- Web search: one search at a time, at least 1 s apart; results cached on disk (`data/cache/web/`, 30 min for news-type questions, 7 days otherwise; only results the sources agreed on); after SearXNG comes back blocked, it's left alone for 5 min.
- Wikipedia's own API is the fallback when SearXNG gives fewer than 3 results (conversational words stripped from the query). Separate Wikipedia articles count as separate sources in the cross-check.
- Vault doesn't cover it + search fails → "My notes don't cover that, and web search isn't responding right now", instead of answering from unrelated notes.
- SearXNG (`~/.config/rion/searxng/settings.yml`): Bing off (it returned one unrelated site for every query), Brave/Mojeek/Startpage/Wikipedia/Wikidata on.

## v0.14.2 (2026-12-10): Web coverage check, acknowledgements, live scorecard 95%
- Web answers need the results to mention what was asked about, like vault answers do. If no result mentions it (a made-up company), Rion says "I couldn't find anything about … in your notes or on the web, so I don't know." instead of answering about something else.
- Router: acknowledgements ("thanks, that was helpful!", "got it, makes sense", "perfect, thanks!") stay smalltalk even when a word matches a vault name; requests after filler words ("great, now tell me about lego", "ok so explain …") reach retrieval.
- Scorecard: "sources don't agree / won't guess" now counts as declining, not inventing.
- Live scorecard on the running app: 86.0% → **95.3%**; invented answers 5 → 2 (both fiction: "capital of Mars", "president of Atlantis").

## v0.14.1 (2026-12-10): Router fixes and cross-checked web answers
- Router (`src/mouth.py`): requests phrased as commands ("tell me about lego", "explain …", "describe …", "what about …", "I wonder …") now count as questions. Before, anything not already in the vault fell through to open chat and was never looked up.
- Router: a greeting followed by a real question ("hey who founded ikea", "thanks, tell me about bmw") is routed on the question; only greetings and chit-chat ("hi", "thanks so much", "how are you?") stay smalltalk.
- Web answers are cross-checked (`web_search.cross_check`): Rion reads ~12 results, pulls the years and names out of each snippet, and counts how many other websites confirm them. Results nobody backs up drop out when the rest agree, so Reddit and forums are allowed again but can't decide an answer alone.
- If the best result is under half confirmed (`MIN_AGREEMENT` 0.5), Rion says the sources don't agree and won't guess, and shows the links ("capital of Mars": 0.40 → no made-up capital).
- Web context no longer includes the site name: the 500M answered "Tell me about Bugatti" with "bugatti.com".
- Tests: 67 (+7: routing phrasings, cross-check). Scorecard: 43 cases (+3 request-style), routing 100%.

## v0.14.0 (2026-12-10): Vault first, then the web (SearXNG lookup)
- Rion now looks things up when the vault can't answer. The decision is made before the model speaks (`src/lookup_gate.py`): time-sensitive questions ("today", "latest", "right now"…) always search; other questions search when the retrieved notes don't mention what was asked about ("Who founded IKEA?" retrieves Home Depot → search). Otherwise it answers from the vault as before.
- Safety net: if a vault answer comes out as "I don't know", Rion searches and answers again (`[web-retry]`; the chat replaces the refusal).
- The `web` route ("search the web for…", "look up…") now really searches instead of saying it isn't wired in.
- Search runs on Rion's own SearXNG in Docker (container `rion-searxng`, http://127.0.0.1:8892, settings in `~/.config/rion/searxng/settings.yml`, `--restart unless-stopped`). `src/web_search.py` drops forum and social sites (Reddit, Quora, Fandom, X…) and puts reference sites (Wikipedia, Britannica, .gov, .edu…) first. No API keys.
- Chat shows a "searched the web" chip plus one chip per site, linking to the page.
- `run_rag.py --no-web-lookup` turns it all off. `RION_SEARX_URL` points at another instance.
- Scorecard routing: 47.5% → 100% (40/40), and 19/19 on fresh questions it wasn't tuned on. 10 new tests (60 in total).

## v0.13.1 (2026-12-10): Scorecard, look-it-up test cases, pre-commit hook
- `scripts/scorecard.py`: one command that runs the unit tests, the UI type check and a routing check (would Rion look it up?) over `tests/cases/scorecard.jsonl`. With `--live` it also asks the running web app every case and grades the answers (correct / looked it up / refused / invented). Each run is saved to `results/scorecard/` and added to `history.tsv`, and the printout compares against the previous run.
- `tests/cases/scorecard.jsonl`: 40 cases: 12 answerable from the vault, 12 real facts not in the vault, 4 that change over time, 5 made-up or unknowable, 3 explicit "search the web", 2 smalltalk, 2 arithmetic.
- Pre-commit hook (`scripts/git-hooks/pre-commit`, enabled with `git config core.hooksPath scripts/git-hooks`): runs the unit tests, plus the UI type check when UI files are staged.
- `data/traces/` (your questions) and `autoresearch/*.out` are now git-ignored.

## v0.13.0 (2026-12-10): PDF import and offline dictation
- Documents → Import now takes PDFs (up to 20 MB, 500 pages). The server pulls out the text layer with pypdf (`src/pdf_import.py`, `POST /api/import/pdf`), joins lines that the PDF's layout split, and gives multi-page files a `## Page N` heading per page. Scanned PDFs with no text layer get a clear error (there's no OCR).
- Offline dictation: a mic button in the chat box records, and `src/speech.py` (`POST /api/transcribe`) turns it into punctuated text on the CPU. It uses sherpa-onnx with Moonshine tiny int8 (MIT, 120 MB in `models/asr/moonshine-tiny/`, git-ignored). Clips can be up to 2 minutes, split into ~25 s pieces at the quietest point. The button only shows when the model is installed (`GET /api/speech`). The audio never leaves the machine.
- The streaming Zipformer en-20M was tried first and dropped: with sherpa-onnx 2.0.4 it skips the first ~2 s of speech.
- New packages in `.venv`: sherpa-onnx 2.0.4, pypdf 7.3.1, pytest 9.2.0 (pytest is optional; the tests still run with `unittest`). Added to `requirements.txt`.
- 8 new tests (`tests/test_import_speech.py`): 50 in total.

## v0.12.0 (2026-12-10): Sentence packing, long-term memory, tests folder
- **Sentence-level context packing** (`src/context_pack.py`; idea from context-compress). Retrieved notes are split into sentences and list items. Each one is scored against the question (names don't count, since every sentence of a note shares its name), the chunks' overlap is dropped, every note gets its best sentence before any note gets a second, and the result is one "# Title" block per note. `run_rag.py --pack chunks|sentences` and `--pack-order best_first|best_last` work at startup, and both can also be changed live with `/set`. **It's now the default.** Cycle 100: the answer is in the context 98.9% of the time (was 92.6%), and 500M accuracy is 88.6% (was 85.1%). It includes light stemming and a bonus for notes the question names; `--pack-focus` (drop notes the question doesn't name) measured a tie and stays off.
- **Long-term memory** (`src/memory_cards.py`; ideas from ReMe, recall and mnemon):
  - Say "remember that …" in chat (or use the `/remember` skill), or press **Remember** under an answer. Either saves a dated card in `rion_memory/Remembered/`. Rion never saves memories on its own.
  - A new fact about the same thing ("I live in Denver" after "I live in Austin") closes the old card instead of contradicting it. An identical card isn't written twice.
  - **Forget** on a card in Documents → Notes → Remembered is a soft delete: the card stays, marked forgotten.
  - Settings → Retrieval → "Use my memories" turns them off (`--no-memory`).
  - Questions like "remember when …?" aren't saved.
- The running model picks up card changes at once (`/memsync`, `VaultRetriever.sync_cards`). It embeds new cards, updates statuses, drops deleted ones, and saves `data/vault_index.pt`, so cards survive restarts. It also syncs on startup.
- Retrieval skips memory cards marked superseded or forgotten.
- New `tests/` folder: 42 fast tests using the built-in `unittest` (no GPU, no model, temp folders only). They cover context packing, memory cards, conversation memory, Documents/Research helpers, rated traces and the PPR graph. Run them with `.venv/bin/python -m unittest discover -s tests`.
- `cycles/cycle100_context_pack.py`: part A measures, on the CPU, whether the answer is in the packed context. Part B (`--live`) measures 500M answer accuracy. Part B pins itself to the T2000 with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, because plain `CUDA_VISIBLE_DEVICES=0` meant the PRO 2000.

## v0.11.1 (2026-12-10): Cleanup of the new web code
- `rion_web.py`: the research handler is split into `research_plan()`, `research_part()` and a shorter SSE handler. A `settings` value that isn't an object no longer crashes it.
- Re-indexing: starting one is now a single locked step (`start_reindex()`), so two clicks can't start two runs. A timeout or launch failure is reported instead of leaving it stuck on "running". The app also stops polling after about 20 minutes.
- Research topics now use the fact store's own names ("Mercedes-Benz", "Ford Motor Company") and keep the order of the question, including hyphenated names.
- `web_docs.py`: sorted imports, one shared way to list a report's sources, clearer names.
- Web UI: the Documents list moved into `DocsList.tsx` (DocsView went from 510 to about 420 lines). `toast()` moved to `lib/toast.ts`. All lint warnings in the new code are fixed: a ref written during render, two set-state-in-effect patterns, and needless memoization.
- What's new: Markdown links show as plain text. Research reports in Documents say "parts", like the Research view.

## v0.11.0 (2026-12-10): Stolen ideas: rated traces, skills, import, read aloud
- Plan and audit for every idea: [`docs/plans/stolen_ideas.md`](../plans/stolen_ideas.md).
- **Rated answers become training data.** Research parts and file/tool answers are saved to `data/traces/` with the exact context Rion read (`/gen` can now echo it). A thumbs up or down on each saved answer and each research report records your rating, and `cycles/traces_to_sft.py` packs only the thumbs-up ones into the SFT format. There's a toggle in Settings → Research. It replaces the unused "open report" setting.
- **Skills:** type `/` in the chat box. Templates live in `skills/*.md`: about, compare, founded, explain, summarize, plus /research and /doc, which open those views. `GET /api/skills`.
- **Import into Documents:** an Import button, or drop files on the list. Markdown and text go in as they are, HTML becomes Markdown (page chrome is dropped), and CSV/TSV becomes a table. No PDF, because no PDF reader is installed.
- **Read aloud:** a Listen button on answers, research reports and documents, using the system's offline voices. It's hidden when there are none.
- **Short company names:** the fact store now knows "Ford", "Mercedes", "Cisco", "Samsung" and 9 more, taken from the first word of a full name when no other company uses it and it isn't an everyday word. No existing name changed, no new conflicts, and `cycle90_fact_audit` passes.
- **Fix:** a chat message starting with `/` (like `/set …`) was run as a model command. It's now treated as a question.

## v0.10.0 (2026-12-10): Chat extras: files, pins, shortcuts, what's new
- **Ask about a file:** drop a text file on the chat box, or use the paperclip (txt, md, csv, json, code and so on, up to 512 KB). Rion answers from the file instead of your notes, and the message shows a file chip. Backend: `/api/chat` accepts `file: {name, text}`, and `run_rag.py /ctx` takes an optional `label`.
- **Pin and rename chats:** hover a chat in the sidebar for pin, rename and delete. Double-clicking a title also renames it. Pinned chats stay at the top.
- **Keyboard shortcuts:** press `?` outside a text box, or pick it from Ctrl K, to see the list.
- **What's new:** after an update, a card shows what changed since your last visit, taken from this build log.
- Toasts are now one shared component (`Overlays.tsx`). Documents uses it too.

## v0.9.0 (2026-12-10): Research: cited reports from your notes
- New **Research** view (sidebar, or Alt 3). Rion finds the topics in your question: companies from the fact store, plus notes the question names, so "Ford" finds Ford Motor Company. It writes one part per topic and aspect (overview, history, known for, today), then saves a cited report page.
- Progress shows live: the plan, each part as it writes, and the notes it read for each. Stop and Try again work.
- The finished report is a styled page with numbered citation chips that open the note, source cards, and buttons to edit it in Documents or run it again. Past research is listed under the box.
- Key findings are one bullet per topic, built from what each part wrote. When asked to summarise, the 500M mixed facts up between topics.
- New **Settings → Research**: topics, depth, notes per part, part length, creativity, key findings on/off, citation style. Changes are saved and used by the next run.
- Backend: `POST /api/research` (SSE) and `web_docs.topics_in()` / `key_findings()`. Reports are stored as docs of kind `research`.

## v0.8.0 (2026-12-10): Documents: editor, note viewer, AI edits
- New **Documents** view (sidebar, or Alt 2). Docs are Markdown files in `~/.config/rion/docs/`. The view has Write, Split and Read modes, saves 0.7 s after you stop typing (Ctrl+S saves straight away), and can export to .md, copy all, or delete.
- AI edits: Rewrite, Shorten, Expand (reads your notes), Continue and Fix grammar. The result streams into a suggestion you can Replace or Insert with, try again, or discard.
- **Add to my notes** writes the doc into the vault (`10-Docs/`) and reindexes in the background on CPU, so Rion can answer from it.
- **Note viewer**: browse and search all 729 vault notes by folder. Frontmatter shows as chips, `[[wikilinks]]` are clickable, and there's a back button, plus Research this and Copy to new doc.
- In chat, the source chips under an answer now open the note, and each answer has **Save to doc**.
- Headings, tables, quotes and rules in Markdown now have proper styles.
- Backend: `/api/docs*`, `/api/notes`, `/api/note`, `/api/reindex`, `POST /api/gen` (a one-off generation with no chat memory), and the `run_rag.py` REPL commands `/gen` and `/plan`. Note paths are kept inside the vault.

## v0.7.2 (2026-12-10): Tailnet access
- The web app can be opened from your other devices over Tailscale at `https://<this machine>.<tailnet>.ts.net:10000`, through `tailscale serve`. Only devices on your tailnet can reach it, not the public internet.
- `rion_web.py` detects this machine's Tailscale name at start and accepts it on port 10000 only. Any other host or origin is still rejected (checked: unknown host → 403, wrong port → 403, foreign Origin → 403).
- `RION_TS_PORT` and `RION_TS_HOST` override the port and the name.

## v0.7.1 (2026-12-09): Build log and version numbers
- Added this build log, a `VERSION` file and `scripts/bump_version.py`, which bumps the version and starts a new entry here.
- Settings → About shows the current version and the two newest build-log entries (from `/api/settings`).
- Every change from now on gets a version bump. The rule is in `CLAUDE.md`.

## v0.7.0 (2026-12-09): Settings panel, palette, regenerate & edit
- New **Settings panel** (sidebar ⚙, `Ctrl+,`, or the command palette). Its sections are Appearance, Model, Answers, Notes & facts, Tools, Your data and About.
- Settings under **Answers**, **Notes & facts** and **Tools** apply immediately, through a new `/set {json}` command in `run_rag`. If Rion is in the middle of an answer, they wait until it finishes. They are saved to `~/.config/rion/settings.json` and passed as flags on the next start.
- Changing the model, device or thinking setting takes effect after **Restart with these**. The PRO 2000 is locked while the 4B is healing.
- **Command palette** (`Ctrl+K`): search actions and chats.
- **Regenerate** and **Edit**:
  - Regenerate replaces the last answer. It sends a new `/regen` command to `run_rag`, which removes the old answer from short-term memory and samples at temperature 0.8 or above, so the new answer is different.
  - Edit puts your earlier message back in the chat box.
- Code blocks have a language label and a copy button.
- On narrow screens (≤900 px), the sidebar slides over the chat.
- A jump-to-bottom button.
- Theme can be set to **System**.
- Removed the test MCP servers. The app now uses the real config, `~/.config/rion/mcp.json`, which starts empty.
- Split the web bundle into chunks. The largest is now 210 kB.

## v0.6.0 (2026-12-09): MCP client and the Rion web app (Cycle 97)
- `src/mcp_client.py`: connects Rion to any MCP server, over stdio or HTTP.
- `src/tool_mcp_bridge.py`: makes the connected servers' tools available for the model to call.
- New web app: `rion_web.py`, a stdlib server that runs `run_rag` as a child process and streams its output to the page with SSE. The front end is in `src/webui/` and uses React 19, Vite, Tailwind v4 and motion.
- MCP panel:
  - add a server by command, by URL, or by pasting a config;
  - shows each server's status and lets you turn it on or off, reconnect it or remove it;
  - each tool has a **Try it** form built from its schema.
- Tool picker in the chat box: attach a tool to a message and fill in its arguments.
- Tool calls show up as expandable cards with the arguments, the result and how long it took.
- Added `cycles/cycle97_mcp_client.py` to `test_all_methods`.

## v0.5.0 (2026-12-08 to 2026-12-09): futureplans §10 gems and healing on CachyOS (Cycles 91 to 96)
- **On by default:**
  - prompt-lookup decoding (`--pld 8`), 1.6–1.9× faster decoding with identical output;
  - the DRY sampler (`--dry 0.8`), 4× less repetition.
- **Available, off by default:**
  - min-p sampling;
  - HippoRAG PageRank retrieval;
  - model2vec encoders;
  - the Cautious optimizer.
- The 4B healing run now uses all-layer APOLLO with the fused step (`--fused-step --optimizer apollo`) instead of BAdam (Cycle 92).
- Added a gpt-fast decode path, a GGUF / llama.cpp export and a checkpoint-soup tool (Cycles 93–94).
- Added the `autoresearch/` overnight experiment harness and the post-heal autopilot (Cycle 96).
- Fixed the index storing Windows `\` paths, which had made every retrieval benchmark on Linux score 0%.

## v0.4.1 (2026-12-08): Python 3.14 fix
- `run_rag --think` help text: escaped `%`, which crashed `--help` on Python 3.14.

## v0.4.0 (2026-12-08): Linux move, README, Blackwell speedups
- Moved to CachyOS. Added the README, the migration TODO and the December 2026 roadmap.
- 4B pretraining speedups for Linux and Blackwell.

## v0.3.0 (2026-08-27): heal rion-4b at 4096 context
- The 4B healing run now trains at 4096 context instead of 1024.

## v0.2.0 (2026-08-26): fact lookup, refusals and retrieval budget (Cycles 82 to 89)
- Priming probe (Cycle 82), depth pruning (Cycle 83), model-proposed mesh edits (Cycle 84).
- Deterministic fact lookup, wired into `run_rag` (Cycle 85). Products now resolve to their maker.
- Fixed hallucination when retrieval returns nothing: refusals went from 43% to 86%.
- Per-entity retrieval budget reached 100% recall at 1.1 chunks, and is wired into serving (Cycle 89).
- Measured the memory hierarchy: SSD layer streaming can't work for chat (Cycle 87).

## v0.1.0 (2026-08-25): first build
- Grew rion to rion-4b in depth and width (24L×1280 → 66L×2048), trained with SOAP-in-BAdam.
- Added the vault audit tool and bf16 serving for `run_rag`.
- SFT imports: No_Robots, HotpotQA, LongForm, WildChat.
- Pretrain checkpoints now rotate, so a long run can't fill the disk.
