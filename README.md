# Rion

Can a small **476M-parameter** language model built from scratch run fast *and* accurately on normal local hardware?

Commercial LLMs need tens of billions of parameters largely because they memorize world facts inside their weights. **Rion** tests a simpler split: keep the neural network small so it runs in milliseconds, push **facts** out to local search over a markdown vault, and push **math/system queries** out to Python tools — spending the model's weights on reasoning, formatting, and routing instead of memorization.

**Current version:** see [`VERSION`](VERSION) and the [build log](docs/logs/BUILD_LOG.md) (also under Settings → About in the web app). Experiments are in the [training log](docs/logs/TRAINING_LOG.md).

---

## Key Results

| Milestone | Measured Result |
| :--- | :--- |
| **Core Model (`rion-500m`)** | **475.9M params** built & pretrained from scratch in PyTorch (`24L × 1280D × 20H`, RMSNorm, SwiGLU, RoPE, 32k SentencePiece byte-fallback tokenizer) |
| **Factual Q&A Accuracy** | **92.5%** with gated 1-call local retrieval (`~180 ms/turn` on a single GPU), up from `14–35%` weights-only |
| **SFT Throughput** | **~21,000 tok/s** on a single 16 GB consumer GPU |
| **Function-Preserving Growth (`rion-4b`)** | Stretched trained `476M → 3.46B` (`66L × 2048D × 32H`, `4096` context) with **`max \|Δlogit\| = 6.0e-4`** and **100% argmax agreement** |
| **Single-GPU `3.46B` Training** | Fits inside **12–13 GiB VRAM** on a single 16 GB GPU using block-coordinate BAdam / rank-1 APOLLO, chunked cross-entropy, and gradient checkpointing |
| **Look-it-up routing** | **100%** right vault-or-web decisions on the 48-case scorecard (`scripts/scorecard.py`), up from 47.5% |
| **Hybrid vault retrieval** | Right note in the top 3: **72.8% → 99.1%** when asked by name; company answers 98.9% → 99.4% (Cycle 103) |
| **kNN-LM Domain Split** | Drops in-domain vault perplexity **`13.1 → 3.9`** (no gain on out-of-domain general text) |

---

## How One Chat Turn Works

```text
User Question
     │
     ▼
1. Intent & Retrieval Gate (src/mouth.py, src/route_dispatch.py)
   ├─ Math expression?       ──► AST-safe Python calculator (skips LLM guesswork)
   ├─ Smalltalk / comparison? ──► Skip search (avoids retrieval distraction)
   ├─ About Rion itself?     ──► Live "About Rion" facts: version, model size (src/self_knowledge.py)
   ├─ Simple company fact?   ──► Fact table from note frontmatter (src/fact_lookup.py): founded, HQ, CEO…;
   │                              dated values answer "now" and "in 2010" questions, else it hands off
   └─ Factual / follow-up?    ──► Resolve pronouns ("when was IT founded?" -> active topic)
                                  and pull top-k chunks from the markdown vault: meaning + keywords +
                                  note names (hybrid retrieval, Cycle 103); other names widen the
                                  search ("SFT" -> Supervised Fine-Tuning), and rankings/rosters
                                  ("oldest car maker?") come from cards the idle dream pass wrote
     │
     ▼
2. Vault first, then the web (src/lookup_gate.py, src/web_search.py)
   └─ Notes don't mention what was asked, or it's about today/latest? ──► search the web
      (own SearXNG in Docker, Wikipedia API as fallback, cached and throttled), keep only what
      several sites agree on; if they don't agree, say "I don't know" instead of guessing
     │
     ▼
3. Rion Transformer + Task LoRA (src/rion_transformer.py, src/lora.py)
   └─ KV-cached streaming decode over retrieved context + Hot/Warm conversation memory
     │
     ▼
4. Grounded Vault Edits (src/mesh_ops.py)
   └─ Any proposed knowledge-graph link is rejected unless both notes appeared in that
      turn's retrieved chunks (prevents hallucination loops), logged to an undoable JSONL journal
```

**Research tab (deep reports, v0.18):** code plans the page (topics → parts → 1–3 questions each). Rion answers each
question from the sentences of the topic's Wikipedia article, web results and vault notes that bear on it.
Only sentences whose numbers and words are in what it read are kept. Quotes, an "At a glance" table, a timeline,
numbered sources and the raw web findings are added straight from the sources. One topic takes about a minute.

---

## Lessons from 100+ Experiment Cycles (`cycles/`)

Every major design choice was benchmarked before shipping — and ideas that lost were cut:

- **1-step gated search beat 3-step "Think → Search → Think" (`cycle77`, `cycle80`):** Having a 500M model rewrite its own search queries performed *worse* than searching the raw user question once, and cost `3×` the latency. Adding a retrieve-or-not gate in front of 1-call RAG hit **92.5%** at **0.18 s/turn**.
- **Data concentration beat raw dataset size (`rion-500m-rag-mt2`):** 186 multi-turn anti-echo examples (`0.2%` of the SFT mix) got drowned out; upsampling 138 entities to `4.1%` eliminated multi-turn parroting completely (`0/72` echo failures, `0/72` cross-turn contamination).
- **Two subtle PyTorch/math bugs caught during `500M → 3.46B` model stretching (`grow_rion.py`):**
  1. **RMSNorm $\epsilon$ scaling:** Widening hidden dimension `1280 → 2048` shifts `rsqrt(mean(x²) + eps)` unless `eps` scales by `d_old / d_new` (`1e-6 → 6.25e-7`).
  2. **Complex RoPE corruption:** Calling `model.to(torch.bfloat16)` casts `complex64` RoPE frequency buffers to real `bf16` and silently zeroes out the imaginary component (collapsing val loss `0.945 → 4.83`). Fixed via `cast_params_()` in `src/rion_transformer.py`.

---

## Project Layout

Run everything from the repo root (`python backend/rion_web.py`, not `cd backend`).

```text
frontend/               # THE WEB APP'S FRONT END (React + TypeScript + Vite)
  src/App.tsx           #   main screen; components/ for the panels, lib/api.ts talks to the backend
  dist/                 #   built output that rion_web.py serves (npm run build)
backend/                # THE BACKEND: the programs you run
  rion_web.py           #   web server, port 8770: API + serves frontend/dist
  run_rag.py            #   the chat engine (rion_web runs it as a child; also a terminal chat)
  run_vault_indexer.py  #   embeds rion_memory/ into data/vault_index.pt
  search_vault.py       #   search the vault index from the terminal
  run_serving.py        #   older local serving CLI
src/                    # The library the backend and experiments share
  rion_transformer.py   #   custom PyTorch Transformer (125M / 350M / 500M / 1B / 4B presets)
  lora.py               #   per-role LoRA adapters
  mouth.py              #   intent parser, pronoun resolver, and retrieval gate
  lookup_gate.py        #   vault-or-web decision (does the vault mention what was asked?)
  web_search.py         #   SearXNG + Wikipedia search, cross-checking, cache and throttle
  deep_report.py        #   Research tab's long reports: outline, evidence, grounding checks, the page
  self_knowledge.py     #   what Rion knows about itself (live version, model, features)
  context_pack.py       #   packs the most relevant sentences into the model's context
  fact_lookup.py        #   fact table from note frontmatter, with dated values (who was CEO in 2010?)
  memory_cards.py       #   "Remember that…" cards; replaced ones come back for "used to" questions
  glossary.py           #   other names for notes (SFT, LoRA, Google…) that widen vault searches
  dreams.py             #   idle-time cards for many-note answers + "doesn't add up" report
  usage_log.py          #   how each chat turn went (local only, data/usage/)
  lessons.py            #   tips from that log: topics your notes miss, unused tools, slow routes
  cloud_llm.py          #   "Ask the cloud" button when Rion is stuck (off until you set a provider)
  date_tool.py          #   date and time questions answered from the clock ("days until Christmas")
  web_docs.py           #   documents, notes and report helpers for the web app
  speech.py             #   offline dictation (Moonshine via sherpa-onnx)
  pdf_import.py         #   PDF -> Markdown note import
  memory.py             #   Hot / Warm / Cold conversation memory (compress-not-clear)
  mesh_ops.py           #   retrieval-grounded markdown knowledge-graph edits + undo journal
  tool_dispatch.py      #   AST-safe calculator + runtime result override
  tool_shell.py         #   read-only shell tool allowlist
  optim/                #   block-coordinate BAdam + SOAP optimizers for 16 GB VRAM 4B runs
cycles/                 # 100+ standalone ablation scripts, trace generators, and pretrain loop
                        # (cycle105_*: the pretraining data-mix sweep, 25M and 100M proxies;
                        #  cycle106_*: the strict "does code help?" test)
scripts/                # scorecard.py (automated tests), bump_version.py, git hooks, run.py (train launcher),
                        # heal_notify.sh + morning_digest.py (phone pings and the 08:30 summary, ntfy)
tests/                  # unit tests + scorecard cases (run on every commit)
rion_memory/            # local markdown knowledge vault (~220 linked notes)
docs/                   # architecture specs, vault audits, build log and training log
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
# Linux (CachyOS / Arch / Ubuntu):
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch for your driver first, then project deps:
pip install -r requirements.txt
```

Optional Linux / Blackwell 16 GB training speedups:
```bash
pip install apollo-torch torchao
```

### 2. Copy Weights & Tokenized Corpus (Not Stored in Git)

Checkpoints (`*.pt`) and tokenized binary shards (`*.bin`) are gitignored due to GitHub's 100 MB file limit. When moving between machines (e.g., to a Linux eGPU worker), copy only what you need (~22 GB total):

- `checkpoints/rion-500m-rag-mt2/best.pt` (`1.9 GB`) — finished `500M` chat/RAG checkpoint
- `checkpoints/rion-4b-healed/step_25000.pt` (`6.8 GB`) — resumable `3.46B` (`ctx=4096`) healing checkpoint
- `data/pretrain_v2/` (`13.0 GB`: `train.bin`, `val.bin`, `meta.json`) — pre-tokenized 7B-token memmap corpus

### 3. Build the Vault Index & Chat (`rion-500m`)

```bash
python backend/run_vault_indexer.py --vault rion_memory --output data/vault_index.pt
python backend/run_rag.py    # chat in the terminal
python backend/rion_web.py   # or the web app: http://127.0.0.1:8770
cd frontend && npm install && npm run build   # first time, or after front-end changes
```

Web lookups use a local SearXNG container (optional; without it Rion falls back to Wikipedia's API):

```bash
docker run -d --name rion-searxng --restart unless-stopped -p 127.0.0.1:8892:8080 \
  -v ~/.config/rion/searxng/settings.yml:/etc/searxng/settings.yml searxng/searxng
```

Check everything (unit tests, UI type check, routing; add `--live` to ask the running app):

```bash
python scripts/scorecard.py
```

### 4. Resume `rion-4b` (`3.46B`) Healing Pretrain on Linux / CachyOS (16 GB eGPU)

If your machine has both an internal laptop GPU and an external 16 GB GPU (e.g., RTX PRO 2000 Blackwell over M.2/OCuLink), pass `--gpu "pro 2000"` so it pins directly to the 16 GB card:

```bash
# Option A: Resume exact BAdam run at step 25,000 with Linux per-block torch.compile + chunked loss
python cycles/pretrain_500m.py \
    --gpu "pro 2000" \
    --model 4b \
    --data data/pretrain_v2 \
    --resume checkpoints/rion-4b-healed/step_25000.pt \
    --out checkpoints/rion-4b-healed \
    --max-steps 150000 \
    --batch-size 1 \
    --accum 4 \
    --max-lr 1e-4 \
    --min-lr 1e-5 \
    --warmup 2000 \
    --badam \
    --compile \
    --ckpt-every 2

# Option B: Train all 66 layers every step (no BAdam block freezing) using APOLLO-Mini
python cycles/pretrain_500m.py \
    --gpu "pro 2000" \
    --model 4b \
    --data data/pretrain_v2 \
    --resume checkpoints/rion-4b-healed/step_25000.pt \
    --out checkpoints/rion-4b-healed \
    --max-steps 150000 \
    --batch-size 1 \
    --accum 4 \
    --max-lr 1e-4 \
    --min-lr 1e-5 \
    --warmup 2000 \
    --optimizer apollo \
    --compile
```
*(Add `--fp8` when `torchao` is installed on a Blackwell GPU to enable `Float8Linear` Tensor Core matmuls).*

To pause cleanly at any point without losing progress, create an empty `PAUSE` file inside the output checkpoint folder:
```bash
touch checkpoints/rion-4b-healed/PAUSE
```
