# Handoff: where things stand (2026-12-10)

Written at the end of a long chat so a new one can pick up straight away.
Read this, then `CLAUDE.md`, then the top of `docs/logs/BUILD_LOG.md`.

## Running right now

| What | How | State on 2026-12-10 |
|---|---|---|
| 4B healing (Cycle 92) | user unit `rion-heal-c92`, **GPU 1 (RTX PRO 2000)** | active, step ~60,870 of 150,000, loss ~2.65, ~1,220 tok/s |
| Post-heal autopilot | user unit `rion-post-heal` runs `cycles/post_heal_autopilot.sh`; it waits for healing to finish, then runs the follow-up evals | active (waiting) |
| Web app | user unit `rion-web-dev`, port 8770, **GPU 0 (T2000)** | active, v0.17.0 |
| Phone pings (gem #28) | user unit `rion-heal-notify` (enabled) runs `scripts/heal_notify.sh` | active; pings via ntfy.sh |

Healing log: `checkpoints/rion-4b-heal-c92/train.log`.

Phone pings: `scripts/heal_notify.sh` sends to ntfy.sh on a private topic stored in `~/.config/rion/ntfy_topic`
(never in git; anyone with the name can read the pings, so don't paste it anywhere). Events: healing finished,
stopped, stalled or NaN; every 25k steps with val loss; a post-heal step FAILED; post-heal done (the unit then
exits). `scripts/heal_notify.sh --test` sends a test ping. Sent pings are remembered in
`~/.local/state/rion/heal_notify/`. Unit file: `~/.config/systemd/user/rion-heal-notify.service`.

Web search: docker container `rion-searxng` on 127.0.0.1:8892 (restarts on its own). `arcana-searxng`
(port 8888) belongs to the separate Arcana Rion project on the Desktop and is stopped on purpose; Odysseus is down.

## Standing instruction from the user (verbatim)

> "monitor it and if it crashes, wake yourself up and diagnose and fix, then restart, rinse and repeat without the need for my input"

The watchdog that did this ran inside the old chat and **stops with it**. Restart it in the new chat as a
background task (it only reads; it exits, waking Claude, if the unit stops, the log goes silent for 25 min, or the loss turns NaN/inf):

```bash
~/Projects/rion/scratch/heal_watchdog.sh
```

Before starting it, check no other copy is running: `pgrep -af heal_watchdog`.
Normal log gaps are up to ~2 min (checkpoint saves). To restart after a crash, resume from the newest
`step_*.pt` in `checkpoints/rion-4b-heal-c92/` with the same flags (`journalctl --user -u rion-heal-c92` shows the full command).

## To do

1. **When healing finishes:** read the post-heal autopilot's results and log them as **Cycle 98** in `docs/logs/TRAINING_LOG.md`.
2. **Waiting on the user's answer, do not start unasked:** ternary QAT after healing.
   (Done on 2026-12-10: the Cycle 99 recheck, a tie with 15% fewer weights, and installing sherpa-onnx, pypdf and pytest.)
3. **Rerun the live scorecard** (`scripts/scorecard.py --live`) once the search engines stop blocking us. Our
   testing got DuckDuckGo, Google, Brave and Mojeek to block this IP on 2026-12-10; Wikipedia's API is the fallback meanwhile.

## Rules that are easy to forget

- **GPU pinning:** for the T2000 always use `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`.
  Plain `CUDA_VISIBLE_DEVICES=0` picks the PRO 2000, which healing is using.
- Never touch GPU 1 while healing runs. Don't edit `cycles/pretrain_500m.py` or `src/rion_transformer.py`.
- Cap risky runs with `systemd-run --user --scope -p MemoryMax=...`.
- Every code change: `scripts/bump_version.py`, a BUILD_LOG entry, and a UI rebuild if the UI changed.
- Ideas from other repos only, no copied code (Odysseus is AGPL-3.0).
- Never enter the sudo password. Commit and push when the user says so; stage only your own files (`git add <paths>`, never `-A`).
- Update `README.md` every so often, and whenever what Rion does or how to run it changes.
- Delete test data (memory cards, chats, localStorage) after testing.

## Latest work (v0.16.x, 2026-12-10)

- **Vault first, then the web:** `src/lookup_gate.py` decides; `src/web_search.py` uses SearXNG (container
  `rion-searxng`) with a Wikipedia API fallback, cross-checks sources, caches results in `data/cache/web/`, and throttles itself.
- **Self-knowledge:** `src/self_knowledge.py` ("what are you?", "what version are you?"); vault note `00-Core/About-Rion.md`.
- **Hybrid retrieval:** meaning + keywords + note names (Cycle 103/103b); "What was Decision 003 about?" works now.
- **PDF import and offline dictation** (Moonshine via sherpa-onnx; model in `models/asr/`, not in git).
- **Scorecard:** `.venv/bin/python scripts/scorecard.py` (unit tests, UI type check, routing on 48 cases; `--live`
  asks the running app and checks the answers). Unit tests: 79, ~2 s, run by the pre-commit hook.
- Details: `docs/logs/BUILD_LOG.md` (what changed) and `docs/logs/TRAINING_LOG.md` Cycles 99–103.

## Setting up the Windows desktop (the old Rion there)

The Linux box is the main machine: it trains and serves. The Windows desktop is for chatting with the 500M and light
edits. Both work off the **same `master`** on GitHub (`https://github.com/steviehp/rion.git`). There are no
per-machine branches: run `git pull` before starting work on either machine, and push when you're done.

**1. Save anything from the old copy first** (PowerShell, in the old Rion folder):
```powershell
git status            # anything listed as changed or untracked?
git log --oneline -5  # any commits that were never pushed?
```
If there are changes or unpushed commits, keep them on a branch so nothing is lost:
```powershell
git switch -c old-windows
git add -A
git commit -m "Old Windows state, before re-setup"
git push -u origin old-windows
```
Notes edited in Obsidian on Windows live in `rion_memory\`; that commit captures them too.

**2. Get a fresh copy next to the old one** (keep the old folder until the new one works):
```powershell
cd $HOME\Projects
git clone https://github.com/steviehp/rion.git rion
cd rion
git config core.hooksPath scripts/git-hooks     # tests run before every commit (needs Git for Windows' bash)
```

**3. Python environment** (needs Python 3.12 or newer; use 3.14 like Linux if PyTorch has a CUDA build for it):
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install CUDA PyTorch for your driver first (pick the command at pytorch.org), then:
pip install -r requirements.txt
```

**4. Copy the files that aren't in git** from the Linux box (USB, network share, or `scp`/`tailscale file`):

| Path (same place in both folders) | Size | Needed for |
|---|---|---|
| `checkpoints/rion-500m-rag-mt2/best.pt` | 2.0 GB | chatting (the 500M) |
| `models/asr/` (whole folder) | 120 MB | dictation (optional) |
| `data/vault_index.pt` | 3 MB | optional: or rebuild it with `python backend\run_vault_indexer.py` |

The 4B checkpoints and the 13 GB pretraining data stay on Linux.

**5. Web app UI** (built files aren't in git). Needs Node.js 20 or newer:
```powershell
cd frontend
npm install
npm run build
cd ..
```

**6. Run it:**
```powershell
python backend\run_rag.py      # chat in the terminal
python backend\rion_web.py     # or the web app: http://127.0.0.1:8770
```
- On Windows the web app runs the model without the Linux memory cap (`systemd-run` doesn't exist there); since
  v0.16.3 it falls back by itself. If the desktop has one GPU, choose GPU 0 under Settings.
- **Web search** is optional. Without SearXNG, Rion uses Wikipedia's API. For the full setup, install Docker Desktop
  and run the same container as on Linux:
  `docker run -d --name rion-searxng --restart unless-stopped -p 127.0.0.1:8892:8080 -v $HOME\.config\rion\searxng\settings.yml:/etc/searxng/settings.yml searxng/searxng`
  (copy `~/.config/rion/searxng/settings.yml` from Linux first).
- **Tailscale** is optional too; without it the app is reachable from that PC only.

**7. Check it works:**
```powershell
python -m unittest discover -s tests     # 79 tests, no GPU needed
python scripts\scorecard.py              # routing + tests; add --live while the web app runs
```

**8. When the new copy works:** delete the old folder. Its changes are safe on the `old-windows` branch on GitHub if
you made one. Tested on Windows at v0.16.4 (2026-12-10): tests, scorecard and web app all work. On Windows install the `cupy-cuda13x` wheel rather than plain `cupy`.

## Round 3 idea candidates

Ranked list (gems #25–33, timestamped 2026-12-10 12:16 EST) is in `docs/plans/futureplans.md` §10, Tier 7. Not yet researched or audited.

Versions (from v0.16.4 on): a new feature is a minor bump (0.17.0), a bug fix is a patch (0.17.1). Major (1.0) only when Steve says so; `bump_version.py` refuses it without `--release`.
