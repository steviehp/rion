# Handoff: where things stand (2026-12-10)

Written at the end of a long chat so a new one can pick up straight away.
Read this, then `CLAUDE.md`, then the top of `docs/logs/BUILD_LOG.md`.

## Running right now

| What | How | State on 2026-12-10 |
|---|---|---|
| 4B healing (Cycle 92) | user unit `rion-heal-c92`, **GPU 1 (RTX PRO 2000)** | active, step ~60,870 of 150,000, loss ~2.65, ~1,220 tok/s |
| Post-heal autopilot | user unit `rion-post-heal` runs `cycles/post_heal_autopilot.sh`; it waits for healing to finish, then runs the follow-up evals | active (waiting) |
| Web app | user unit `rion-web-dev`, port 8770, **GPU 0 (T2000)** | active, v0.16.1 |

Healing log: `checkpoints/rion-4b-heal-c92/train.log`.

Web search: docker container `rion-searxng` on 127.0.0.1:8892 (restarts on its own). `arcana-searxng`
(port 8888) belongs to the separate Arcana Rion project on the Desktop and is stopped on purpose; Odysseus is down.

## Standing instruction from the user (verbatim)

> "monitor it and if it crashes, wake yourself up and diagnose and fix, then restart, rinse and repeat without the need for my input"

The watchdog that did this ran inside the old chat and **stops with it**. Restart it in the new chat as a
background task (it only reads; it exits, waking Claude, if the unit stops, the log goes silent for 25 min, or the loss turns NaN/inf):

```bash
/home/_homeos/Projects/rion/scratch/heal_watchdog.sh
```

Before starting it, check no other copy is running: `pgrep -af heal_watchdog`.
Normal log gaps are up to ~2 min (checkpoint saves). To restart after a crash, resume from the newest
`step_*.pt` in `checkpoints/rion-4b-heal-c92/` with the same flags (`journalctl --user -u rion-heal-c92` shows the full command).

## To do

1. **When healing finishes:** read the post-heal autopilot's results and log them as **Cycle 98** in `docs/logs/TRAINING_LOG.md`.
2. **Waiting on the user's answer, do not start unasked:**
   - Cycle 99 three-seed recheck of the 4-layer looped model.
   - Downloading sherpa-onnx, pypdf or pytest (no third-party downloads without permission).
   - Ternary QAT after healing.

## Rules that are easy to forget

- **GPU pinning:** for the T2000 always use `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`.
  Plain `CUDA_VISIBLE_DEVICES=0` picks the PRO 2000, which healing is using.
- Never touch GPU 1 while healing runs. Don't edit `cycles/pretrain_500m.py` or `src/rion_transformer.py`.
- Cap risky runs with `systemd-run --user --scope -p MemoryMax=...`.
- Every code change: `scripts/bump_version.py`, a BUILD_LOG entry, and a UI rebuild if the UI changed.
- Ideas from other repos only, no copied code (Odysseus is AGPL-3.0).
- Never enter the sudo password. Don't commit unless asked (nothing from v0.10–0.12 is committed yet).
- Delete test data (memory cards, chats, localStorage) after testing.

## Latest work (v0.12.0)

- Sentence packing is the default context builder (`src/context_pack.py`): 500M accuracy 85.1% → 88.6% (Cycle 100).
- Long-term memory: "remember that …" or the Remember button saves a card to `Remembered/` (`src/memory_cards.py`); `/memsync`; Forget in Notes.
- Tests: `.venv/bin/python -m unittest discover -s tests` (42 tests, ~2 s, no GPU).
- Known: with no relevant notes the 500M sometimes invents an answer instead of saying it doesn't know.
- Details: `docs/plans/stolen_ideas.md` (round 2), TRAINING_LOG Cycles 99–100.

## Round 3 idea candidates

Ranked list (gems #25–33, timestamped 2026-12-10 12:16 EST) is in `docs/plans/futureplans.md` §10, Tier 7. Not yet researched or audited.

Versions: every change is a patch from 0.16.0 on (0.16.x). A minor bump only when Steve says so (new model generation). `bump_version.py` refuses minor/major without `--new-generation`.
