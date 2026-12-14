# Rion: notes for Claude

## Versioning and the build log (always)
Every change to Rion's code, app or tooling gets a version bump and a build-log entry, in the same piece of work:

1. `python scripts/bump_version.py minor|patch "Short title"` (from v0.16.4 on):
   - `minor` for a new feature or new ability (0.16.4 -> 0.17.0).
   - `patch` for a bug fix, a test fix or a small tweak (0.17.0 -> 0.17.1).
   - Major (1.0) is the first real release, only when Steve says so; the script refuses it without `--release`.
2. Replace the `TODO` bullet that the script adds to the top of `docs/logs/BUILD_LOG.md` with plain bullets saying what changed.
3. Every so often, and whenever a change alters what Rion does or how to run it, update `README.md` (the turn diagram, project layout, quick start, key results).
4. If the web UI changed, rebuild it (`cd frontend && npm run build`). Settings → About shows the version and the latest entries.

Changes that only touch docs or logs don't need a bump. Research and training results go in `docs/logs/TRAINING_LOG.md` (cycles). The build log only lists what changed in the build.

## What a Cycle is (from 2026-12-13)
A Cycle (`Cycle N` in `docs/logs/TRAINING_LOG.md`) is only an add-on: an idea that might make the harness or the model better, tested against what Rion does now.
- It needs an idea, a baseline (what Rion has now) and a test.
- It ends in a plain verdict: good (keep it or make it the default), bad (cut it), or a tie (leave it opt-in or cut it).
- Bug passes, reviews, refactors and features built without a test are not Cycles. They go in the build log with a version bump.
