# Rion: notes for Claude

## Versioning and the build log (always)
Every change to Rion's code, app or tooling gets a version bump and a build-log entry, in the same piece of work:

1. `python scripts/bump_version.py minor|patch "Short title"` (from v0.16.4 on):
   - `minor` for a new feature or new ability (0.16.4 -> 0.17.0).
   - `patch` for a bug fix, a test fix or a small tweak (0.17.0 -> 0.17.1).
   - Major (1.0) is the first real release, only when Steve says so; the script refuses it without `--release`.
2. Replace the `TODO` bullet that the script adds to the top of `docs/logs/BUILD_LOG.md` with plain bullets saying what changed.
3. Every so often, and whenever a change alters what Rion does or how to run it, update `README.md` (the turn diagram, project layout, quick start, key results).
4. If the web UI changed, rebuild it (`cd src/webui && npm run build`). Settings → About shows the version and the latest entries.

Changes that only touch docs or logs don't need a bump. Research and training results go in `docs/logs/TRAINING_LOG.md` (cycles). The build log only lists what changed in the build.
