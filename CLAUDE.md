# Rion: notes for Claude

## Versioning and the build log (always)
Every change to Rion's code, app or tooling gets a version bump and a build-log entry, in the same piece of work:

1. `python scripts/bump_version.py patch|minor|major "Short title"`
   - patch: a fix or tweak;
   - minor: a new feature, or a cycle result that changes a default;
   - major: a breaking change, or 1.0.
2. Replace the `TODO` bullet that the script adds to the top of `docs/logs/BUILD_LOG.md` with plain bullets saying what changed.
3. If the web UI changed, rebuild it (`cd src/webui && npm run build`). Settings → About shows the version and the latest entries.

Changes that only touch docs or logs don't need a bump. Research and training results go in `docs/logs/TRAINING_LOG.md` (cycles). The build log only lists what changed in the build.
