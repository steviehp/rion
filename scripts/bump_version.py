#!/usr/bin/env python3
"""Bump Rion's version and open a new BUILD_LOG.md entry.

    python scripts/bump_version.py patch "Fix the regenerate button"
    python scripts/bump_version.py minor --new-generation "Rion 8B"   # only when Steve says so
    (Every change is a patch: 0.16.0 -> 0.16.1.)
    python scripts/bump_version.py --show            # print the current version

Updates VERSION and src/webui/package.json, and inserts
"## vX.Y.Z (YYYY-MM-DD): title" + a placeholder bullet at the top of docs/logs/BUILD_LOG.md.
Fill in the bullets afterwards. See BUILD_LOG.md for when to use patch / minor / major.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = ROOT / "VERSION"
PKG = ROOT / "src" / "webui" / "package.json"
LOG = ROOT / "docs" / "logs" / "BUILD_LOG.md"
MARKER = "<!-- entries below;"


def bumped(cur: str, part: str) -> str:
    major, minor, patch = (int(x) for x in cur.split("."))
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", choices=["patch", "minor", "major"])
    ap.add_argument("title", nargs="?")
    ap.add_argument("--show", action="store_true", help="print the current version and exit")
    ap.add_argument("--new-generation", action="store_true",
                    help="allow minor/major: only when Steve starts a new model generation")
    a = ap.parse_args()

    cur = VERSION.read_text().strip()
    if a.show or not a.part:
        print(cur)
        return 0
    if not a.title:
        ap.error("give a short title, e.g. bump_version.py patch \"Fix X\"")
    if not re.fullmatch(r"\d+\.\d+\.\d+", cur):
        sys.exit(f"VERSION holds {cur!r}, expected X.Y.Z")

    if a.part != "patch" and not a.new_generation:
        sys.exit("Every change is a patch now (0.16.x). A minor bump is a new model generation and only Steve "
                 "starts one: pass --new-generation only when he says so.")
    new = bumped(cur, a.part)
    log = LOG.read_text()
    if f"## v{new} " in log:
        sys.exit(f"BUILD_LOG.md already has v{new}")
    i = log.find(MARKER)
    if i < 0:
        sys.exit("BUILD_LOG.md is missing the '<!-- entries below;' marker")
    i = log.index("\n", i) + 1
    entry = f"\n## v{new} ({dt.date.today().isoformat()}): {a.title}\n- TODO: what changed\n"
    LOG.write_text(log[:i] + entry + log[i:])

    VERSION.write_text(new + "\n")
    pkg = json.loads(PKG.read_text())
    pkg["version"] = new
    PKG.write_text(json.dumps(pkg, indent=2) + "\n")
    print(f"{cur} -> {new}  (now fill in the bullets in {LOG.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
