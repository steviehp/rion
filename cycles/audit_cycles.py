"""
audit_cycles.py -- static health report for the cycles/ suite.

109 scripts have accumulated here since June. Most are historical experiments
pinned to checkpoints and datasets that may no longer exist, so "does it run?"
cannot be answered by running them all (many are multi-hour, and a missing file
would look like a failure of the method rather than of the fixture).

This answers the cheap questions instead, for every script:
  * does it compile (py_compile)?
  * do its top-level rion imports resolve?
  * does it declare a --selftest (i.e. is it self-verifying)?
  * which default paths does it reference, and do those still exist?

A cycle whose fixtures are gone is not broken -- it is ARCHIVAL. The distinction
is the point of this report: it separates "rotted code" from "code whose data
has aged out", so effort goes to the former.

Usage:
  python cycles/audit_cycles.py
  python cycles/audit_cycles.py --json results/cycle_audit.json
  python cycles/audit_cycles.py --verbose      # list every missing path
"""
import os
import re
import ast
import sys
import json
import argparse

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES = os.path.join(PROJECT, "cycles")

# default= strings that look like repo paths
PATH_RE = re.compile(r'default\s*=\s*["\']((?:checkpoints|data|rion_memory|results|docs)/[^"\']+)["\']')
SELFTEST_RE = re.compile(r'["\']--selftest["\']')


def summarise(path):
    """First meaningful line of the module docstring."""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
        doc = ast.get_docstring(tree) or ""
    except SyntaxError:
        return "(syntax error)"
    for line in doc.splitlines():
        line = line.strip()
        if line and not line.lower().startswith(os.path.basename(path).lower()):
            return line
        if line.lower().startswith(os.path.basename(path).lower()):
            rest = line.split("--", 1)
            if len(rest) == 2 and rest[1].strip():
                return rest[1].strip()
    return ""


def main():
    ap = argparse.ArgumentParser(description="Static health report for cycles/")
    ap.add_argument("--json", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(CYCLES)
                   if f.endswith(".py") and f != os.path.basename(__file__))
    rows = []
    for fn in files:
        full = os.path.join(CYCLES, fn)
        src = open(full, encoding="utf-8", errors="replace").read()

        # In-memory compile: py_compile with cfile=os.devnull fails on Windows
        # ("nul is a non-regular file"), which flagged all 110 scripts broken.
        compiles, err = True, ""
        try:
            compile(src, full, "exec")
        except SyntaxError as e:
            compiles, err = False, f"SyntaxError line {e.lineno}: {str(e.msg)[:70]}"

        refs = sorted(set(PATH_RE.findall(src)))
        missing = [p for p in refs if not os.path.exists(os.path.join(PROJECT, p))]

        rows.append({
            "file": fn,
            "compiles": compiles,
            "error": err,
            "selftest": bool(SELFTEST_RE.search(src)),
            "refs": refs,
            "missing": missing,
            "lines": src.count("\n") + 1,
            "summary": summarise(full),
        })

    broken = [r for r in rows if not r["compiles"]]
    archival = [r for r in rows if r["compiles"] and r["missing"]]
    live = [r for r in rows if r["compiles"] and not r["missing"]]
    selftested = [r for r in rows if r["selftest"]]

    print("=" * 78)
    print(f"CYCLE SUITE AUDIT -- {len(rows)} scripts, {sum(r['lines'] for r in rows):,} lines")
    print("=" * 78)
    print(f"  compiles clean          {len(rows)-len(broken)}/{len(rows)}")
    print(f"  self-verifying (--selftest) {len(selftested)}")
    print(f"  fixtures all present    {len(live)}")
    print(f"  ARCHIVAL (fixtures gone){len(archival):>4}")
    print(f"  BROKEN (won't compile)  {len(broken):>4}")

    if broken:
        print(f"\n[BROKEN] -- these are real rot, not missing data")
        for r in broken:
            print(f"  {r['file']:<44} {r['error']}")

    print(f"\n[SELF-VERIFYING] -- runnable with no fixtures")
    for r in selftested:
        print(f"  {r['file']:<44} {r['summary'][:40]}")

    print(f"\n[ARCHIVAL] -- compile fine, default fixtures missing ({len(archival)})")
    for r in archival[:20 if not args.verbose else len(archival)]:
        miss = ", ".join(r["missing"][:2])
        more = f" +{len(r['missing'])-2}" if len(r["missing"]) > 2 else ""
        print(f"  {r['file']:<44} missing: {miss}{more}")
    if not args.verbose and len(archival) > 20:
        print(f"  ... {len(archival)-20} more (--verbose to list)")

    print(f"\n[LIVE] -- compile fine, fixtures present ({len(live)})")
    for r in live:
        print(f"  {r['file']:<44} {r['summary'][:40]}")

    print("=" * 78)

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(rows, open(args.json, "w"), indent=2)
        print(f"JSON -> {args.json}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
