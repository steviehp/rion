"""
add_descriptions.py  --  Phase 1 (P1, progressive disclosure) one-off migration.

Adds a one-line `description:` field to the YAML frontmatter of every note in
rion_memory/ that lacks one. The description is derived deterministically from the
note body (no model call): the first sentence under a "## Summary" heading if present,
otherwise the first non-heading prose line of reasonable length. Truncated to ~120 chars.

Idempotent: notes that already have `description:` are skipped. Re-running changes 0 files.
Only touches notes that already have a frontmatter block (--- ... ---); others are
reported and skipped so we never invent structure.

Usage:
    python scripts/add_descriptions.py --dry-run     # report only
    python scripts/add_descriptions.py               # write changes
"""

import re
import sys
from pathlib import Path

VAULT_DIR = Path(__file__).parent.parent / "rion_memory"
MAX_LEN = 120


def split_frontmatter(text):
    """Return (frontmatter_lines, body) or (None, text) if no frontmatter block."""
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 3)
    if end == -1:
        return None, text
    fm = text[3:end].strip("\n")
    rest = text[end + 4:]  # skip "\n---"
    return fm.splitlines(), rest


def has_description(fm_lines):
    return any(re.match(r"\s*description\s*:", ln) for ln in fm_lines)


def derive_description(body):
    lines = body.splitlines()
    # Prefer the first sentence after a "## Summary" heading
    for i, ln in enumerate(lines):
        if ln.strip().lower().startswith("## summary"):
            for nxt in lines[i + 1:]:
                s = nxt.strip()
                if s and not s.startswith("#"):
                    return first_sentence(s)
            break
    # Fallback: first non-heading prose line of reasonable length (skip one-word
    # lines, list items, table rows, and bare wikilinks)
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("- ") or s.startswith("|"):
            continue
        if len(s) < 15:
            continue
        return first_sentence(s)
    return ""


def first_sentence(s):
    s = re.sub(r"\[\[([^\]|]+)(\|[^\]]+)?\]\]", r"\1", s)  # strip wikilink syntax
    s = re.sub(r"[*_`]", "", s)                            # strip md emphasis
    m = re.match(r"(.+?[.!?])(\s|$)", s)
    out = (m.group(1) if m else s).strip()
    if len(out) > MAX_LEN:
        out = out[: MAX_LEN - 1].rsplit(" ", 1)[0] + "…"
    return out


def yaml_quote(s):
    if re.search(r'[:#\[\]{}"\']', s):
        return '"' + s.replace('"', "'") + '"'
    return s


def process(path, dry_run):
    text = path.read_text(encoding="utf-8", errors="ignore")
    fm_lines, body = split_frontmatter(text)
    if fm_lines is None:
        return "no-frontmatter"
    if has_description(fm_lines):
        return "skip"
    desc = derive_description(body)
    if not desc:
        return "no-desc-derivable"
    insert_at = 0
    for i, ln in enumerate(fm_lines):
        if re.match(r"\s*type\s*:", ln):
            insert_at = i + 1
            break
    new_fm = fm_lines[:insert_at] + [f"description: {yaml_quote(desc)}"] + fm_lines[insert_at:]
    new_text = "---\n" + "\n".join(new_fm) + "\n---" + body
    if not dry_run:
        tmp = path.parent / (path.name + ".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        tmp.replace(path)
    return f"add: {desc}"


def main():
    dry_run = "--dry-run" in sys.argv
    if not VAULT_DIR.exists():
        print(f"Vault not found: {VAULT_DIR}")
        sys.exit(1)
    counts = {}
    for p in sorted(VAULT_DIR.rglob("*.md")):
        if ".obsidian" in p.parts or p.name.endswith(".tmp"):
            continue
        result = process(p, dry_run)
        key = result.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
        rel = p.relative_to(VAULT_DIR)
        if result.startswith("add"):
            print(f"[ADD ] {rel}  ->  {result[5:]}")
        elif result in ("no-frontmatter", "no-desc-derivable"):
            print(f"[WARN] {rel}  ({result})")
    print("\n--- summary ---")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    if dry_run:
        print("\n(dry run - no files written)")


if __name__ == "__main__":
    main()
