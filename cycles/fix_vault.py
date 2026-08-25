"""
fix_vault.py -- apply the repairs identified by cycles/audit_vault.py.

Three independent fixes, each idempotent and each with a --dry-run preview:

  --frontmatter  Backfill YAML frontmatter on company notes that lack it, parsed
                 from their existing "## Facts" block. Schema matches the ten
                 notes that already have it (Suno.md is the reference).
                 Why: untyped notes can't be type-filtered by VaultRetriever,
                 and the company notes are exactly what the cycle79 gauntlet
                 queries (founded / founder / hq).

  --mesh         Add companies that exist as notes but are absent from the
                 03-Knowledge/Companies.md index, inserted alphabetically into
                 the matching industry section. Those notes are otherwise
                 ISOLATED in the mesh (zero live links), so retrieval can never
                 arrive at them by traversal.

  --decisions    Merge 06-Decisions/ into 05-Decisions/ and resolve the duplicate
                 "Decision-001". Wikilinks resolve by filename, not path, so the
                 move alone breaks nothing; the rename rewrites inbound links.

Usage:
  python cycles/fix_vault.py --all --dry-run
  python cycles/fix_vault.py --all
  python run_vault_indexer.py --vault rion_memory --output data/vault_index.pt
"""
import os
import re
import sys
import shutil
import argparse

VAULT = "rion_memory"
COMPANIES_DIR = os.path.join(VAULT, "03-Knowledge", "companies")
HUB = os.path.join(VAULT, "03-Knowledge", "Companies.md")
DEC_SRC = os.path.join(VAULT, "06-Decisions")
DEC_DST = os.path.join(VAULT, "05-Decisions")

# "- Key: value" inside the ## Facts block -> frontmatter key
FACT_MAP = {
    "industry": "industry",
    "founded": "founded",
    "founders": "founders",
    "headquarters": "headquarters",
    "known for": "known_for",
}
FIELD_ORDER = ["industry", "founded", "founders", "headquarters", "known_for"]

RENAME_FROM = "Decision-001-C-Suite-Architecture"
RENAME_TO = "Decision-006-C-Suite-Architecture"


def read(p):
    return open(p, encoding="utf-8").read()


def write(p, s, dry):
    if dry:
        return
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def yaml_scalar(v):
    """Quote only when YAML would otherwise mis-parse the value."""
    v = v.strip()
    if not v:
        return None
    if re.search(r":\s", v) or v[0] in "[]{}&*!|>%@`\"'#" or v.endswith(":"):
        return '"' + v.replace('"', '\\"') + '"'
    return v


def parse_facts(text):
    """Pull the '## Facts' bullet list into a dict."""
    m = re.search(r"^##\s+Facts\s*$(.*?)(?=^##\s|\Z)", text, re.M | re.S)
    if not m:
        return {}
    out = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line.startswith("- ") or ":" not in line:
            continue
        k, v = line[2:].split(":", 1)
        key = FACT_MAP.get(k.strip().lower())
        if key:
            val = yaml_scalar(v)
            if val:
                out[key] = val
    return out


def fix_frontmatter(dry):
    changed, skipped, failed = [], 0, []
    for fn in sorted(os.listdir(COMPANIES_DIR)):
        if not fn.endswith(".md"):
            continue
        path = os.path.join(COMPANIES_DIR, fn)
        text = read(path)
        if text.startswith("---"):
            skipped += 1
            continue
        facts = parse_facts(text)
        if "founded" not in facts and "industry" not in facts:
            failed.append(fn)
            continue
        lines = ["---", "type: company"]
        lines += [f"{k}: {facts[k]}" for k in FIELD_ORDER if k in facts]
        lines += ["---", ""]
        write(path, "\n".join(lines) + text, dry)
        changed.append(fn)
    print(f"[frontmatter] added: {len(changed)}   already had it: {skipped}   "
          f"unparseable: {len(failed)}")
    for fn in failed:
        print(f"   ! could not parse ## Facts: {fn}")
    if changed:
        print(f"   e.g. {', '.join(changed[:6])}{' ...' if len(changed) > 6 else ''}")
    return len(changed)


def fix_mesh(dry):
    """Insert company notes missing from the hub index into their section."""
    hub = read(HUB)
    have = {m.lower() for m in re.findall(r"^- \[\[([^\]|]+)", hub, re.M)}
    missing = []
    for fn in sorted(os.listdir(COMPANIES_DIR)):
        if not fn.endswith(".md"):
            continue
        stem = fn[:-3]
        if stem.lower() in have:
            continue
        text = read(os.path.join(COMPANIES_DIR, fn))
        facts = parse_facts(text)
        missing.append((stem, facts.get("industry", "").strip('"')))
    if not missing:
        print("[mesh] hub index already complete")
        return 0

    # Map each missing note to an existing "### Section" by industry keyword.
    sections = re.findall(r"^### (.+)$", hub, re.M)

    def pick_section(industry):
        ind = industry.lower()
        for s in sections:
            for word in re.split(r"[,&]| and ", s.lower()):
                w = word.strip()
                if len(w) > 4 and (w in ind or ind.split()[0] in w):
                    return s
        return None

    added = 0
    for stem, industry in missing:
        sec = pick_section(industry)
        if sec is None:
            print(f"   ! no section matched industry {industry!r} for {stem}")
            continue
        block = re.search(rf"^### {re.escape(sec)}$\n(.*?)(?=^###|\Z)", hub, re.M | re.S)
        body = block.group(1)
        entries = re.findall(r"^- \[\[.*$", body, re.M)
        new = f"- [[{stem}]]"
        merged = sorted(entries + [new], key=lambda e: e.lower())
        newbody = body
        for old, repl in zip(entries, merged[:len(entries)]):
            pass  # rebuild wholesale instead of pairwise
        newbody = re.sub(r"(?:^- \[\[.*$\n?)+", "\n".join(merged) + "\n", body,
                         count=1, flags=re.M)
        hub = hub[:block.start(1)] + newbody + hub[block.end(1):]
        added += 1
    write(HUB, hub, dry)
    print(f"[mesh] added {added} missing companies to {os.path.basename(HUB)}: "
          f"{', '.join(s for s, _ in missing)}")
    return added


def fix_decisions(dry):
    if not os.path.isdir(DEC_SRC):
        print("[decisions] 06-Decisions/ already merged")
        return 0
    moved = []
    for fn in sorted(os.listdir(DEC_SRC)):
        if not fn.endswith(".md"):
            continue
        src, dst = os.path.join(DEC_SRC, fn), os.path.join(DEC_DST, fn)
        if os.path.exists(dst):
            print(f"   ! target exists, skipping: {fn}")
            continue
        if not dry:
            shutil.move(src, dst)
        moved.append(fn)

    # Resolve the duplicate 001: 001/002/003/004/005 is a complete sequence
    # once C-Suite-Architecture (the collider) moves to 006.
    old_path = os.path.join(DEC_DST, RENAME_FROM + ".md")
    renamed = False
    if os.path.exists(old_path):
        if not dry:
            shutil.move(old_path, os.path.join(DEC_DST, RENAME_TO + ".md"))
        renamed = True

    rewrites = 0
    if renamed:
        for root, dirs, files in os.walk(VAULT):
            dirs[:] = [d for d in dirs if d != ".obsidian"]
            for fn in files:
                if not fn.endswith(".md"):
                    continue
                p = os.path.join(root, fn)
                t = read(p)
                if RENAME_FROM in t:
                    write(p, t.replace(RENAME_FROM, RENAME_TO), dry)
                    rewrites += 1

    if not dry and os.path.isdir(DEC_SRC) and not os.listdir(DEC_SRC):
        os.rmdir(DEC_SRC)
    print(f"[decisions] moved {len(moved)} notes 06->05; "
          f"renamed {RENAME_FROM} -> {RENAME_TO} ({renamed}); "
          f"rewrote links in {rewrites} file(s)")
    return len(moved) + rewrites


def main():
    ap = argparse.ArgumentParser(description="Apply vault repairs")
    ap.add_argument("--frontmatter", action="store_true")
    ap.add_argument("--mesh", action="store_true")
    ap.add_argument("--decisions", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not (a.frontmatter or a.mesh or a.decisions or a.all):
        ap.error("pick at least one of --frontmatter / --mesh / --decisions / --all")
    if a.dry_run:
        print("*** DRY RUN -- no files written ***")
    n = 0
    if a.all or a.frontmatter:
        n += fix_frontmatter(a.dry_run)
    if a.all or a.mesh:
        n += fix_mesh(a.dry_run)
    if a.all or a.decisions:
        n += fix_decisions(a.dry_run)
    print(f"\n{'would change' if a.dry_run else 'changed'} {n} item(s).")
    if n and not a.dry_run:
        print("Re-index:  python run_vault_indexer.py --vault rion_memory "
              "--output data/vault_index.pt")


if __name__ == "__main__":
    main()
