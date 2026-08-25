"""
audit_vault.py -- structural health report for the Obsidian vault (rion_memory/).

Mirrors run_vault_indexer.py's real scoping rules (SKIP_DIRS + any dir starting
with "." or "_") so "RAG-scoped" here means exactly what retrieval can see.

Checks: inventory, frontmatter coverage, broken/ambiguous [[wikilinks]], orphans,
stubs, duplicate titles, index coverage vs data/vault_index.pt, and encoding or
structural corruption.

Usage:
  python cycles/audit_vault.py
  python cycles/audit_vault.py --vault rion_memory --index data/vault_index.pt
  python cycles/audit_vault.py --json results/vault_audit.json
"""
import os
import re
import sys
import json
import argparse
from collections import Counter, defaultdict

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

# Must match run_vault_indexer.py:67
SKIP_DIRS = {".obsidian", "Attachments", "Templates"}

WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:[#|][^\]]*)?\]\]")
STUB_CHARS = 200


def in_rag_scope(rel_path):
    parts = rel_path.replace("\\", "/").split("/")[:-1]
    return not any(p.startswith((".", "_")) or p in SKIP_DIRS for p in parts)


def parse_frontmatter(text):
    """Return (dict_or_None, body). Mirrors the indexer's naive '---' fence split."""
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text  # unterminated fence -- corruption signal
    block, body = text[3:end], text[end + 4:]
    fm = {}
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        fm[k.strip()] = v.strip()
    return fm, body


def scan(vault):
    notes = {}
    for root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if not d.startswith((".", "_")) and d not in SKIP_DIRS] + \
                  [d for d in dirs if d.startswith((".", "_")) or d in SKIP_DIRS]
        for fn in files:
            if not fn.endswith(".md"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, vault)
            try:
                raw = open(full, encoding="utf-8").read()
                enc_err = None
            except UnicodeDecodeError as e:
                raw, enc_err = open(full, encoding="utf-8", errors="replace").read(), str(e)
            fm, body = parse_frontmatter(raw)
            notes[rel] = {
                "rel": rel, "stem": os.path.splitext(fn)[0], "raw": raw, "body": body,
                "fm": fm, "chars": len(body.strip()), "enc_err": enc_err,
                "scoped": in_rag_scope(rel),
                "links": [m.group(1).strip() for m in WIKILINK.finditer(raw)],
            }
    return notes


def main():
    ap = argparse.ArgumentParser(description="Audit the rion_memory vault")
    ap.add_argument("--vault", default="rion_memory")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--json", default=None, help="write full findings as JSON")
    ap.add_argument("--top", type=int, default=12, help="rows per finding table")
    args = ap.parse_args()

    notes = scan(args.vault)
    scoped = {r: n for r, n in notes.items() if n["scoped"]}
    out = lambda s="": print(s)

    out("=" * 72)
    out(f"VAULT AUDIT -- {args.vault}")
    out("=" * 72)

    # ---- 1. inventory -------------------------------------------------
    excluded = len(notes) - len(scoped)
    out(f"\n[1] INVENTORY")
    out(f"  total .md files      {len(notes)}")
    out(f"  RAG-scoped           {len(scoped)}")
    out(f"  excluded from RAG    {excluded}  (dirs starting with . or _, plus {sorted(SKIP_DIRS)})")
    bydir = Counter(os.path.dirname(r).replace("\\", "/").split("/")[0] or "(root)"
                    for r in scoped)
    out("  scoped notes by top-level dir:")
    for d, c in bydir.most_common():
        out(f"     {c:>4}  {d}")

    # ---- 2. frontmatter ----------------------------------------------
    has_fm = {r: n for r, n in scoped.items() if n["fm"]}
    no_fm = {r: n for r, n in scoped.items() if not n["fm"]}
    out(f"\n[2] FRONTMATTER  ({len(has_fm)}/{len(scoped)} = "
        f"{100*len(has_fm)/max(len(scoped),1):.1f}% have any)")
    keys = Counter(k for n in has_fm.values() for k in n["fm"])
    for k, c in keys.most_common(8):
        out(f"     {c:>4}  {k}")
    typed = sum(1 for n in scoped.values() if n["fm"] and "type" in n["fm"])
    out(f"  notes with a 'type' (used for filtered retrieval): {typed}/{len(scoped)}")
    if no_fm:
        out(f"  MISSING frontmatter -- {len(no_fm)} notes, e.g.:")
        bydir_nofm = Counter(os.path.dirname(r).replace("\\", "/") for r in no_fm)
        for d, c in bydir_nofm.most_common(args.top):
            out(f"     {c:>4}  {d or '(root)'}/")

    # ---- 3. wikilinks -------------------------------------------------
    by_stem = defaultdict(list)
    for r, n in notes.items():
        by_stem[n["stem"].lower()].append(r)
    broken, ambiguous, link_count = defaultdict(list), set(), 0
    for r, n in scoped.items():
        for l in n["links"]:
            link_count += 1
            tgt = l.split("/")[-1].strip().lower()
            if tgt not in by_stem:
                broken[l].append(r)
            elif len(by_stem[tgt]) > 1:
                ambiguous.add(l)
    out(f"\n[3] WIKILINKS  ({link_count} total, {len(broken)} distinct broken targets)")
    if broken:
        for tgt, srcs in sorted(broken.items(), key=lambda kv: -len(kv[1]))[:args.top]:
            out(f"     x [[{tgt}]]  <- {len(srcs)} note(s), e.g. {srcs[0]}")
    if ambiguous:
        out(f"  ambiguous (same filename in >1 dir): {len(ambiguous)}")
        for a in sorted(ambiguous)[:5]:
            out(f"     ? [[{a}]] -> {by_stem[a.split('/')[-1].lower()]}")

    # ---- 4. orphans ---------------------------------------------------
    linked = set()
    for n in notes.values():
        for l in n["links"]:
            for cand in by_stem.get(l.split("/")[-1].strip().lower(), []):
                linked.add(cand)
    orphans = [r for r in scoped if r not in linked]
    out(f"\n[4] ORPHANS  ({len(orphans)}/{len(scoped)} scoped notes have no inbound link)")
    bydir_orph = Counter(os.path.dirname(r).replace("\\", "/") for r in orphans)
    for d, c in bydir_orph.most_common(args.top):
        out(f"     {c:>4}  {d or '(root)'}/")

    # ---- 5. stubs / empties -------------------------------------------
    stubs = sorted([r for r, n in scoped.items() if n["chars"] < STUB_CHARS],
                   key=lambda r: scoped[r]["chars"])
    out(f"\n[5] THIN NOTES  ({len(stubs)} scoped notes under {STUB_CHARS} chars of body)")
    for r in stubs[:args.top]:
        out(f"     {scoped[r]['chars']:>5}c  {r}")

    # ---- 6. duplicate titles ------------------------------------------
    dupes = {s: rs for s, rs in by_stem.items()
             if len(rs) > 1 and any(in_rag_scope(r) for r in rs)}
    out(f"\n[6] DUPLICATE FILENAMES  ({len(dupes)} stems appear more than once)")
    for s, rs in sorted(dupes.items(), key=lambda kv: -len(kv[1]))[:args.top]:
        out(f"     {s}: {len(rs)}x")
        for r in rs[:3]:
            out(f"          {r}{'' if in_rag_scope(r) else '   (out of RAG scope)'}")

    # ---- 7. index coverage --------------------------------------------
    out(f"\n[7] INDEX COVERAGE  ({args.index})")
    try:
        import torch
        d = torch.load(args.index, map_location="cpu", weights_only=False)
        paths = set()
        n_chunks = 0

        def harvest(o):
            nonlocal n_chunks
            if isinstance(o, dict):
                for k in ("path", "source", "file", "rel"):
                    if k in o and isinstance(o[k], str):
                        paths.add(o[k].replace("\\", "/")); n_chunks += 1; return
                for v in o.values():
                    harvest(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    harvest(v)
        harvest(d)
        out(f"  chunk records with a path: {n_chunks}")
        out(f"  distinct files in index:   {len(paths)}")
        if paths:
            norm = {p.split("rion_memory/")[-1] for p in paths}
            missing = [r for r in scoped if r.replace("\\", "/") not in norm]
            leaked = [p for p in norm if not in_rag_scope(p)]
            out(f"  scoped notes NOT indexed:  {len(missing)}"
                f"{'  <-- re-index needed' if missing else ''}")
            for r in missing[:args.top]:
                out(f"       {r}")
            out(f"  out-of-scope files leaked into index: {len(leaked)}")
            for p in leaked[:5]:
                out(f"       {p}")
        else:
            out("  (index format exposes no per-chunk paths; skipping coverage diff)")
    except Exception as e:
        out(f"  could not read index: {type(e).__name__}: {e}")

    # ---- 8. corruption -------------------------------------------------
    enc = [r for r, n in notes.items() if n["enc_err"]]
    unterminated = [r for r, n in scoped.items()
                    if n["raw"].startswith("---") and n["fm"] == {}]
    nulls = [r for r, n in notes.items() if "\x00" in n["raw"]]
    out(f"\n[8] CORRUPTION")
    out(f"  encoding errors           {len(enc)}")
    out(f"  unterminated frontmatter  {len(unterminated)}")
    out(f"  NUL bytes                 {len(nulls)}")
    for r in (enc + unterminated + nulls)[:args.top]:
        out(f"       {r}")

    # ---- 9. mesh topology ---------------------------------------------
    # The vault is meant to be a context mesh: retrieval quality depends on
    # scoped notes linking to OTHER SCOPED notes. An edge into an excluded dir
    # (_fixtures, Templates...) is a dead edge -- it can never be traversed.
    adj = defaultdict(set)
    dead_edges = Counter()   # per source note
    dead_by_dir = Counter()  # per target dir
    live_edges = 0
    for r, n in scoped.items():
        for l in n["links"]:
            for tgt in by_stem.get(l.split("/")[-1].strip().lower(), []):
                if tgt == r:
                    continue
                if in_rag_scope(tgt):
                    adj[r].add(tgt); adj[tgt].add(r); live_edges += 1
                else:
                    dead_edges[r] += 1
                    dead_by_dir[os.path.dirname(tgt).replace("\\", "/")] += 1

    seen, components = set(), []
    for r in scoped:
        if r in seen:
            continue
        stack, comp = [r], []
        seen.add(r)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb); stack.append(nb)
        components.append(sorted(comp))
    components.sort(key=len, reverse=True)
    isolated = [c[0] for c in components if len(c) == 1]
    total_dead = sum(dead_edges.values())

    out(f"\n[9] MESH TOPOLOGY  (scoped-to-scoped graph)")
    out(f"  live edges (scoped -> scoped)   {live_edges}")
    out(f"  DEAD edges (scoped -> excluded) {total_dead}"
        f"{'   <-- unreachable by retrieval' if total_dead else ''}")
    if dead_by_dir:
        for d, c in dead_by_dir.most_common(5):
            out(f"       {c:>5}  -> {d}/")
    out(f"  mean live degree                {2*live_edges/max(len(scoped),1):.2f}")
    out(f"  connected components            {len(components)}")
    if components:
        out(f"  largest component               {len(components[0])}/{len(scoped)} "
            f"({100*len(components[0])/max(len(scoped),1):.1f}%)")
    out(f"  ISOLATED notes (0 live links)   {len(isolated)}")
    bydir_iso = Counter(os.path.dirname(r).replace("\\", "/") for r in isolated)
    for d, c in bydir_iso.most_common(args.top):
        out(f"       {c:>4}  {d or '(root)'}/")
    if len(components) > 1:
        out(f"  fragments (components 2..n):")
        for comp in components[1:args.top + 1]:
            if len(comp) > 1:
                out(f"       {len(comp):>3} notes: {comp[0]} ...")
    hubs = sorted(scoped, key=lambda r: -len(adj[r]))[:8]
    out("  top hubs by live degree:")
    for r in hubs:
        out(f"       {len(adj[r]):>4}  {r}")
    worst = [(dead_edges[r], r) for r in scoped if dead_edges[r] and not adj[r]]
    if worst:
        out(f"  notes whose links are ALL dead ({len(worst)}), worst first:")
        for c, r in sorted(worst, reverse=True)[:args.top]:
            out(f"       {c:>4} dead, 0 live   {r}")

    out("\n" + "=" * 72)

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({
                "total": len(notes), "scoped": len(scoped),
                "no_frontmatter": sorted(no_fm), "broken_links":
                    {k: v for k, v in broken.items()},
                "orphans": sorted(orphans), "stubs": stubs,
                "duplicate_stems": {k: v for k, v in dupes.items()},
                "encoding_errors": enc, "unterminated_frontmatter": unterminated,
            }, f, indent=2)
        out(f"JSON findings -> {args.json}")


if __name__ == "__main__":
    main()
