"""
cycle84_mesh_ops.py -- pilot: can the model be given write access to the mesh?

The proposal was to teach rion to create/link/unlink notes in the vault. The
risk is specific and severe: a wrong edge becomes retrievable context that
justifies the next wrong edge, so mesh errors are SELF-REINFORCING in a way a
wrong one-off answer is not. Cycle 82 showed the model will happily carry an
unrelated entity across turns, so "let it decide the links" is not safe on its
own.

This cycle pilots the split proposed instead: the model PROPOSES, deterministic
code DISPOSES (src/mesh_ops.py), and the parts a 500M is bad at -- validation,
consistency, remembering its own mistakes -- never depend on the model.

Three arms:

  --selftest   Exercise the dispatcher against a throwaway vault: closed
               vocabulary, existence checks, duplicate suppression, the
               grounding gate, journal + undo, and the tool-call parser.
               Includes the Cycle-82 case as an explicit negative: a
               Ferrari->Apple edge proposed while the retrieved context is about
               Apple must be REJECTED, not applied.

  --traces     The vault is its own labelled training set. Every existing
               wikilink between two scoped notes is a positive example of an
               edge worth having; random cross-directory pairs are negatives.
               Emits <tool name="link">source|relation|target</tool> traces in
               rion's native tool format for a later SFT pass.

  --audit      Report what typed relations already exist in the live vault, so
               the closed vocabulary can be checked against reality rather than
               invented.

Usage:
  python cycles/cycle84_mesh_ops.py --selftest
  python cycles/cycle84_mesh_ops.py --audit
  python cycles/cycle84_mesh_ops.py --traces --n 400 --out data/mesh_traces.jsonl
"""
import os
import re
import sys
import json
import random
import shutil
import tempfile
import argparse
from collections import Counter

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)
from src.mesh_ops import MeshOps, RELATIONS, parse_calls, dispatch


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------

def _tmp_vault():
    d = tempfile.mkdtemp(prefix="meshtest_")
    notes = {
        "Ferrari": "# Ferrari\n\nAn Italian maker of sports cars.\n",
        "Enzo-Ferrari": "# Enzo Ferrari\n\nFounder of Ferrari.\n",
        "Apple": "# Apple\n\nMaker of the iPhone.\n",
        "Steve-Jobs": "# Steve Jobs\n\nCo-founder of Apple.\n",
        "Lamborghini": "# Lamborghini\n\nAn Italian maker of sports cars.\n",
    }
    for name, body in notes.items():
        open(os.path.join(d, name + ".md"), "w", encoding="utf-8").write(body)
    return d


def selftest():
    v = _tmp_vault()
    try:
        mesh = MeshOps(vault=v, journal=os.path.join(v, "_j.jsonl"))
        ctx_ferrari = "Ferrari was founded in 1947 by Enzo Ferrari in Maranello."
        ctx_apple = "Apple was founded by Steve Jobs and makes the iPhone."

        # 1 closed vocabulary
        r = mesh.link("Ferrari", "Enzo-Ferrari", "was_started_by", context=ctx_ferrari)
        assert not r["ok"] and r["reason"] == "unknown_relation", r
        print("  [1] unknown relation rejected")

        # 2 existence
        r = mesh.link("Ferrari", "Nonexistent-Note", "founded_by", context=ctx_ferrari)
        assert not r["ok"] and r["reason"] == "no_such_target", r
        r = mesh.link("Ghost", "Ferrari", "founded_by", context=ctx_ferrari)
        assert not r["ok"] and r["reason"] == "no_such_source", r
        print("  [2] missing source/target rejected")

        # 3 THE CYCLE-82 CASE: an edge whose endpoints are not both grounded in
        #   the retrieved context is refused, no model judgement involved.
        r = mesh.link("Ferrari", "Apple", "competitor_of", context=ctx_apple)
        assert not r["ok"] and r["reason"] == "ungrounded", r
        print("  [3] ungrounded Ferrari->Apple edge rejected (the Cycle-82 case)")

        # 4 the happy path
        r = mesh.link("Ferrari", "Enzo-Ferrari", "founded_by", context=ctx_ferrari)
        assert r["ok"] and r["applied"], r
        assert ("founded_by", "Enzo-Ferrari") in mesh.edges("Ferrari"), mesh.edges("Ferrari")
        print("  [4] grounded edge applied and readable back")

        # 5 duplicate is a no-op, not a second line
        r = mesh.link("Ferrari", "Enzo-Ferrari", "founded_by", context=ctx_ferrari)
        assert r["ok"] and not r["applied"] and r["reason"] == "already_linked", r
        assert len(mesh.edges("Ferrari")) == 1, mesh.edges("Ferrari")
        print("  [5] duplicate edge suppressed")

        # 6 unlink, and unlinking what is not there
        r = mesh.unlink("Ferrari", "Enzo-Ferrari", "founded_by")
        assert r["ok"] and r["removed"] == 1, r
        assert mesh.edges("Ferrari") == [], mesh.edges("Ferrari")
        r = mesh.unlink("Ferrari", "Enzo-Ferrari", "founded_by")
        assert not r["ok"] and r["reason"] == "not_linked", r
        print("  [6] unlink works; unlinking a missing edge rejected")

        # 7 undo is a journal replay, not a judgement
        mesh.link("Ferrari", "Enzo-Ferrari", "founded_by", context=ctx_ferrari)
        mesh.link("Apple", "Steve-Jobs", "founded_by", context=ctx_apple)
        assert len(mesh.edges("Apple")) == 1
        undone = mesh.undo(1)
        assert undone and undone[0]["undid"] == "link", undone
        assert mesh.edges("Apple") == [], mesh.edges("Apple")
        assert mesh.edges("Ferrari") == [("founded_by", "Enzo-Ferrari")]
        print("  [7] undo reverted the last edit only, from the journal")

        # 8 journal survives and records what happened
        j = mesh.read_journal()
        assert j and all("op" in e and "ts" in e for e in j), j
        print(f"  [8] journal holds {len(j)} entries with timestamps")

        # 9 tool-call parsing in rion's native format
        calls = parse_calls(
            'sure <tool name="link">Ferrari|founded_by|Enzo-Ferrari</tool> and '
            '<tool name="unlink">Apple|founded_by|Steve-Jobs</tool>')
        assert calls == [("link", "Ferrari", "founded_by", "Enzo-Ferrari"),
                         ("unlink", "Apple", "founded_by", "Steve-Jobs")], calls
        assert parse_calls("no calls here") == []
        assert parse_calls('<tool name="link">malformed</tool>') == []
        print("  [9] tool-call parser handles valid, absent and malformed calls")

        # 10 dispatch end-to-end, mixed accept/reject in one model turn
        out = dispatch('<tool name="link">Ferrari|competitor_of|Lamborghini</tool>'
                       '<tool name="link">Ferrari|competitor_of|Apple</tool>',
                       mesh, context="Ferrari and Lamborghini both make Italian sports cars.")
        assert out[0]["ok"] and out[0]["applied"], out[0]
        assert not out[1]["ok"] and out[1]["reason"] == "ungrounded", out[1]
        print("  [10] dispatch applied the grounded call and refused the ungrounded one")

        # 11 dry-run touches nothing
        before = open(os.path.join(v, "Apple.md"), encoding="utf-8").read()
        mesh.link("Apple", "Steve-Jobs", "founded_by", context=ctx_apple, dry_run=True)
        assert open(os.path.join(v, "Apple.md"), encoding="utf-8").read() == before
        print("  [11] dry-run leaves the note byte-identical")

        print("  [selftest] ALL PASS")
    finally:
        shutil.rmtree(v, ignore_errors=True)


# ---------------------------------------------------------------------------
# audit: what typed relations does the live vault already carry?
# ---------------------------------------------------------------------------

def audit(args):
    mesh = MeshOps(vault=args.vault)
    mesh._index = mesh._build_index()
    typed, untyped_links, notes = Counter(), 0, 0
    for stem, path in mesh._index.items():
        notes += 1
        text = open(path, encoding="utf-8", errors="ignore").read()
        for rel, _tgt in re.findall(r"^-\s*([a-z_]+)\s*::\s*\[\[", text, re.M):
            typed[rel] += 1
        untyped_links += len(re.findall(r"\[\[", text))
    print(f"vault: {notes} notes")
    print(f"  plain [[wikilinks]]      {untyped_links}")
    print(f"  typed `rel :: [[x]]`     {sum(typed.values())}")
    if typed:
        for rel, n in typed.most_common():
            mark = "" if rel in RELATIONS else "   <-- not in RELATIONS"
            print(f"      {n:>5}  {rel}{mark}")
    else:
        print("      (none yet -- the mesh is entirely untyped today)")
    print(f"\n  closed vocabulary ({len(RELATIONS)}): {', '.join(sorted(RELATIONS))}")


# ---------------------------------------------------------------------------
# traces: the vault is its own labelled set
# ---------------------------------------------------------------------------

# Directory -> the relation an edge into it most likely represents. Deliberately
# conservative: only pairs we can label from structure get a typed relation, the
# rest fall back to relates_to.
def infer_relation(src_path, tgt_path):
    s, t = src_path.replace("\\", "/"), tgt_path.replace("\\", "/")
    if "/companies/" in s and "/companies/" in t:
        return "competitor_of"
    if "/companies/" in t and "/04-Concepts/" in s:
        return "relates_to"
    if "/01-People/" in t or "/09-Relationships/" in t:
        return "created_by"
    if "/04-Concepts/" in t:
        return "relates_to"
    if "/03-Knowledge/" in t and "/03-Knowledge/" not in s:
        return "instance_of"
    return "relates_to"


def traces(args):
    mesh = MeshOps(vault=args.vault)
    mesh._index = mesh._build_index()
    rng = random.Random(args.seed)

    # positives: existing edges between two resolvable, RAG-scoped notes
    pos = []
    for stem, path in mesh._index.items():
        p = path.replace("\\", "/")
        if any(seg.startswith(("_", ".")) for seg in p.split("/")):
            continue
        text = open(path, encoding="utf-8", errors="ignore").read()
        src = os.path.basename(path)[:-3]
        for tgt in re.findall(r"\[\[([^\]|#]+)", text):
            tp = mesh.resolve(tgt)
            if not tp:
                continue
            tpn = tp.replace("\\", "/")
            if any(seg.startswith(("_", ".")) for seg in tpn.split("/")):
                continue          # skip edges into _fixtures: not retrievable
            if os.path.basename(tp)[:-3] == src:
                continue
            pos.append((src, infer_relation(p, tpn), os.path.basename(tp)[:-3]))
    rng.shuffle(pos)
    pos = pos[:args.n]

    # negatives: pairs with no existing edge, drawn from different directories
    all_notes = [(os.path.basename(p)[:-3], p.replace("\\", "/"))
                 for p in mesh._index.values()
                 if not any(s.startswith(("_", ".")) for s in p.replace("\\", "/").split("/"))]
    existing = {(s, t) for s, _r, t in pos}
    neg, guard = [], 0
    while len(neg) < args.n // 2 and guard < args.n * 40:
        guard += 1
        (a, pa), (b, pb) = rng.sample(all_notes, 2)
        if a == b or (a, b) in existing:
            continue
        if os.path.dirname(pa) == os.path.dirname(pb):
            continue
        neg.append((a, infer_relation(pa, pb), b))

    rows = ([{"label": 1, "call": f'<tool name="link">{s}|{r}|{t}</tool>',
              "source": s, "relation": r, "target": t} for s, r, t in pos]
            + [{"label": 0, "call": f'<tool name="link">{s}|{r}|{t}</tool>',
                "source": s, "relation": r, "target": t} for s, r, t in neg])
    rng.shuffle(rows)

    rel_counts = Counter(r["relation"] for r in rows if r["label"] == 1)
    print(f"positives (existing scoped edges): {len(pos)}")
    for rel, n in rel_counts.most_common():
        print(f"    {n:>5}  {rel}")
    print(f"negatives (cross-directory non-edges): {len(neg)}")
    print(f"total traces: {len(rows)}")
    print(f"\nsample:\n  POS {rows and next(r['call'] for r in rows if r['label']==1)}")
    print(f"  NEG {next(r['call'] for r in rows if r['label']==0)}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"\nSaved -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description="Pilot: model-proposed mesh edits")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--traces", action="store_true")
    ap.add_argument("--vault", default="rion_memory")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.audit:
        audit(args)
    elif args.traces:
        traces(args)
    else:
        ap.error("pass --selftest, --audit or --traces")


if __name__ == "__main__":
    main()
