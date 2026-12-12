"""Cycle 104: does retrieval do better on the Mouth's cleaned query, as served, or on the raw question?
CPU only, no model. Same banks as Cycle 103 (A company gold answers, B "What is <title>?", C gate, D numbered
notes), but each question is retrieved three ways:

  raw      the question as typed (what Cycle 103 measured; served from v0.16.6)
  mouth    Mouth.search_query: only the vault names found in the question -- served up to v0.16.5
           ("Who founded the maker of the Model T?" -> "Model")
  served   v0.16.9: the question, except about-me questions keep the Mouth's "Rion"

  python cycles/cycle104_mouth_query.py [--json out.json] [--show N]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "cycles")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--json", default=None)
    ap.add_argument("--show", type=int, default=0, help="print N B/D questions that change between modes")
    args = ap.parse_args()

    import sentencepiece as spm
    import torch
    import cycle77_tst_ablation as c77
    from cycle103_hybrid_retrieval import note_bank
    with contextlib.redirect_stdout(io.StringIO()):
        from backend import run_rag
        from backend.run_rag import VaultRetriever, fit_context
    from src import lookup_gate, mouth
    from src.fact_lookup import FactStore, per_entity_search, route_types

    sp = spm.SentencePieceProcessor()
    sp.Load(str(ROOT / args.tokenizer))
    fs = FactStore(args.companies)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        r = VaultRetriever(args.index, torch.device("cpu"))
    r.enable_bm25(run_rag.BM25_WEIGHT, title_w=run_rag.TITLE_WEIGHT)
    # PageRank (Cycle 91) stays off: run_rag never enables it

    bank = c77.build_qbank(args.companies, 95) + c77.build_hard_qbank(args.companies, 95, seed=0)
    notes = note_bank(r, args.companies)
    cases = [json.loads(l) for l in (ROOT / "tests/cases/scorecard.jsonl").read_text().splitlines() if l.strip()]
    gate = [c for c in cases if c["kind"] in ("vault", "lookup", "unknowable")]
    numbered = []
    for f in sorted({m["file"] for m in r.metadata}):
        mm = re.search(r"/((?:Decision|Lesson)-\d{3})-[^/]*\.md$", f)
        if mm:
            numbered.append({"q": f"What was {mm.group(1).replace('-', ' ')} about?", "file": f})

    m = mouth.Mouth()
    cache = {}

    def query(q, mode):
        if mode == "raw":
            return q
        if (q, mode) not in cache:
            t = m.parse(q)
            cache[q, mode] = t.get("search_query") or q
            if mode == "served":
                cache[q, mode] = (t.get("search_query") if t.get("about_me") else None) or t.get("clean") or q
        return cache[q, mode]

    def retrieve(q, sq, k=3):
        """As served: the per-entity budget keys off the question, the flat search uses the query."""
        inc, exc = route_types(q, fs)
        ents = fs.entities_in(q)
        res = []
        if len(ents) >= 2:
            res = [x for x in per_entity_search(r, ents, FactStore.intent(q) or "", per=2,
                                                k_cap=max(k, 2 * len(ents)), types=inc, exclude_types=exc)
                   if x[2] >= args.min_score]
        if not res:
            res = r.keep(r.search(sq, k=k, types=inc, exclude_types=exc), sq, args.min_score)
        return res, [fs.display.get(e) or e for e in ents]

    print(f"A: {len(bank)} · B: {len(notes)} · C: {len(gate)} · D: {len(numbered)}\n")
    print(f"{'mode':>7} | {'A gold@3':>8} {'A ctx316':>8} | {'B @1':>6} {'B @3':>6} | {'C gate':>6} | {'D @3':>5}")
    out, hits = {}, {}
    items = notes + numbered
    for mode in ("raw", "mouth", "served"):
        a_top = a_ctx = 0
        for it in bank:
            res, ents = retrieve(it["q"], query(it["q"], mode))
            g = it["gold"].lower()
            a_top += any(g in t.lower() for t, _f, _s in res)
            ctx = fit_context(sp, res, 316, pack="sentences", question=it["q"], entities=ents) if res else ""
            a_ctx += g in ctx.lower()
        b1 = 0
        hb = []
        for j, it in enumerate(items):
            sq = query(it["q"], mode)
            files = [f for _t, f, _s in r.keep(r.search(sq, k=3), sq, args.min_score)]
            hb.append(it["file"] in files)
            if j < len(notes):
                b1 += bool(files) and files[0] == it["file"]
        b3, d3 = sum(hb[:len(notes)]), sum(hb[len(notes):])
        c_ok = 0
        for c in gate:
            sq = query(c["q"], mode)
            res = r.keep(r.search(sq, k=3), sq, args.min_score)
            where = lookup_gate.decide(c["q"], [t + " " + f for t, f, _s in res])[0]
            c_ok += (where == "vault") == (c["kind"] == "vault")
        row = dict(a_top3=a_top / len(bank), a_ctx=a_ctx / len(bank), b1=b1 / len(notes), b3=b3 / len(notes),
                   c=f"{c_ok}/{len(gate)}", d3=f"{d3}/{len(numbered)}")
        out[mode], hits[mode] = row, hb
        print(f"{mode:>7} | {row['a_top3']:8.1%} {row['a_ctx']:8.1%} | {row['b1']:6.1%} {row['b3']:6.1%} | "
              f"{row['c']:>6} | {row['d3']:>5}", flush=True)

    if args.show:
        for a, b in (("mouth", "served"),):
            diff = [(i, hits[a][i], hits[b][i]) for i in range(len(items)) if hits[a][i] != hits[b][i]]
            print(f"\n{a} -> {b}: {sum(1 for _i, x, y in diff if y)} fixed, {sum(1 for _i, x, y in diff if x)} broken")
            for i, x, y in diff[: args.show]:
                q = items[i]["q"]
                print(f"  {'FIX  ' if y else 'BREAK'} {q!r}  [{query(q, a)!r} -> {query(q, b)!r}]")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
