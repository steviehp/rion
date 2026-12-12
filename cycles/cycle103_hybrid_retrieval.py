"""Cycle 103: hybrid keyword + vector chunk retrieval (gem #25, idea from txtai; ideas only, no code).
CPU only, no model. Retrieval is replayed as served (route types, Cycle 89 per-entity budget, min-score 0.30).

For each BM25 weight w (rank = cosine + w * bm25 / max bm25; the reported score stays cosine):
  A. company bank (cycle 77, 350 questions with gold answers): gold answer in the top-3 chunks, and in the
     packed context at the real budget (316 tokens, sentence packing) -- what the model actually sees.
  B. note bank: "What is <title>?" for every non-company note: the right note in the top 3.
  C. the scorecard's vault and lookup questions: does the vault-then-web gate still decide right?

  python cycles/cycle103_hybrid_retrieval.py [--weights 0,0.1,0.2,0.3,0.5] [--json out.json]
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


def note_bank(r, companies_dir: str) -> list[dict]:
    """One question per non-company note with a real title: "What is <title>?" -> that note."""
    from src.context_pack import title_of
    files = sorted({m["file"] for m in r.metadata})
    comp = os.path.normpath(companies_dir)
    out = []
    for f in files:
        if os.path.normpath(f).startswith(comp) or "/companies/" in f or f.endswith("rion_persona.md"):
            continue
        t = title_of(f, [])
        if len(t) < 4 or re.fullmatch(r"\d\d[- ].*", t) or t.lower().endswith("index"):
            continue                                        # folder notes ("03 Knowledge") aren't questions
        out.append({"q": f"What is {t}?", "file": f})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--weights", default="0,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--title-w", type=float, default=0.0, help="103b: weight of the note-name match in keyword strength")
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--json", default=None)
    ap.add_argument("--glossary", action="store_true", help="v0.23.0 / gem #30: widen queries with other names for notes")
    ap.add_argument("--dreams", action="store_true", help="v0.24.0 / gem #20: add rion_memory/Dreams/ cards (not saved)")
    ap.add_argument("--show", type=int, default=0, help="print N note-bank questions hybrid fixes/breaks")
    args = ap.parse_args()

    import sentencepiece as spm
    import torch
    import cycle77_tst_ablation as c77
    with contextlib.redirect_stdout(io.StringIO()):
        from backend.run_rag import VaultRetriever, fit_context
    from src import lookup_gate
    from src.fact_lookup import FactStore, per_entity_search, route_types

    sp = spm.SentencePieceProcessor()
    sp.Load(str(ROOT / args.tokenizer))
    fs = FactStore(args.companies)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        r = VaultRetriever(args.index, torch.device("cpu"))
    if args.dreams:
        print(r.sync_cards(save=False))
    if args.glossary:
        r.enable_glossary()
        print(r.glossary.stats())
    bank = c77.build_qbank(args.companies, 95) + c77.build_hard_qbank(args.companies, 95, seed=0)
    notes = note_bank(r, args.companies)
    cases = [json.loads(l) for l in (ROOT / "tests/cases/scorecard.jsonl").read_text().splitlines() if l.strip()]
    gate = [c for c in cases if c["kind"] in ("vault", "lookup", "unknowable")]
    numbered = []
    for f in sorted({m["file"] for m in r.metadata}):
        mm = re.search(r"/((?:Decision|Lesson)-\d{3})-[^/]*\.md$", f)
        if mm:
            numbered.append({"q": f"What was {mm.group(1).replace('-', ' ')} about?", "file": f})
    print(f"D: {len(numbered)} 'What was Decision/Lesson 00N about?' questions")
    print(f"A: {len(bank)} company questions · B: {len(notes)} note questions · C: {len(gate)} gate questions\n")

    def retrieve(q, k=3):
        inc, exc = route_types(q, fs)
        ents = fs.entities_in(q)
        res = []
        if len(ents) >= 2:
            res = [x for x in per_entity_search(r, ents, FactStore.intent(q) or "", per=2,
                                                k_cap=max(k, 2 * len(ents)), types=inc, exclude_types=exc)
                   if x[2] >= args.min_score]
        if not res:
            res = r.keep(r.search(q, k=k, types=inc, exclude_types=exc), q, args.min_score)
        return res, [fs.display.get(e) or e for e in ents]

    FL = [args.min_score]

    out, per_w = {}, {}
    print(f"{'w':>5} {'floor':>5} | {'A gold@top3':>11} {'A gold@ctx316':>13} | {'B note@1':>8} {'B note@3':>8} | "
          f"{'C gate':>7} | {'D @3':>6}")
    runs = [(float(x), args.min_score) for x in args.weights.split(",") if x]
    for w, fl in runs:
        FL[0] = fl
        r.enable_bm25(w, title_w=args.title_w)
        a_top = a_ctx = 0
        for it in bank:
            res, ents = retrieve(it["q"])
            g = it["gold"].lower()
            a_top += any(g in t.lower() for t, _f, _s in res)
            ctx = fit_context(sp, res, 316, pack="sentences", question=it["q"], entities=ents) if res else ""
            a_ctx += g in ctx.lower()
        b1 = b3 = 0
        hits = []
        for it in notes:
            files = [f for _t, f, _s in r.keep(r.search(it["q"], k=3), it["q"], args.min_score)]
            b1 += bool(files) and files[0] == it["file"]
            b3 += it["file"] in files
            hits.append(it["file"] in files)
        c_ok = 0
        for c in gate:
            res = r.keep(r.search(c["q"], k=3), c["q"], args.min_score)
            where = lookup_gate.decide(c["q"], [t + " " + f for t, f, _s in res])[0]
            c_ok += (where == "vault") == (c["kind"] == "vault")
        d3 = sum(it["file"] in [f for _t, f, _s in r.keep(r.search(it["q"], k=3), it["q"], args.min_score)]
                 for it in numbered)
        row = {"floor": fl, "d_at3": d3 / max(len(numbered), 1), "a_top3": a_top / len(bank), "a_ctx316": a_ctx / len(bank), "b_at1": b1 / len(notes),
               "b_at3": b3 / len(notes), "c_gate": c_ok / len(gate)}
        out[f"{w}@{fl}"], per_w[(w, fl)] = row, hits
        print(f"{w:>5} {fl:>5} | {100 * row['a_top3']:>10.1f}% {100 * row['a_ctx316']:>12.1f}% | "
              f"{100 * row['b_at1']:>7.1f}% {100 * row['b_at3']:>7.1f}% | {c_ok:>3}/{len(gate)} | {d3:>2}/{len(numbered)}")

    if args.show:
        ws = list(per_w)                                  # first run vs last run
        base, best = per_w[ws[0]], per_w[ws[-1]]
        fixed = [n["q"] for n, a, b in zip(notes, base, best) if b and not a]
        broke = [n["q"] for n, a, b in zip(notes, base, best) if a and not b]
        print(f"\nfixed ({len(fixed)}): {fixed[:args.show]}\nbroke ({len(broke)}): {broke[:args.show]}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
