"""Cycle 111: judge each retrieved note against the question's own scores, not a fixed 0.30 cutoff.

Idea (from volatility-normalised features in trading): a cosine of 0.38 means different things for different
questions. A vague question scores 0.40 on junk; a precise one can score 0.35 on the right note. So keep a chunk
when it stands out from THIS question's spread of scores, instead of when it clears one number for everyone.

Gates compared (the note-name rule from Cycle 103b stays on in all of them):
  fixed T       keep cosine >= T (served: 0.30)
  rel D         keep cosine >= top1 - D, and >= 0.20
  z Z           keep (cosine - mean) / std >= Z over the question's top-50 scores, and >= 0.20

Banks (CPU only, no model; retrieval replayed as served, like Cycle 103):
  A  350 company questions with gold answers: gold in the packed context (316 tokens) + share of kept chunks
     that come from the right note (precision: junk crowding the context).
  B  "What is <note>?" questions: right note in the kept chunks, and precision.
  D  "What was Decision/Lesson 00N about?": right note kept.
  N  the same company questions about well-known companies NOT in the vault: how often any chunk is kept
     (lower is better: nothing there to find), and whether the vault-then-web gate sends them to the web.
  C  the scorecard's vault/lookup/unknowable questions through the vault-then-web gate.

  python cycles/cycle111_score_norm.py [--json results/cycle111_score_norm.json]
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

ABSENT = ["Toyota", "Nissan", "Subaru", "Volvo", "Porsche", "Tesla", "Samsung", "Sony", "Panasonic", "Nintendo",
          "Netflix", "Spotify", "Uber", "Lyft", "PayPal", "Visa", "Walmart", "Target", "Starbucks", "Coca-Cola",
          "PepsiCo", "Nike", "Puma", "Siemens", "Philips", "Nokia", "Ericsson", "Qualcomm", "Broadcom", "Oracle",
          "Salesforce", "SAP", "Shopify", "Zoom", "Dropbox", "Pinterest", "Snap", "Reddit", "Unilever", "Nestle",
          "Heineken", "Lufthansa", "Airbus", "Rolls-Royce", "Bosch", "Canon", "Xiaomi", "Lenovo", "Huawei", "Alibaba"]
TEMPLATES = ["When was {} founded?", "Who founded {}?", "Where is {} headquartered?"]
FLOOR = 0.20


def gates():
    yield "fixed 0.25", ("fixed", 0.25)
    yield "fixed 0.30 (now)", ("fixed", 0.30)
    yield "fixed 0.35", ("fixed", 0.35)
    yield "fixed 0.40", ("fixed", 0.40)
    for d in (0.05, 0.10, 0.15):
        yield f"rel {d}", ("rel", d)
    for d in (0.05, 0.10):
        yield f"rel {d} floor .30", ("rel", d, 0.30)
    yield "served keep() 0.10", ("served", 0.10)
    for z in (1.5, 2.0, 2.5, 3.0):
        yield f"z {z}", ("z", z)


def passes(rule, s, stats):
    kind, t, floor = (*rule, FLOOR)[:3]
    if kind == "fixed":
        return s >= t
    top, mean, std = stats
    if s < floor:
        return False
    if kind == "rel":
        return s >= top - t
    return (s - mean) / max(std, 1e-6) >= t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    os.chdir(ROOT)

    import sentencepiece as spm
    import torch
    import cycle77_tst_ablation as c77
    from cycle103_hybrid_retrieval import note_bank
    with contextlib.redirect_stdout(io.StringIO()):
        from backend.run_rag import VaultRetriever, fit_context
    from src import lookup_gate
    from src.fact_lookup import FactStore, per_entity_search, route_types

    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    fs = FactStore(args.companies)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        r = VaultRetriever(args.index, torch.device("cpu"))
    r.enable_bm25(0.3, title_w=0.0)                         # as served since Cycle 103

    bank = c77.build_qbank(args.companies, 95) + c77.build_hard_qbank(args.companies, 95, seed=0)
    notes = note_bank(r, args.companies)
    numbered = []
    for f in sorted({m["file"] for m in r.metadata}):
        mm = re.search(r"/((?:Decision|Lesson)-\d{3})-[^/]*\.md$", f)
        if mm:
            numbered.append({"q": f"What was {mm.group(1).replace('-', ' ')} about?", "file": f})
    absent = [n for n in ABSENT if not fs.entities_in(f"Who founded {n}?")]
    neg = [t.format(n) for n in absent for t in TEMPLATES]
    cases = [json.loads(l) for l in Path("tests/cases/scorecard.jsonl").read_text().splitlines() if l.strip()]
    gate_cases = [c for c in cases if c["kind"] in ("vault", "lookup", "unknowable")]
    print(f"A {len(bank)} · B {len(notes)} · D {len(numbered)} · N {len(neg)} ({len(absent)} absent companies) · "
          f"C {len(gate_cases)}\n")

    cache = {}

    def candidates(q, k=3):
        """What the app retrieves before its cutoff, plus this question's score spread (top-50 cosines)."""
        if q in cache:
            return cache[q]
        inc, exc = route_types(q, fs)
        ents = fs.entities_in(q)
        multi = []
        if len(ents) >= 2:
            multi = per_entity_search(r, ents, FactStore.intent(q) or "", per=2,
                                      k_cap=max(k, 2 * len(ents)), types=inc, exclude_types=exc)
        cand = r.search(q, k=k, types=inc, exclude_types=exc)
        wide = torch.tensor([s for _t, _f, s in r.search(q, k=50, types=inc, exclude_types=exc)] or [0.0])
        named = {(t, f) for t, f, _s in r.keep(cand, q, 9.9)}     # note-name hits: kept by every gate
        stats = (float(wide.max()), float(wide.mean()), float(wide.std()) if len(wide) > 1 else 1.0)
        cache[q] = (multi, cand, named, stats, [fs.display.get(e) or e for e in ents])
        return cache[q]

    def retrieve(q, rule):
        multi, cand, named, stats, ents = candidates(q)
        res = [x for x in multi if passes(rule, x[2], stats)]
        if rule[0] == "served":                               # the app's own VaultRetriever.keep
            return (multi and [x for x in multi if x[2] >= 0.30]) or r.keep(cand, q, 0.30, rule[1]), ents
        if not res:
            res = [x for x in cand if passes(rule, x[2], stats) or (x[0], x[1]) in named]
        return res, ents

    def same(f, note):
        return os.path.splitext(os.path.basename(f))[0] == os.path.splitext(os.path.basename(note))[0]

    out = {}
    print(f"{'gate':>20} | {'A gold@ctx':>10} {'A prec':>7} | {'B @3':>6} {'B prec':>7} | {'D @3':>5} | "
          f"{'N kept':>7} {'N web':>6} | {'C gate':>6}")
    for name, rule in gates():
        a_ctx = a_hit = a_kept = 0
        for it in bank:
            res, ents = retrieve(it["q"], rule)
            ctx = fit_context(sp, res, 316, pack="sentences", question=it["q"], entities=ents) if res else ""
            a_ctx += it["gold"].lower() in ctx.lower()
            a_kept += len(res)
            a_hit += sum(same(f, it["src"]) for _t, f, _s in res)
        b3 = b_hit = b_kept = 0
        for it in notes:
            res, _ = retrieve(it["q"], rule)
            files = [f for _t, f, _s in res]
            b3 += it["file"] in files
            b_kept += len(files)
            b_hit += files.count(it["file"])
        d3 = sum(it["file"] in [f for _t, f, _s in retrieve(it["q"], rule)[0]] for it in numbered)
        n_kept = n_web = 0
        for q in neg:
            res, _ = retrieve(q, rule)
            n_kept += bool(res)
            n_web += lookup_gate.decide(q, [t + " " + f for t, f, _s in res])[0] != "vault"
        c_ok = 0
        for c in gate_cases:
            res, _ = retrieve(c["q"], rule)
            where = lookup_gate.decide(c["q"], [t + " " + f for t, f, _s in res])[0]
            c_ok += (where == "vault") == (c["kind"] == "vault")
        row = {"a_ctx": a_ctx / len(bank), "a_prec": a_hit / max(a_kept, 1), "a_chunks": a_kept / len(bank),
               "b_at3": b3 / len(notes), "b_prec": b_hit / max(b_kept, 1), "d_at3": d3 / max(len(numbered), 1),
               "n_kept": n_kept / len(neg), "n_web": n_web / len(neg), "c_gate": c_ok / len(gate_cases)}
        out[name] = row
        print(f"{name:>20} | {100 * row['a_ctx']:>9.1f}% {100 * row['a_prec']:>6.1f}% | {100 * row['b_at3']:>5.1f}% "
              f"{100 * row['b_prec']:>6.1f}% | {d3:>2}/{len(numbered)} | {100 * row['n_kept']:>6.1f}% "
              f"{100 * row['n_web']:>5.1f}% | {c_ok:>2}/{len(gate_cases)}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
