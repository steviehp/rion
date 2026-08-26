"""
cycle89_retrieval_budget.py -- give each entity its own retrieval budget.

THE FAILURE. Flat top-k lets ONE entity monopolise every slot. All three
retrieval misses on cycle77's bank are the same pathology:

    "Which company was founded first, Aston Martin or Amazon?"
        -> Aston-Martin.md x3, Amazon absent
    "Which company was founded first, BYD or Anthropic?"
        -> BYD.md x2 + Berkshire-Hathaway.md, Anthropic absent
    "Who founded the maker of the Claude model family?"
        -> Claude.md x3, Anthropic (which holds the answer) absent

A perfect model cannot recover from this -- the year it needs is not on screen.
That makes it a VAULT problem, not a model problem, and the only one of its kind
left on this bank.

THE FIX. Retrieve per entity rather than per question. The Mouth already extracts
entities on every turn and Cycle 85 already classifies the field, so the budget
costs nothing new.

MEASURED at full coverage -- all 95 company notes, n=312 questions, 46 of which
name 2+ entities (retrieval only, deterministic, no GPU):

    flat top-k, k=3            95.2%    3.0 chunks
    flat top-k, k=5            96.5%    5.0 chunks
    flat top-k, k=8            97.1%    8.0 chunks
    flat top-k, k=12           97.8%   12.0 chunks
    per-entity, 1 each         98.7%    1.1 chunks
    per-entity, 2 each        100.0%    1.7 chunks   <-- shipped config

RE-MEASURED AND STRONGER. The first run of this cycle used cycle77's default
bank, which breaks at 12 of 95 notes and exercised the multi-entity path with
only 6 questions. Widening it to 312 did not soften the result the way it
softened Cycle 88 -- it sharpened it:

  * At 12 notes, flat k=12 also reached 100%, so "just raise k" was merely
    expensive. At 95 notes it reaches 97.8% and NEVER catches up at any k
    tested. There is no flat route to full recall to trade against.
  * per-entity 1-each drops to 98.7% at full coverage, which is what makes
    per=2 the right shipped default rather than an arbitrary pick.

Raising k was never affordable anyway: 12 chunks is roughly 1,600 tokens against
rion's 1,024 context. It now does not work either.

ALSO MEASURED, AND FLAT -- recorded so they are not re-attempted blind:
  * Title-prefixing every chunk. 72.3% of chunks never name the note they came
    from ("was founded in 1949 by Adi Dassler" with no "Adidas"), which sounds
    fatal, but recall did not move: every note has at least one self-identifying
    chunk (its H1, its `## Facts` block) and k=3 already finds it.
  * Excluding `type: reference`. Logs and specs are 973 of 1551 chunks (63%),
    with TRAINING_LOG.md alone at 289 (19% of the index). Dropping them changed
    nothing either -- they were not winning the slots to begin with.

Usage:
  python cycles/cycle89_retrieval_budget.py
  python cycles/cycle89_retrieval_budget.py --json results/cycle89.json
"""
import os
import sys
import json
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)


def per_entity_search(retriever, question, entities, field, per, k_cap=8):
    """One budget per entity, merged. Returns [(text, file, score)] deduped by note."""
    seen, out = set(), []
    for e in entities:
        q = f"{e.replace('-', ' ')} {field}".strip()
        for txt, f, s in retriever.search(q, k=per):
            note = os.path.basename(f)[:-3].lower()
            if note in seen:
                continue
            seen.add(note)
            out.append((txt, f, s))
            if len(out) >= k_cap:
                return out
    return out


def main():
    ap = argparse.ArgumentParser(description="Per-entity retrieval budget")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=95,
                    help="companies to draw questions from -- defaults to ALL. "
                         "The old default of 12 took cycle77's alphabetical "
                         "first-12 slice (AMD..BYD), which silently shrank "
                         "every measurement in this family.")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch
    import cycle77_tst_ablation as c77
    import cycle76_think_search_think as tst
    from src.fact_lookup import FactStore

    fs = FactStore(args.companies)
    r = tst.VaultRetriever(args.index, torch.device("cpu"))
    qbank = c77.build_qbank(args.companies, args.n_companies)
    qbank += c77.build_hard_qbank(args.companies, args.n_companies, seed=0)
    items = [(it["q"], fs.entities_in(it["q"])) for it in qbank]
    items = [(q, e) for q, e in items if e]
    multi = sum(1 for _q, e in items if len(e) > 1)
    print(f"n={len(items)} questions ({multi} mention 2+ entities)\n")

    def notes(res):
        return [os.path.basename(f)[:-3].lower() for _t, f, _s in res]

    out = {}
    print(f"{'strategy':<30}{'all entities present':>22}{'chunks':>9}")
    for k in (3, 5, 8, 12):
        ok = sum(1 for q, e in items if all(x in notes(r.search(q, k=k)) for x in e))
        out[f"flat_k{k}"] = {"acc": ok / len(items), "chunks": k}
        print(f"{'flat top-k, k=%d' % k:<30}{ok}/{len(items)} = "
              f"{100*ok/len(items):>6.1f}%{k:>9.1f}")
    for per in (1, 2, 3):
        ok = tot = 0
        for q, e in items:
            res = per_entity_search(r, q, e, FactStore.intent(q) or "", per)
            tot += len(res)
            ok += all(x in notes(res) for x in e)
        out[f"per_entity_{per}"] = {"acc": ok / len(items), "chunks": tot / len(items)}
        print(f"{'per-entity budget, %d each' % per:<30}{ok}/{len(items)} = "
              f"{100*ok/len(items):>6.1f}%{tot/len(items):>9.1f}")

    best = max((v["acc"], -v["chunks"], k) for k, v in out.items())
    print(f"\n  best recall per chunk: {best[2]} "
          f"({100*out[best[2]]['acc']:.1f}% at {out[best[2]]['chunks']:.1f} chunks)")
    print(f"  NOT wired into run_rag -- needs a cycle79 --live run first, and a\n"
          f"  fallback for questions where the Mouth extracts no entity.")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=2)
        print(f"JSON -> {args.json}")


if __name__ == "__main__":
    main()
