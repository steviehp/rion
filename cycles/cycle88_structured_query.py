"""
cycle88_structured_query.py -- does retrieving on STRUCTURE beat retrieving on the sentence?

THE IDEA. Instead of embedding "Who founded Ferrari?" as a sentence, decompose it
into the things it mentions and the relation it asks for -- (Ferrari, founders) --
and retrieve on that. Same instinct as semantic IDs: represent meaning as a small
tuple of symbols rather than surface text.

Rion already has the parser for it. src/mouth.py extracts entities, intent and a
route on every turn, and src/fact_lookup.py classifies which FIELD a question
asks for. So the decomposition costs nothing extra -- it is already computed and
then thrown away before retrieval, which uses the raw sentence.

MEASURES: does the gold company note land in the top-k, over cycle77's question
bank. Retrieval only -- no generation, no GPU, deterministic.

Usage:
  python cycles/cycle88_structured_query.py
  python cycles/cycle88_structured_query.py --k 3 --json results/cycle88.json
"""
import os
import sys
import json
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)


def main():
    ap = argparse.ArgumentParser(description="Structured vs surface retrieval queries")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=95,
                    help="companies to draw questions from -- defaults to ALL. "
                         "The old default of 12 took cycle77's alphabetical "
                         "first-12 slice (AMD..BYD), which silently shrank "
                         "every measurement in this family.")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import torch
    import cycle77_tst_ablation as c77
    import cycle76_think_search_think as tst
    from src.mouth import Mouth
    from src.fact_lookup import FactStore

    r = tst.VaultRetriever(args.index, torch.device("cpu"))
    mouth = Mouth("rion_memory")
    fs = FactStore(args.companies)

    qbank = c77.build_qbank(args.companies, args.n_companies)
    qbank += c77.build_hard_qbank(args.companies, args.n_companies, seed=0)

    def ents(q):
        return mouth.parse(q).get("entities") or []

    MODES = {
        "raw question":       lambda q: q,
        "entities only":      lambda q: " ".join(ents(q)),
        "entities + field":   lambda q: " ".join(ents(q)) + " " + (FactStore.intent(q) or ""),
        "field only":         lambda q: FactStore.intent(q) or "",
        "mouth search_query": lambda q: mouth.parse(q).get("search_query") or q,
    }

    rows, out = [], {}
    print(f"{'retrieval query':<22}{'gold in top-' + str(args.k):>16}{'mean tokens':>13}")
    for name, fn in MODES.items():
        ok = n = toks = 0
        for item in qbank:
            gold = fs.entities_in(item["q"])
            if not gold:
                continue
            gold = gold[0]
            q = fn(item["q"]).strip()
            n += 1
            toks += len(q.split())
            if not q:
                continue
            files = [os.path.basename(f)[:-3].lower() for _t, f, _s in r.search(q, k=args.k)]
            ok += gold in files
        out[name] = {"hit": ok, "n": n, "acc": ok / max(n, 1), "mean_words": toks / max(n, 1)}
        print(f"{name:<22}{ok}/{n} = {100*ok/max(n,1):>7.1f}%{toks/max(n,1):>13.1f}")
        rows.append(name)

    best = max(out, key=lambda k: out[k]["acc"])
    base = out["raw question"]["acc"]
    print(f"\n  best: {best} at {100*out[best]['acc']:.1f}% "
          f"({100*(out[best]['acc']-base):+.1f}pp vs the raw sentence, "
          f"{out[best]['mean_words']:.1f} vs {out['raw question']['mean_words']:.1f} words)")
    print(f"  n={out[best]['n']} -- retrieval is deterministic, so this is not sampling\n"
          f"  noise, but it is a small sample and a 2-question difference.")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=2)
        print(f"JSON -> {args.json}")


if __name__ == "__main__":
    main()
