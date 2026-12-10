"""
cycle91_ppr_retrieval.py -- does a Personalized PageRank walk over [[wikilinks]] beat flat cosine?
(futureplans.md Gem #9, HippoRAG; implementation in src/vault_graph.py)

MEASURES, over cycle77's full bank (95 company notes, n=350, retrieval only, deterministic, CPU):
  gold@k      the note that holds the answer (item["src"]) is among the top-k notes
              -- split by question kind; `indirect` ("Who founded the maker of the Corolla?")
              is the multi-hop case PPR exists for
  entities@k  every entity the question names is present (cycle89's metric)

Flat cosine is the baseline; PPR is swept over weight x seeds at damping 0.5.

Usage:
  python cycles/cycle91_ppr_retrieval.py
  python cycles/cycle91_ppr_retrieval.py --k 3 --json results/cycle91.json
"""
import os
import sys
import json
import argparse
from collections import defaultdict

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)


def main():
    ap = argparse.ArgumentParser(description="PPR over wikilinks vs flat cosine retrieval")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=95)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--weights", default="0.05,0.1,0.2,0.3")
    ap.add_argument("--seeds", default="3,5,10")
    ap.add_argument("--damping", type=float, default=0.5)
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
    items = [(it["q"], it["src"].lower(), it.get("kind") or "fact", fs.entities_in(it["q"]))
             for it in qbank]
    kinds = sorted({kd for _q, _s, kd, _e in items})
    print(f"n={len(items)}  kinds: " + ", ".join(f"{kd}={sum(1 for i in items if i[2] == kd)}"
                                                 for kd in kinds))

    def note(f):
        return os.path.basename(f)[:-3].lower()

    def evaluate():
        hit, tot = defaultdict(int), defaultdict(int)
        ent_ok = ent_n = 0
        for q, src, kd, ents in items:
            got = [note(f) for _t, f, _s in r.search(q, k=args.k)]
            g = src in got
            hit[kd] += g; tot[kd] += 1
            hit["all"] += g; tot["all"] += 1
            if ents:
                ent_n += 1
                ent_ok += all(e in got for e in ents)
        res = {f"gold_{kd}": hit[kd] / tot[kd] for kd in tot}
        res["entities"] = ent_ok / max(ent_n, 1)
        return res

    configs = [("flat", 0.0, 0)]
    configs += [(f"ppr w={w} s={s}", float(w), int(s))
                for w in args.weights.split(",") for s in args.seeds.split(",")]
    out = {}
    hdr = f"{'config':<20}{'gold@' + str(args.k):>8}" + "".join(f"{kd[:8]:>10}" for kd in kinds) \
          + f"{'entities':>10}"
    print(hdr); print("-" * len(hdr))
    for name, w, s in configs:
        r.enable_ppr(weight=w, seeds=s or 5, damping=args.damping)
        res = evaluate()
        out[name] = res
        print(f"{name:<20}{100 * res['gold_all']:>7.1f}%"
              + "".join(f"{100 * res['gold_' + kd]:>9.1f}%" for kd in kinds)
              + f"{100 * res['entities']:>9.1f}%")

    best = max(out, key=lambda c: (round(out[c]["gold_all"], 6), out[c]["entities"]))
    base = out["flat"]["gold_all"]
    print(f"\n  best: {best}  gold@{args.k} {100 * out[best]['gold_all']:.1f}% "
          f"({100 * (out[best]['gold_all'] - base):+.1f}pp vs flat), "
          f"indirect {100 * out[best].get('gold_indirect', 0):.1f}% "
          f"({100 * (out[best].get('gold_indirect', 0) - out['flat'].get('gold_indirect', 0)):+.1f}pp)")
    print(f"  n={len(items)} -- deterministic, but 1 question = {100 / len(items):.2f}pp overall")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=2)
        print(f"JSON -> {args.json}")


if __name__ == "__main__":
    main()
