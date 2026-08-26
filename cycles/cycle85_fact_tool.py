"""
cycle85_fact_tool.py -- can a deterministic field lookup beat the model on the
questions the model keeps getting wrong?

PREMISE. cycle79 on rion-4b: founder 100%, hq 100%, founded 92%, indirect 91%,
compare 67%. Every remaining failure retrieves the right entity and then emits
the WRONG FIELD --

    "When was BMW founded?"                  -> "BMW was founded in Munich, Germany."
    "Which company was founded first, ...?"  -> "Adidas was founded by Adi Dassler."

-- so this is slot selection, not retrieval. rion already solved that shape once,
for arithmetic: the model routes, src/tool_dispatch.py computes. src/fact_lookup.py
does the same for facts, reading the frontmatter the vault backfill created
(95/95 company notes now carry founded/founders/headquarters; 10 did before).

MEASURED OFFLINE. cycle77's question bank plus the saved cycle79 rows give gold
answers and the model's own answers, so the comparison needs NO GPU and no
model load -- important while the healing run owns the other card.

Read the coverage number as carefully as the accuracy one: a tool that answers
40% of questions perfectly and abstains on the rest is a routing win; one that
answers 100% by guessing is a regression waiting to happen.

*** THE 6/6 THIS CYCLE REPORTED WAS NOT A VALID MEASUREMENT. Use cycle90. ***

It was wrong in both directions at once:

  COVERAGE. build_qbank sorts the filenames and breaks at n_companies, so this
  bank is AMD..BYD -- 12 of 95 notes. The fact tool was answering FIVE companies
  as a different company entirely (OpenAI->Anthropic, Nissan/Renault->Mitsubishi,
  Volkswagen->Porsche, Runway->Pika-Labs, from a single-pass alias build letting
  one note's [[wikilink]] claim another note's name). Every one of them sits
  outside the window this bank looks at.

  INDEPENDENCE. The gold answers come from the `## Facts` block, which the vault
  backfill generated from the same values it wrote into the frontmatter this
  tool reads. The tool was graded against its own source -- a tool that resolved
  every question to the WRONG company still scores 6/6 so long as it reads that
  company's frontmatter correctly. 6/6 measured YAML parsing, not correctness.

cycle90 grades entity resolution instead (gold = the filename, so no shared
source) across all 95 notes, and asserts abstention on shapes that must refuse.
This cycle is kept for the routing-vs-model comparison it was built for; it is
not a regression gate.

Usage:
  python cycles/cycle85_fact_tool.py --selftest
  python cycles/cycle85_fact_tool.py --eval                       # vs the live qbank
  python cycles/cycle85_fact_tool.py --eval --from-json results/cycle79_4b_postfix.json
"""
import os
import re
import sys
import json
import argparse
from collections import Counter

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

from src.fact_lookup import FactStore


def selftest():
    fs = FactStore()
    assert fs.facts, "no company frontmatter found -- run cycles/fix_vault.py first"
    print(f"  loaded {len(fs.facts)} company notes, {len(fs.alias)} aliases")

    # intent classification
    cases = [
        ("When was BMW founded?", "founded"),
        ("Who founded Ferrari?", "founders"),
        ("Where is Anthropic headquartered?", "headquarters"),
        ("Which company was founded first, Adidas or Audi?", "founded"),
        ("What is 47 * 89?", None),
        ("Hello, how are you?", None),
    ]
    for q, want in cases:
        got = FactStore.intent(q)
        assert got == want, f"{q!r} -> {got}, expected {want}"
    print("  intent classification: 6/6")

    assert FactStore.is_comparison("Which company was founded first, A or B?")
    assert not FactStore.is_comparison("When was BMW founded?")
    print("  comparison detection ok")

    # the four cycle79 failures, answered from frontmatter
    checks = [
        ("When was BMW founded?", "1916"),
        ("Which company was founded first, Adidas or Audi?", "Audi"),
        ("Which company was founded first, Airbnb or Apple?", "Apple"),
        ("Who founded Ferrari?", "Enzo"),
    ]
    for q, expect in checks:
        r = fs.answer(q)
        assert r, f"no answer for {q!r}"
        assert expect.lower() in r["answer"].lower(), f"{q!r} -> {r['answer']!r}"
        print(f"  {q:<48} -> {r['answer']}")

    # must ABSTAIN rather than guess
    for q in ["What is the capital of Mars?", "What is 47 * 89?",
              "Tell me a story about a dragon."]:
        assert fs.answer(q) is None, f"should have abstained on {q!r}"
    print("  abstains on out-of-scope questions (3/3)")
    print("  [selftest] ALL PASS")


def evaluate(args):
    fs = FactStore()
    print(f"FactStore: {len(fs.facts)} companies, {len(fs.alias)} aliases\n")

    if args.from_json and os.path.exists(args.from_json):
        rows = json.load(open(args.from_json, encoding="utf-8"))["rows"]
        items = [{"q": r["q"], "gold": str(r["gold"]), "kind": r.get("kind") or "?",
                  "model_hit": bool(r["B"]["hit"]),
                  "model_ans": r["B"].get("answer", "")} for r in rows]
        src = args.from_json
    else:
        import cycle77_tst_ablation as c77
        qbank = c77.build_qbank(args.companies, args.n_companies)
        qbank += c77.build_hard_qbank(args.companies, args.n_companies, seed=0)
        items = [{"q": i["q"], "gold": str(i["gold"]), "kind": i.get("kind") or "?",
                  "model_hit": None, "model_ans": ""} for i in qbank]
        src = "live qbank"
    print(f"source: {src}  ({len(items)} questions)\n")

    per_kind = {}
    answered = correct = 0
    disagreements = []
    for it in items:
        r = fs.answer(it["q"])
        k = it["kind"]
        d = per_kind.setdefault(k, {"n": 0, "ans": 0, "hit": 0, "model_hit": 0})
        d["n"] += 1
        if it["model_hit"]:
            d["model_hit"] += 1
        if r is None:
            continue
        answered += 1
        d["ans"] += 1
        hit = it["gold"].lower() in r["answer"].lower()
        correct += hit
        d["hit"] += hit
        if it["model_hit"] is not None and hit != it["model_hit"]:
            disagreements.append((hit, it, r))

    print(f"{'kind':<10}{'n':>4}{'tool ans':>10}{'tool ok':>9}{'model ok':>10}")
    for k in sorted(per_kind):
        d = per_kind[k]
        print(f"{k:<10}{d['n']:>4}{d['ans']:>10}{d['hit']:>9}{d['model_hit']:>10}")
    cov = answered / max(len(items), 1)
    acc = correct / max(answered, 1)
    print(f"\n  coverage           {answered}/{len(items)} = {cov:.1%}"
          "   (abstained on the rest -- those still go to the model)")
    print(f"  accuracy when answering {correct}/{answered} = {acc:.1%}")

    if items[0]["model_hit"] is not None:
        mh = sum(1 for i in items if i["model_hit"])
        # routing: tool answers what it can, model handles the rest
        routed = sum(1 for i, it in enumerate(items)
                     if (fs.answer(it["q"]) is not None
                         and it["gold"].lower() in fs.answer(it["q"])["answer"].lower())
                     or (fs.answer(it["q"]) is None and it["model_hit"]))
        print(f"\n  model alone        {mh}/{len(items)} = {mh/len(items):.1%}")
        print(f"  tool-first routing {routed}/{len(items)} = {routed/len(items):.1%}"
              f"   ({routed-mh:+d} questions)")

    if disagreements:
        print(f"\n  disagreements ({len(disagreements)}):")
        for hit, it, r in disagreements[:10]:
            who = "TOOL right, model wrong" if hit else "MODEL right, tool wrong"
            print(f"    [{who}] {it['q']}")
            print(f"        gold  {it['gold']!r}")
            print(f"        tool  {r['answer']!r}")
            print(f"        model {it['model_ans'][:70]!r}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"coverage": cov, "accuracy": acc, "per_kind": per_kind},
                  open(args.out, "w"), indent=2)
        print(f"\nSaved -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description="Deterministic fact lookup vs the model")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--from-json", default="results/cycle79_4b_postfix.json")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.eval:
        evaluate(args)
    else:
        ap.error("pass --selftest or --eval")


if __name__ == "__main__":
    main()
