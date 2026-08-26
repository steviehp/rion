"""
cycle82_priming_contamination.py -- does an earlier topic corrupt a later,
unrelated answer?

WHY THIS EXISTS. cycle79's multi-turn probe reports contamination 0/72, yet the
failure reproduces live in seconds:

    you> Who founded Ferrari?
    rion> Ferrari was founded by Enzo Ferrari.          <- correct
    you> Who founded the maker of the iPhone?
    rion> Ferrari was founded by Enzo Ferrari.          <- WRONG, primed
    (same question after /clear -> "Steve Jobs")        <- correct again

Two design choices hide it from cycle79:
  1. It retrieves with `f"{entity_name} {q}"` -- the entity is PREPENDED to the
     query, so the retriever is handed the answer and the right chunks always
     land in context. run_rag retrieves on the raw user question.
  2. Its conversations only ever walk company -> company, and every follow-up is
     about the CURRENT entity. It never asks about an entity that is absent from
     the conversation, which is exactly when priming wins.

DESIGN. Paired A/B on the SAME question, retrieval on the RAW question both
times (matching serving):

    FRESH   : []                      -> Q   -> answer
    PRIMED  : [(primer, its answer)]  -> Q   -> answer

A question that is right FRESH and wrong PRIMED isolates conversational
priming as the cause -- retrieval, prompt and decoding are identical.

Metrics:
  fresh_acc / primed_acc  and the PRIMING DELTA between them (the damage)
  contamination           primed answer names the primer entity, fresh did not
  flip                    fresh hit -> primed miss (the paired failure)

Usage:
  python cycles/cycle82_priming_contamination.py --selftest
  python cycles/cycle82_priming_contamination.py --live --model 4b --dtype bf16 \
      --ckpt checkpoints/rion-4b/best.pt
"""
import os
import re
import sys
import json
import random
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

THINK_RE = re.compile(r"<think(ing)?>.*?</think(ing)?>", re.S | re.I)
WORD_RE = re.compile(r"[a-z0-9']+")


def norm(s):
    return set(WORD_RE.findall((s or "").lower()))


def mentions(answer, entity_name):
    """Does the answer name the primer entity (any distinctive word of it)?"""
    a = norm(answer)
    parts = [w for w in WORD_RE.findall(entity_name.lower()) if len(w) > 3]
    return any(p in a for p in parts)


def classify(fresh_hit, primed_hit, primed_ans, primer_name, fresh_ans):
    """Paired verdict for one probe item."""
    contaminated = (mentions(primed_ans, primer_name)
                    and not mentions(fresh_ans, primer_name))
    return {
        "flip": bool(fresh_hit and not primed_hit),      # the damage we care about
        "contaminated": bool(contaminated),
        "both_right": bool(fresh_hit and primed_hit),
        "both_wrong": bool(not fresh_hit and not primed_hit),
        "recovered": bool(not fresh_hit and primed_hit),  # priming HELPED
    }


# The resolver guard is where the bug actually lived, so it gets a labelled
# probe set that runs with no model and no GPU. Each entry is
# (question, should_the_Hot_topic_be_prepended).
RESOLVER_PROBES = [
    # genuine follow-ups -- the Cycle-78 win, must keep resolving
    ("When was it founded?", True),
    ("Where is it based?", True),
    ("Who founded it?", True),
    ("What about them?", True),
    ("How about Ferrari?", True),
    ("Is that the same one?", True),
    # self-contained questions -- these were being hijacked
    ("Who founded the maker of the iPhone?", False),
    ("What is Rion?", False),
    ("Tell me about the Breathe Cycle.", False),
    ("Who founded Ferrari?", False),
    ("Where is Anthropic headquartered?", False),
    ("What is the capital of Mars?", False),
    ("What is 47 * 89?", False),
    ("Hello, how are you?", False),
]


def resolver_probe(quiet=False):
    """Check the anaphora guard against the labelled set. No model required."""
    from src.memory import is_followup
    bad = []
    for q, expect in RESOLVER_PROBES:
        got = is_followup(q)
        if got != expect:
            bad.append((q, expect, got))
        if not quiet:
            print(f"  {'ok ' if got == expect else 'BAD'} resolve={str(got):<5} "
                  f"expect={str(expect):<5} {q}")
    if not quiet:
        print(f"  resolver probe: {len(RESOLVER_PROBES)-len(bad)}/{len(RESOLVER_PROBES)} correct")
    return bad


def selftest():
    print("[selftest] resolver guard (src.memory.is_followup):")
    bad = resolver_probe()
    assert not bad, f"resolver misclassified: {bad}"

    # mentions()
    assert mentions("Ferrari was founded by Enzo Ferrari.", "Ferrari")
    assert not mentions("Steve Jobs", "Ferrari")
    assert mentions("It is made by Ford Motor Company", "Ford-Motor-Company")
    assert not mentions("1903", "Ferrari")

    # the live failure this cycle exists to catch
    v = classify(fresh_hit=True, primed_hit=False,
                 primed_ans="Ferrari was founded by Enzo Ferrari.",
                 primer_name="Ferrari", fresh_ans="Steve Jobs")
    assert v["flip"] and v["contaminated"], v
    print("[selftest] Ferrari->iPhone case: flip=True contaminated=True")

    # priming that does no harm must not be flagged
    v = classify(True, True, "Steve Jobs", "Ferrari", "Steve Jobs")
    assert not v["flip"] and not v["contaminated"], v
    print("[selftest] clean primed answer: flip=False contaminated=False")

    # already-wrong-both-ways is not a priming failure
    v = classify(False, False, "I do not know.", "Ferrari", "I do not know.")
    assert not v["flip"] and not v["contaminated"] and v["both_wrong"], v
    print("[selftest] wrong both ways: not attributed to priming")

    # priming that HELPS is tracked separately, never counted as damage
    v = classify(False, True, "Steve Jobs", "Apple", "I do not know.")
    assert v["recovered"] and not v["flip"], v
    print("[selftest] priming helped: recovered=True, flip=False")

    r = report([{"verdict": {"flip": True, "contaminated": True, "recovered": False},
                 "fresh_hit": True, "primed_hit": False},
                {"verdict": {"flip": False, "contaminated": False, "recovered": False},
                 "fresh_hit": True, "primed_hit": True}], quiet=True)
    assert r["fresh_acc"] == 1.0 and r["primed_acc"] == 0.5, r
    assert abs(r["priming_delta"] - (-0.5)) < 1e-9, r
    print("[selftest] report math: fresh 100% primed 50% delta -50.0pp")
    print("[selftest] ALL PASS")


def report(rows, quiet=False):
    n = len(rows)
    fresh = sum(1 for r in rows if r["fresh_hit"])
    primed = sum(1 for r in rows if r["primed_hit"])
    flips = sum(1 for r in rows if r["verdict"]["flip"])
    contam = sum(1 for r in rows if r["verdict"]["contaminated"])
    rec = sum(1 for r in rows if r["verdict"]["recovered"])
    out = {"n": n,
           "fresh_acc": fresh / max(n, 1), "primed_acc": primed / max(n, 1),
           "priming_delta": (primed - fresh) / max(n, 1),
           "flips": flips, "contaminated": contam, "recovered": rec}
    if not quiet:
        print(f"\n== priming contamination: {n} paired probes ==")
        print(f"  fresh accuracy    {fresh}/{n} = {out['fresh_acc']:.1%}")
        print(f"  primed accuracy   {primed}/{n} = {out['primed_acc']:.1%}")
        print(f"  PRIMING DELTA     {out['priming_delta']*100:+.1f} pp"
              f"{'   <-- priming costs accuracy' if out['priming_delta'] < 0 else ''}")
        print(f"  flips (right->wrong) {flips}/{n} = {flips/max(n,1):.1%}")
        print(f"  contaminated answers {contam}/{n} = {contam/max(n,1):.1%}")
        print(f"  recovered (priming helped) {rec}/{n}")
    return out


def run_live(args):
    import torch
    import sentencepiece as spm
    import cycle77_tst_ablation as c77
    import cycle76_think_search_think as tst
    from gen_multiturn_traces import _company_entities
    from src.rion_transformer import RionTransformer, RionConfig, cast_params_
    from src.rag_prompt import build_prompt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = spm.SentencePieceProcessor(); sp.Load(args.tokenizer)
    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    if args.dtype == "bf16":
        cast_params_(model, torch.bfloat16)
    model.eval().to(device)
    retriever = tst.VaultRetriever(args.index, device)

    def answer(q, history):
        """Retrieve on the RAW question -- exactly what run_rag does."""
        results = [r for r in retriever.search(q, k=args.k) if r[2] >= args.min_score]
        ctx = tst.fit_context(sp, results, 300) if results else None
        prompt = build_prompt(q, context=ctx, history=history)
        ans, *_ = c77.silent(tst.generate_stream, model, sp, prompt, device,
                             max_new=args.max_new, temp=args.temp,
                             stop_strings=c77.STOP)
        return THINK_RE.sub("", ans).strip()

    # Targets: the indirect/hard questions -- "Who founded the maker of X?" is
    # precisely the shape that failed live.
    qbank = c77.build_hard_qbank(args.companies, args.n_companies, seed=0)
    ents = [e for e in _company_entities(args.companies) if e.get("year")]
    rng = random.Random(args.seed)
    rng.shuffle(qbank)
    rng.shuffle(ents)
    qbank = qbank[:args.n_probes]

    rows = []
    for i, item in enumerate(qbank, 1):
        q, gold = item["q"], str(item["gold"])
        # Primer must be an entity the target question is NOT about.
        primer = next((e for e in ents
                       if not mentions(q, e["name"]) and not mentions(gold, e["name"])),
                      None)
        if primer is None:
            continue
        ents.append(ents.pop(0))                       # rotate primers

        fresh_ans = answer(q, [])
        pq = f"What is {primer['name']}?"
        primed_ans = answer(q, [(pq, answer(pq, []))])

        fresh_hit = gold.lower() in fresh_ans.lower()
        primed_hit = gold.lower() in primed_ans.lower()
        v = classify(fresh_hit, primed_hit, primed_ans, primer["name"], fresh_ans)
        rows.append({"q": q, "gold": gold, "primer": primer["name"],
                     "fresh": fresh_ans, "primed": primed_ans,
                     "fresh_hit": fresh_hit, "primed_hit": primed_hit, "verdict": v})
        flag = "FLIP" if v["flip"] else ("contam" if v["contaminated"] else "")
        print(f"[{i:>2}/{len(qbank)}] {q[:44]:<44} "
              f"fresh:{'Y' if fresh_hit else '.'} primed:{'Y' if primed_hit else '.'} "
              f"(primer {primer['name'][:14]}) {flag}")

    summary = report(rows)
    if rows:
        worst = [r for r in rows if r["verdict"]["flip"]][:3]
        for r in worst:
            print(f"\n  FLIP  q: {r['q']}\n        primer: {r['primer']}"
                  f"\n        fresh : {r['fresh'][:90]!r}\n        primed: {r['primed'][:90]!r}")

    out = args.out or f"results/cycle82_priming_{os.path.basename(os.path.dirname(args.ckpt))}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(out, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Paired priming-contamination probe")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--resolver", action="store_true",
                    help="probe the anaphora guard only (no model, no GPU)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--model", default="500m",
                    choices=["125m", "350m", "500m", "1b", "4b"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=12)
    ap.add_argument("--n-probes", type=int, default=16)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--max-new", type=int, default=90)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.resolver:
        bad = resolver_probe()
        sys.exit(1 if bad else 0)
    elif args.live:
        run_live(args)
    else:
        ap.error("pass --selftest, --resolver or --live")


if __name__ == "__main__":
    main()
