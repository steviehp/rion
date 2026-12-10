"""
cycle79_error_taxonomy.py -- auto-bucketed failure analysis.
Spec: docs/plans/cycle79_error_taxonomy_spec.md

Accuracy is a scalar; buckets say WHERE the misses live so retrain verdicts stop being mushy
("did the echo die or did accuracy shuffle?"). Every bucket is mechanically detectable.

Single-turn buckets, judged on arm B (the shipping path), A as the parametric reference:
  correct          B hit
  distraction      B wrong but A right -> retrieval actively hurt (Cycle 77's comparison mode)
  retrieval-miss   B wrong, gold chunk NOT retrieved -> CRO's fault
  format           B wrong, chunk retrieved, but the answer is empty / a greeting / never
                   engages the question's entities -> decode/format failure
  extraction-fail  B wrong, chunk retrieved, answer engaged -> CTO dropped a fact it was handed
Precedence: correct > distraction > retrieval-miss > format > extraction-fail.

Multi-turn probe (--live only): scripted 3-entity conversations (company notes), served in the
REAL run_rag format (src.rag_prompt.build_prompt, raw history). Mechanical per-turn checks:
  echo           answer's content-token overlap with the PREVIOUS assistant turn exceeds its
                 overlap with the CURRENT retrieved context (the Ford->Ferrari signature)
  contamination  a previous entity's gold fact string (year/surname/city) appears in a turn
                 about a different entity
  followup-acc   follow-up turns have objective golds (year/founder/HQ) -> accuracy

Modes:
  python cycles/cycle79_error_taxonomy.py --selftest                     # CPU, synthetic rows
  python cycles/cycle79_error_taxonomy.py --from-json results/foo.json   # CPU, saved cycle77 rows
  python cycles/cycle79_error_taxonomy.py --live --ckpt checkpoints/rion-500m-rag-mt2/best.pt
"""
import os
import re
import sys
import json
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

BUCKETS = ("correct", "distraction", "retrieval-miss", "format", "extraction-fail")
THINK_RE = re.compile(r"<thinking>.*?</thinking>\s*", re.S)
GREETING_RE = re.compile(
    r"^(hi|hello|hey|greetings|good (morning|afternoon|evening)|i ?am rion|i'?m rion|how can i help)\b", re.I)
STOPWORDS = {
    "the", "a", "an", "is", "was", "are", "were", "in", "on", "of", "for", "and", "or", "to",
    "by", "it", "its", "this", "that", "with", "as", "at", "from", "who", "what", "when",
    "where", "which", "founded", "company", "known", "headquartered", "based", "first",
}


def content_tokens(text):
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower())
            if w not in STOPWORDS and len(w) > 2}


def bucket(row, arm="B", ref_arm="A"):
    """Pure. row = one cycle77 per-question record ({q, gold, src, A:{...}, B:{...}})."""
    r = row[arm]
    if r["hit"]:
        return "correct"
    ref = row.get(ref_arm)
    if ref and ref.get("hit"):
        return "distraction"
    if not r.get("ret_hit"):
        return "retrieval-miss"
    ans = THINK_RE.sub("", r.get("answer") or "").strip()
    if not ans or GREETING_RE.match(ans) or not (content_tokens(ans) & content_tokens(row["q"])):
        return "format"
    return "extraction-fail"


def overlap(a_tokens, b_tokens):
    return len(a_tokens & b_tokens) / len(a_tokens) if a_tokens else 0.0


def tabulate(rows, arm="B"):
    counts = {b: 0 for b in BUCKETS}
    by_kind = {}
    labels = []
    for row in rows:
        b = bucket(row, arm=arm)
        counts[b] += 1
        k = row.get("kind") or "?"
        by_kind.setdefault(k, {x: 0 for x in BUCKETS})[b] += 1
        labels.append({"q": row["q"], "bucket": b})
    return counts, by_kind, labels


def report(rows, arm, label):
    counts, by_kind, labels = tabulate(rows, arm)
    n = len(rows)
    print(f"\n== {label}: arm {arm}, n={n} ==")
    print(f"{'bucket':<16} {'count':>5} {'share':>7}")
    for b in BUCKETS:
        print(f"{b:<16} {counts[b]:>5} {counts[b]/n:>6.1%}")
    print(f"\n{'kind':<10}" + "".join(f"{b[:12]:>14}" for b in BUCKETS))
    for k, row in sorted(by_kind.items()):
        print(f"{k:<10}" + "".join(f"{row[b]:>14}" for b in BUCKETS))
    return {"n": n, "arm": arm, "counts": counts, "by_kind": by_kind, "labels": labels}


# ---------------------------------------------------------------------------
# --from-json (CPU)
# ---------------------------------------------------------------------------
def run_from_json(path, arm):
    d = json.load(open(path, encoding="utf-8"))
    rows = d["rows"]
    out = report(rows, arm, os.path.basename(path))
    # verification (spec): bucketing must reproduce the published accuracy exactly
    if "summary" in d and arm in d.get("arms", []):
        want = d["summary"][arm]["accuracy"]
        got = out["counts"]["correct"] / out["n"]
        ok = abs(want - got) < 1e-9
        print(f"\naccuracy check vs saved summary: got {got:.4f}, saved {want:.4f} -> "
              f"{'OK' if ok else 'MISMATCH (do not trust buckets)'}")
    return out


# ---------------------------------------------------------------------------
# --selftest (CPU): one synthetic row per bucket + precedence ties
# ---------------------------------------------------------------------------
def selftest():
    mk = lambda ahit, bhit, ret, ans: {
        "q": "Who founded Apple?", "gold": "Jobs", "src": "Apple", "kind": "founder",
        "A": {"hit": ahit, "ret_hit": False, "answer": "x"},
        "B": {"hit": bhit, "ret_hit": ret, "answer": ans}}
    cases = [
        (mk(False, True,  True,  "Apple was founded by Steve Jobs."), "correct"),
        (mk(True,  False, True,  "Apple was founded by Wozniak."),    "distraction"),
        (mk(False, False, False, "Apple was founded by Wozniak."),    "retrieval-miss"),
        (mk(False, False, True,  ""),                                  "format"),
        (mk(False, False, True,  "Good evening! I am Rion."),          "format"),
        (mk(False, False, True,  "The weather is nice today."),        "format"),   # no entity overlap
        (mk(False, False, True,  "Apple was founded by Wozniak."),     "extraction-fail"),
        # precedence: distraction outranks retrieval-miss AND format
        (mk(True,  False, False, ""),                                  "distraction"),
    ]
    for row, want in cases:
        got = bucket(row)
        assert got == want, (row["B"], got, want)
    # echo detection math
    prev = content_tokens("Ford is known for the Model T, Mustang, and F-150.")
    ctx = content_tokens("Ferrari is an Italian maker of luxury sports cars, Maranello, Formula 1.")
    echoed = content_tokens("Ferrari is known for the Model T, Mustang, and F-150.")
    clean = content_tokens("Ferrari is known for luxury sports cars and Formula 1 racing.")
    assert overlap(echoed, prev) > overlap(echoed, ctx), "echoed answer must read as echo"
    assert overlap(clean, ctx) >= overlap(clean, prev), "clean answer must not read as echo"
    print(f"selftest: {len(cases)} bucket cases + echo-overlap checks pass")


# ---------------------------------------------------------------------------
# --live (GPU): run the banks through cycle77 arms, then the multi-turn probe
# ---------------------------------------------------------------------------
def run_live(args):
    import torch
    import sentencepiece as spm
    import cycle77_tst_ablation as c77
    import cycle76_think_search_think as tst
    from gen_multiturn_traces import _company_entities
    from src.rion_transformer import RionTransformer, RionConfig, cast_params_
    from src.rag_prompt import build_prompt, STOP_STRINGS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = spm.SentencePieceProcessor(); sp.Load(args.tokenizer)
    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    if args.dtype == "bf16":
        cast_params_(model, torch.bfloat16)  # 4b in fp32 is 13.8 GB -- too big for one card
    model.eval().to(device)
    retriever = tst.VaultRetriever(args.index, device)
    extra = {k: v for k, v in (("min_p", args.min_p), ("dry", args.dry)) if v}
    if args.arm_temp is not None:
        extra["temp"] = args.arm_temp
    c77.SAMPLER_EXTRA.update(extra)
    if extra:
        print(f"[sampler] {extra}")

    # ---- single-turn: reuse cycle77's banks + arms verbatim ----
    qbank = c77.build_qbank(args.companies, args.n_companies)
    if args.qset in ("hard", "both"):
        qbank += c77.build_hard_qbank(args.companies, args.n_companies, seed=0)
    rows = []
    for i, item in enumerate(qbank, 1):
        rec = {"q": item["q"], "gold": item["gold"], "src": item["src"], "kind": item.get("kind")}
        for a in ("A", "B"):
            rec[a] = c77.run_arm(a, item, model, sp, cfg, device, retriever, args)
        rows.append(rec)
        print(f"[{i:>2}/{len(qbank)}] {item['q']:<44} "
              f"A:{'Y' if rec['A']['hit'] else '.'} B:{'Y' if rec['B']['hit'] else '.'}")
    single = report(rows, "B", f"single-turn ({args.qset})")

    # ---- multi-turn probe: scripted 3-entity convos in the run_rag serving format ----
    import random
    ents = [e for e in _company_entities(args.companies) if e["year"] or e["founders"] or e["hq"]]
    random.Random(1).shuffle(ents)
    year_re = re.compile(r"\b(1[89]\d\d|20\d\d)\b")

    def gold_facts(e):
        g = set()
        if e["year"]:
            g.add(e["year"])
        s = c77.founder_surname(e["founders"])
        if s:
            g.add(s.lower())
        if e["hq"]:
            g.add(e["hq"].split(",")[0].strip().lower())
        return g

    turns_total = echo_n = contam_n = fu_n = fu_hit = 0
    probe_rows = []
    n_convos = min(args.probe_convos, len(ents) // 3)
    for ci in range(n_convos):
        group = ents[ci * 3:(ci + 1) * 3]
        history, prev_ans, prev_entity = [], "", None
        for e in group:
            for q, gold in [(f"What is {e['name']}?", None),
                            (("When was it founded?", e["year"]) if e["year"] else
                             ("Where is it based?", e["hq"].split(",")[0].strip() if e["hq"] else None))]:
                if gold is None and q.startswith(("When", "Where")):
                    continue
                _inc, _exc = c77._route(q)
                results = [r for r in retriever.search(f"{e['name']} {q}", k=args.k,
                                                       types=_inc, exclude_types=_exc)
                           if r[2] >= args.min_score]
                ctx = tst.fit_context(sp, results, 300) if results else None
                prompt = build_prompt(q, context=ctx, history=history)
                ans, *_ = c77.gen(model, sp, prompt, device, 90, 0.1)
                ans = THINK_RE.sub("", ans).strip()
                turns_total += 1
                a_tok = content_tokens(ans)
                is_echo = (prev_ans and prev_entity != e["name"]
                           and overlap(a_tok, content_tokens(prev_ans))
                           > overlap(a_tok, content_tokens(ctx or e["ctx"])))
                is_contam = (prev_entity and prev_entity != e["name"]
                             and any(g in ans.lower() for g in prev_gold))
                if is_echo:
                    echo_n += 1
                if is_contam:
                    contam_n += 1
                if gold:
                    fu_n += 1
                    fu_hit += int(str(gold).lower() in ans.lower())
                probe_rows.append({"convo": ci, "entity": e["name"], "q": q, "answer": ans,
                                   "echo": is_echo, "contam": is_contam,
                                   "gold": gold, "hit": (str(gold).lower() in ans.lower()) if gold else None})
                history.append((q, ans))
                prev_ans = ans
            prev_entity = e["name"]
            prev_gold = gold_facts(e)
    print(f"\n== multi-turn probe: {n_convos} convos, {turns_total} turns ==")
    print(f"echo rate:          {echo_n}/{turns_total} = {echo_n/max(turns_total,1):.1%}")
    print(f"contamination rate: {contam_n}/{turns_total} = {contam_n/max(turns_total,1):.1%}")
    print(f"follow-up accuracy: {fu_hit}/{fu_n} = {fu_hit/max(fu_n,1):.1%}")

    ckname = os.path.basename(os.path.dirname(args.ckpt)) or "ckpt"
    out = args.out or f"results/cycle79_taxonomy_{args.qset}_{ckname}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"single_turn": single, "rows": rows,
               "probe": {"convos": n_convos, "turns": turns_total, "echo": echo_n,
                         "contam": contam_n, "followup_n": fu_n, "followup_hit": fu_hit,
                         "rows": probe_rows}},
              open(out, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Cycle 79: auto-bucketed error taxonomy")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--from-json", default=None, help="bucket saved cycle77 rows (CPU)")
    ap.add_argument("--arm", default="B", help="arm to bucket in --from-json mode")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b", "4b"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                    help="bf16 halves resident weights; required for 4b on a 16 GB card")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=12)
    ap.add_argument("--qset", default="both", choices=["facts", "hard", "both"])
    ap.add_argument("--probe-convos", type=int, default=12)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--arm-temp", type=float, default=None,
                    help="override the 0.1 answer temperature of every arm + the probe (sampler A/B)")
    ap.add_argument("--min-p", type=float, default=0.0, help="min-p for answer decoding; 0 = off")
    ap.add_argument("--dry", type=float, default=0.0, help="DRY multiplier for answer decoding; 0 = off")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.selftest:
        selftest()
    elif args.from_json:
        run_from_json(args.from_json, args.arm)
    elif args.live:
        run_live(args)
    else:
        print("pick one: --selftest | --from-json PATH | --live")


if __name__ == "__main__":
    main()
