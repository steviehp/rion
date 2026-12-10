"""
cycle77_tst_ablation.py -- Does calling the 500M three times beat calling it once?

Fair A/B/C test of the Think-Search-Think hypothesis (Cycle 76). Same model, same questions,
same retrieval settings. Four arms:

  A  no-retrieval, 1 call        -> pure parametric floor
  B  1-call RAG (retrieve on the RAW question) -> the real thing TST must beat
  C  TST, 3 calls (think -> emit <search> -> retrieve -> answer)   [Cycle 76 as written]
  C+ TST with fallback: if the model emits no <search>, retrieve on the raw question anyway

Why the extra arms: running C alone proves nothing. If C beats B it might only be because the model
wrote a better query (a 2-call win). And if the model can't emit <search> (the observed failure — it
just greets), C silently degrades to "no retrieval" and *loses* to B. C+ shows how much a cheap
fallback rescues it. The `search_fire` metric is the key diagnostic.

Question bank is auto-built from the company notes' own facts (founded / founder / HQ), so gold
answers are guaranteed to live in the vault and are objectively checkable.

Usage:
  python cycles/cycle77_tst_ablation.py --ckpt checkpoints/rion-500m-rag/best.pt --n-companies 12
  python cycles/cycle77_tst_ablation.py --arms A,B,C,C+ --qset both
"""

import os
import re
import sys
import io
import json
import time
import random
import argparse
import contextlib

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

import torch  # noqa: E402
# Reuse Cycle 76's ACTUAL code so we test the real thing (no drift / no re-implementation).
import cycle76_think_search_think as tst  # noqa: E402
from src.rion_transformer import RionTransformer, RionConfig  # noqa: E402

STOP = ("### User:", "### System:", "### Context:", "### Assistant:", "### Answer:", "### Thoughts:")


def silent(fn, *a, **k):
    """Run a (noisy, streaming) generate call but swallow its stdout; return its value."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ---------------------------------------------------------------------------
# Question bank — derived from the company notes so gold answers are in-vault
# ---------------------------------------------------------------------------
BAD_FOUNDER_RE = re.compile(r"^(founded|established|created|unknown|n/?a)\b", re.I)

# Organisation words. A founders field naming a company, a ministry or a merger
# still passes the "2-4 words, capitalised last word" person test, so it has to
# be excluded by name.
ORG_RE = re.compile(
    r"\b(front|group|compan(y|ies)|corporation|corp|ltd|inc|holdings|automobiles|"
    r"banks?|consortium|ministry|government|institute|university|association|"
    r"board|committee|merger|state|motors|industries|works|labs?)\b", re.I)

# A product carries a capital or a digit; a category does not.
PRODUCT_RE = re.compile(r"[A-Z0-9]")

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+?)(?:\|([^\]]+?))?\]\]")


def _flat(name):
    return re.sub(r"[^a-z0-9 ]", " ", (name or "").lower())


def founder_surname(founders, company=None):
    """Gold answer for a "who founded X" question, or None when the field is not
    a person.

    Hardened three times, each after a real gold bug:

      2026-07-03  BMW's note said "Founded in Munich", so the gold became the
                  CITY; "Stanford PhD students from the Stanford AI Lab" gave
                  "Lab". -> reject fields opening with a verb, require 2-4 words.

      2026-08-26  Organisations still passed the person test. "the German Labour
                  Front" -> "Front", "Mitsubishi Heavy Industries" -> "Industries",
                  "merger of Exxon and Mobil" -> "Exxon". None is a founder, and
                  each produced a question with an unanswerable gold. -> ORG_RE.

      2026-08-26  Eponymous companies made the question AUTO-SATISFIABLE. scored()
                  is a bare substring test, so "Who founded Ferrari?" with gold
                  "Ferrari" passes on any answer naming the company -- including
                  "Ferrari was founded in 1939", which is the wrong FIELD, the
                  precise error this bank exists to detect. 18 founder and 17
                  indirect questions were gradeable without naming a founder.
                  -> when the surname is already in the company name, the gold
                  becomes the founder's FULL name ("Enzo Ferrari"), which an
                  answer has to actually produce.

    `company` is optional so the three existing single-arg callers keep working;
    without it the eponymous check is skipped.
    """
    if not founders or BAD_FOUNDER_RE.match(founders.strip()):
        return None
    first = re.split(r"\s+and\s+|,", founders)[0].strip()
    first = re.sub(r"[^A-Za-z ].*", "", first).strip()
    words = first.split()
    if not 2 <= len(words) <= 4 or ORG_RE.search(first):
        return None
    surname = words[-1]
    if not (len(surname) > 2 and surname[0].isupper()):
        return None
    if company and surname.lower() in _flat(company).split():
        full = " ".join(words)
        return full if _flat(full) not in _flat(company) else None
    return surname


def known_for_product(known):
    """First item in `known_for` that names a PRODUCT rather than a category.

    The old version took the first comma/and-separated item unconditionally,
    which asked "Who founded the maker of the fuels?", "...the coffee?",
    "...the investment banking?" -- 10 of 69 indirect questions named a category
    that dozens of companies make, so there was no single right answer to find.
    A product carries a capital or a digit ("3 Series", "911", "Pepsi"); a
    category does not ("fuels", "routers", "athletic shoes").
    """
    for part in re.split(r",|\band\b", known or ""):
        item = WIKILINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), part).strip()
        item = re.sub(r"^(the|a|an)\s+", "", item, flags=re.I).strip(" .\"'")
        if 2 < len(item) < 30 and PRODUCT_RE.search(item):
            return item
    return None


def build_qbank(companies_dir, n_companies):
    year_re = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
    qs = []
    files = sorted(f for f in os.listdir(companies_dir) if f.endswith(".md"))
    for fn in files:
        note = fn[:-3]
        text = open(os.path.join(companies_dir, fn), encoding="utf-8", errors="ignore").read()
        def field(label):
            m = re.search(rf"^- {label}:\s*(.+)$", text, re.M)
            return m.group(1).strip() if m else None
        name = field("Name") or note.replace("-", " ")
        founded, founders, hq = field("Founded"), field("Founders"), field("Headquarters")
        if founded:
            ym = year_re.search(founded)
            if ym:
                qs.append(dict(q=f"When was {name} founded?", gold=ym.group(1), src=note, kind="founded"))
        surname = founder_surname(founders, name)
        if surname:
            qs.append(dict(q=f"Who founded {name}?", gold=surname, src=note, kind="founder"))
        if hq:
            city = hq.split(",")[0].strip()
            if len(city) > 2:
                qs.append(dict(q=f"Where is {name} headquartered?", gold=city, src=note, kind="hq"))
        if len({d["src"] for d in qs}) >= n_companies:
            break
    return qs


def build_hard_qbank(companies_dir, n_companies, seed=0):
    """Harder set that stresses what TST is *for*: cases where the raw question is a bad search key or
    one retrieval isn't enough. Two kinds, both auto-scorable:
      - indirect: name the entity by its PRODUCT, not its name ('who founded the maker of the iPhone?')
                  -> the model must resolve product -> company before it can answer.
      - compare : two companies, which was founded first -> needs TWO facts + a comparison."""
    rng = random.Random(seed)
    year_re = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
    cos = []
    for fn in sorted(f for f in os.listdir(companies_dir) if f.endswith(".md")):
        note = fn[:-3]
        text = open(os.path.join(companies_dir, fn), encoding="utf-8", errors="ignore").read()
        def field(label):
            m = re.search(rf"^- {label}:\s*(.+)$", text, re.M)
            return m.group(1).strip() if m else None
        name = field("Name") or note.replace("-", " ")
        founded, founders, known = field("Founded"), field("Founders"), field("Known for")
        yr = int(year_re.search(founded).group(1)) if founded and year_re.search(founded) else None
        product = known_for_product(known)
        cos.append(dict(note=note, name=name, yr=yr, founders=founders, product=product))
        if len(cos) >= max(n_companies, 8):
            break

    qs = []
    # indirect (product -> founder)
    # A product two companies both claim has no single right answer, so the
    # question is unanswerable rather than hard. Drop it instead of guessing.
    claimed = {}
    for c in cos:
        if c["product"]:
            claimed.setdefault(c["product"].lower(), set()).add(c["note"])
    for c in cos:
        if c["product"] and len(claimed[c["product"].lower()]) > 1:
            continue
        surname = founder_surname(c["founders"], c["name"]) if c["product"] else None
        if surname:
            qs.append(dict(q=f"Who founded the maker of the {c['product']}?", gold=surname,
                           src=c["note"], kind="indirect"))
    # comparison (two companies, distinct years)
    dated = [c for c in cos if c["yr"]]
    rng.shuffle(dated)
    for i in range(0, len(dated) - 1, 2):
        a, b = dated[i], dated[i + 1]
        if a["yr"] == b["yr"]:
            continue
        older = a if a["yr"] < b["yr"] else b
        qs.append(dict(q=f"Which company was founded first, {a['name']} or {b['name']}?",
                       gold=older["name"], src=older["note"], kind="compare"))
    rng.shuffle(qs)
    return qs


THINK_RE = re.compile(r"<thinking>.*?</thinking>\s*", re.S)


def strip_thinking(text):
    return THINK_RE.sub("", text or "").strip()


def scored(answer, gold):
    # score only the visible answer: an inline <thinking> naming the compared entities
    # (Cycle 81 ckpts) must not fake a substring hit
    return gold.lower() in strip_thinking(answer).lower()


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------
SAMPLER_EXTRA = {}  # e.g. {"min_p": 0.05, "dry": 0.8, "temp": 0.3}; set by cycle79 for sampler A/Bs


def gen(model, sp, prompt, device, max_new, temp):
    kw = dict(SAMPLER_EXTRA)
    temp = kw.pop("temp", temp)
    return silent(tst.generate_stream, model, sp, prompt, device,
                  max_new=max_new, temp=temp, stop_strings=STOP, **kw)


_FACTSTORE = None


def _route(query):
    """Cycle 85: keep person/place notes out of the top-k for company-fact
    questions. A founder's own note is semantically close but factually useless
    for "founded first" -- it names no year. Unfiltered, these cost 9.4pp."""
    global _FACTSTORE
    try:
        from src.fact_lookup import FactStore, route_types
        if _FACTSTORE is None:
            _FACTSTORE = FactStore()
        return route_types(query, _FACTSTORE)
    except Exception:
        return None, None


def _entity_hits(retriever, query, k, inc, exc):
    """Cycle 89: per-entity budget for multi-entity questions. [] means 'use flat'."""
    try:
        from src.fact_lookup import per_entity_search, FactStore
        global _FACTSTORE
        if _FACTSTORE is None:
            _FACTSTORE = FactStore()
        ents = _FACTSTORE.entities_in(query)
        if len(ents) < 2:
            return []
        return per_entity_search(retriever, ents, FactStore.intent(query) or "",
                                 per=2, k_cap=max(k, 2 * len(ents)),
                                 types=inc, exclude_types=exc)
    except Exception:
        return []


def retrieve_context(retriever, sp, cfg, queries, k, min_score, reserve):
    hits, files = [], set()
    for query in queries:
        inc, exc = _route(query)
        found = _entity_hits(retriever, query, k, inc, exc)
        if not found:
            found = retriever.search(query, k=k, types=inc, exclude_types=exc)
        for txt, f, s in found:
            if s >= min_score:
                hits.append((txt, f, s)); files.add(os.path.basename(f)[:-3])
    if not hits:
        return "", files
    uniq = {}
    for txt, f, s in hits:
        key = (f, txt[:100])
        if key not in uniq or s > uniq[key][2]:
            uniq[key] = (txt, f, s)
    ordered = sorted(uniq.values(), key=lambda x: x[2], reverse=True)
    budget = max((cfg.context_length - reserve) // 2, 128)
    return tst.fit_context(sp, ordered, budget), files


def run_arm(arm, item, model, sp, cfg, device, retriever, args):
    q = item["q"]
    t0 = time.time()
    files, fired = set(), None

    if arm == "A":                                   # no retrieval, 1 call
        ans, *_ = gen(model, sp, tst.build_answer_prompt(q, "", ""), device, args.max_new, 0.1)

    elif arm == "B":                                 # 1-call RAG on the raw question
        ctx, files = ("", set())
        if retriever:
            ctx, files = retrieve_context(retriever, sp, cfg, [q], args.k, args.min_score, args.max_new + 200)
        ans, *_ = gen(model, sp, tst.build_answer_prompt(q, ctx, ""), device, args.max_new, 0.1)

    else:                                            # C / C+  (TST)
        thoughts, *_ = gen(model, sp, tst.build_think_prompt(q), device, 150, args.temp)
        queries = [x.strip() for x in re.findall(r"<search>(.*?)</search>", thoughts, re.DOTALL) if x.strip()]
        fired = bool(queries)
        if not queries and arm == "C+":              # fallback: retrieve on raw question
            queries = [q]
        ctx = ""
        if retriever and queries:
            reserve = args.max_new + len(sp.Encode(thoughts)) + 200
            ctx, files = retrieve_context(retriever, sp, cfg, queries, args.k, args.min_score, reserve)
        ans, *_ = gen(model, sp, tst.build_answer_prompt(q, ctx, thoughts), device, args.max_new, 0.1)

    return dict(answer=ans.strip(), hit=scored(ans, item["gold"]),
                ret_hit=item["src"] in files, fired=fired, dt=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description="TST ablation: 1 call vs 3 calls on the 500M")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag/best.pt")
    ap.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b"])
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n-companies", type=int, default=12)
    ap.add_argument("--qset", default="facts", choices=["facts", "hard", "both"],
                    help="facts = single-note lookups (default); hard = indirect + comparison; both = union")
    ap.add_argument("--arms", default="A,B,C,C+")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.2, help="temperature for the THINK call")
    ap.add_argument("--out", default=None,
                    help="default: results/tst_ablation_{qset}_{ckpt-dir}.json (per-run files; "
                         "the old fixed name overwrote pre/post-retrain rows twice)")
    args = ap.parse_args()
    if not args.out:
        ck = os.path.basename(os.path.dirname(args.ckpt)) or "ckpt"
        args.out = f"results/tst_ablation_{args.qset}_{ck}.json"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval().to(device)

    retriever = tst.VaultRetriever(args.index, device) if os.path.exists(args.index) else None
    if retriever is None:
        print("WARNING: no vault index — arms B/C/C+ cannot retrieve; only A is meaningful.")

    qbank = []
    if args.qset in ("facts", "both"):
        qbank += build_qbank(args.companies, args.n_companies)
    if args.qset in ("hard", "both"):
        qbank += build_hard_qbank(args.companies, args.n_companies, seed=0)
    print(f"Question bank: {len(qbank)} questions ({args.qset}) | arms: {arms} | device: {device}\n")

    agg = {a: dict(hit=0, ret=0, fired=0, dt=0.0) for a in arms}
    rows = []
    for i, item in enumerate(qbank, 1):
        rec = {"q": item["q"], "gold": item["gold"], "src": item["src"], "kind": item.get("kind")}
        line = f"[{i:>2}/{len(qbank)}] {item['q']:<44} gold={item['gold']:<16}"
        for a in arms:
            r = run_arm(a, item, model, sp, cfg, device, retriever, args)
            rec[a] = r
            agg[a]["hit"] += r["hit"]; agg[a]["ret"] += r["ret_hit"]; agg[a]["dt"] += r["dt"]
            if r["fired"]:
                agg[a]["fired"] += 1
            line += f" | {a}:{'Y' if r['hit'] else '.'}"
        rows.append(rec)
        print(line)

    n = len(qbank)
    print("\n" + "=" * 62)
    print(f"{'arm':<4} {'accuracy':>10} {'retr-hit':>10} {'search-fire':>12} {'avg s/turn':>11}")
    print("-" * 62)
    for a in arms:
        g = agg[a]
        fire = f"{g['fired']/n*100:5.1f}%" if a in ("C", "C+") else "   n/a"
        print(f"{a:<4} {g['hit']/n*100:9.1f}% {g['ret']/n*100:9.1f}% {fire:>12} {g['dt']/n:10.2f}s")
    print("=" * 62)
    print("Read: B is the bar. C only wins if it clears B *and* search-fire is high; "
          "if C<B but C+≈B, the model can't drive <search> yet — train the format or keep the fallback.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    summary = {a: {"accuracy": agg[a]["hit"]/n, "retrieval_hit": agg[a]["ret"]/n,
                   "search_fire": (agg[a]["fired"]/n if a in ("C", "C+") else None),
                   "avg_sec": agg[a]["dt"]/n} for a in arms}
    json.dump({"n": n, "arms": arms, "summary": summary, "rows": rows},
              open(args.out, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved per-question results + summary -> {args.out}")


if __name__ == "__main__":
    main()
