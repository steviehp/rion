"""
cycle90_fact_audit.py -- the regression harness cycle85 should have been.

WHY THIS EXISTS. cycle85 reported the fact tool at 6/6 against the model's 4/6
and it was wired into run_rag.py on that number. Both halves of that measurement
were broken:

  1. COVERAGE. cycle77.build_qbank does `sorted(files)` then breaks once it has
     n_companies notes, so the bank is AMD..BYD -- the first 12 of 95. Every one
     of the five companies the tool answered as a DIFFERENT company (OpenAI,
     Nissan, Renault, Volkswagen, Runway) sits outside that window.
  2. INDEPENDENCE. Its gold answers are parsed from the `## Facts` block, which
     the vault backfill generated from the same values it wrote into frontmatter.
     The tool was graded against its own source, so 6/6 measured YAML parsing.
     A tool that resolved every question to the wrong company could still score
     6/6 as long as it read that company's frontmatter correctly.

So this audit grades the axis that actually broke -- ENTITY RESOLUTION -- which
needs no gold values at all. "When was <X> founded?" must resolve to X. That is
checkable against the filename, independent of anything the tool reads.

WHAT IT MEASURES
  resolution   all 95 notes x 3 fields. Did the tool land on the named company?
  abstention   adversarial shapes that MUST return None. The pre-fix module
               abstained 0 times in 285 questions; abstention is the only thing
               standing between a lookup miss and a confident wrong answer,
               because run_rag.py short-circuits on a hit and never reaches
               the model.
  display      the rendered company name must be the note's own name. Building
               it from the filename printed "Johnson Johnson", "Mercedes Benz"
               and "Twitter X" -- right company, wrong name. No note in the
               12-note bank has an ampersand, parenthesis or meaningful hyphen,
               so this was invisible until cycle79 ran at full coverage.
  agreement    frontmatter vs the `## Facts` prose. Same origin, so this is a
               vault-consistency check, NOT an accuracy check -- it catches a
               note edited in one place and not the other. Labelled as such.
  compare      seeded pairwise "founded first" questions, ordered against years
               parsed from prose rather than from frontmatter.
  aliases      tier census + every recorded collision.

Exit code is 1 on any hard failure, so this can gate a commit.

Usage:
  python cycles/cycle90_fact_audit.py
  python cycles/cycle90_fact_audit.py --json results/cycle90.json
  python cycles/cycle90_fact_audit.py --verbose
"""
import os
import re
import sys
import json
import glob
import random
import argparse

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLES_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_DIR)
sys.path.append(CYCLES_DIR)

from src.fact_lookup import FactStore

YEAR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")

# Questions that MUST come back None. Each one is a shape where answering at all
# means printing something confident and skipping the model entirely.
MUST_ABSTAIN = [
    ("Who founded Anthropic and OpenAI?",            "two entities, no ordering"),
    ("Where are Apple and Microsoft headquartered?", "two entities, no ordering"),
    ("Was Adidas founded before Audi?",              "yes/no, not a pick-one"),
    ("Where was BMW founded?",                       "founding location != headquarters"),
    ("Where was Ford founded?",                      "founding location != headquarters"),
    ("What is 47 * 89?",                             "arithmetic belongs to calc"),
    ("Hello, how are you?",                          "no intent"),
    ("When was Wayne Enterprises founded?",          "no such note"),
    ("What color is the Ferrari logo?",              "intent-less field"),
    # `known_for` slices that are categories, not products. Aliasing these would
    # bind a common noun to a company and answer confidently about it.
    ("Who founded the maker of the fuels?",           "category, not a product"),
    ("Who founded the maker of the investment banking?", "category, not a product"),
]

# Pinned regressions: the exact five hijacks, by canonical name. A single-pass
# alias build rebinds these to the citing note, so if this list ever fails the
# tier ordering in FactStore.__init__ has been undone.
PINNED = [
    ("When was OpenAI founded?",              "openai"),
    ("Who founded OpenAI?",                   "openai"),
    ("Where is Nissan headquartered?",        "nissan"),
    ("When was Renault founded?",             "renault"),
    ("When was Runway founded?",              "runway"),
    ("Where is Volkswagen headquartered?",    "volkswagen"),
    # indirect resolution must survive the fix -- tier 3 is what powers it
    ("Who founded the maker of the Claude model family?", "anthropic"),
    # tier 4: product -> maker from the car fixtures' structured Make/Model.
    # These notes are NOT in the retrieval index; they are a resolution table only.
    ("Who founded the maker of the 911?",     "porsche"),
    ("Who founded the maker of the C-Class?", "mercedes-benz"),
    # punctuated names must survive alias normalisation (see _norm)
    ("When was Johnson & Johnson founded?",   "johnson-johnson"),
    ("When was Twitter (X) founded?",         "twitter-x"),
]


# Names that a filename cannot represent. `stem.replace("-", " ")` printed the
# right company under the wrong name -- "Johnson Johnson", "Mercedes Benz",
# "Twitter X". None of these appear in the 12-note bank, so the display bug was
# invisible until cycle79 ran at full coverage: the lookup was correct and the
# grader marked it wrong, which read as five compare failures that did not exist.
DISPLAY_PINS = [
    ("johnson-johnson",    "Johnson & Johnson"),
    ("mercedes-benz",      "Mercedes-Benz"),
    ("twitter-x",          "Twitter (X)"),
    ("alphabet-google",    "Alphabet (Google)"),
    ("hp-hewlett-packard", "HP (Hewlett-Packard)"),
    ("bmw",                "BMW"),          # filename casing must survive
    ("xai",                "xAI"),
]


def audit_display(fs):
    """Every rendered name must be the note's own name.

    Also checks the whole vault, not just the pins: a name that disagrees with
    the `- Name:` line is a name the user will see and not recognise.
    """
    bad = [(c, want, fs._display(c)) for c, want in DISPLAY_PINS
           if fs._display(c) != want]
    drift = []
    for canon in sorted(fs.facts):
        want = fs.display.get(canon)
        if want and fs._display(canon) != want:
            drift.append(canon)
    print(f"display      {len(DISPLAY_PINS)-len(bad)}/{len(DISPLAY_PINS)} pinned names render correctly"
          f"   ({len(drift)} of {len(fs.facts)} notes disagree with their H1)")
    for canon, want, got in bad:
        print(f"    WRONG  {canon}: renders \"{got}\", note is called \"{want}\"")
    return {"n": len(DISPLAY_PINS), "failed": len(bad), "drift": len(drift),
            "detail": [list(b) for b in bad]}


def prose_field(text, label):
    """Read a value from the `## Facts` block, NOT from frontmatter."""
    m = re.search(rf"^- {label}:\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else None


def load_notes(companies_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(companies_dir, "*.md"))):
        stem = os.path.basename(path)[:-3]
        out.append((stem, stem.lower(), stem.replace("-", " "),
                    open(path, encoding="utf-8", errors="ignore").read()))
    return out


def audit_resolution(fs, notes, verbose):
    """Every company, every field. Gold is the FILENAME, so this cannot be
    satisfied by reading the wrong note's frontmatter correctly."""
    wrong, abstain, ok = [], [], 0
    for _stem, canon, name, _text in notes:
        for q in (f"When was {name} founded?",
                  f"Who founded {name}?",
                  f"Where is {name} headquartered?"):
            hit = fs.answer(q)
            if hit is None:
                abstain.append(q)
            elif hit["entities"][0] != canon:
                wrong.append((q, hit["entities"][0], canon))
            else:
                ok += 1
    tot = len(notes) * 3
    print(f"resolution   {ok}/{tot} = {100*ok/tot:5.1f}%   "
          f"wrong {len(wrong)}   abstain {len(abstain)}")
    for q, got, want in wrong:
        print(f"    WRONG  {q:<48} -> {got}  (want {want})")
    if verbose:
        for q in abstain:
            print(f"    abstain  {q}")
    return {"n": tot, "ok": ok, "wrong": len(wrong), "abstain": len(abstain),
            "wrong_detail": [list(w) for w in wrong]}


def audit_abstention(fs, verbose):
    bad = []
    for q, why in MUST_ABSTAIN:
        hit = fs.answer(q)
        if hit is not None:
            bad.append((q, why, hit["answer"]))
        elif verbose:
            print(f"    ok  abstained: {q}")
    n = len(MUST_ABSTAIN)
    print(f"abstention   {n-len(bad)}/{n} shapes correctly refused")
    for q, why, ans in bad:
        print(f"    ANSWERED  {q}\n              -> \"{ans}\"  ({why})")
    return {"n": n, "failed": len(bad), "detail": [list(b) for b in bad]}


def audit_agreement(fs, notes, verbose):
    """frontmatter vs `## Facts` prose. SAME ORIGIN -- a consistency check on the
    vault, not an accuracy check on the tool. Reported separately for that
    reason; treating it as accuracy is the mistake cycle85 made."""
    labels = {"founded": "Founded", "founders": "Founders",
              "headquarters": "Headquarters"}
    drift, n = [], 0
    for _stem, canon, _name, text in notes:
        for field, label in labels.items():
            said = prose_field(text, label)
            if said is None:
                continue
            n += 1
            have = (fs.get(canon, field) or "").strip()
            # the tool strips wikilink markup for display; the prose keeps it
            said_norm = re.sub(r"\[\[([^\]|#]+?)(?:\|([^\]]+?))?\]\]",
                               lambda m: (m.group(2) or m.group(1).replace("-", " ")),
                               said).strip()
            if have != said_norm:
                drift.append((canon, field, have, said_norm))
    print(f"agreement    {n-len(drift)}/{n} frontmatter values match the prose "
          f"(vault consistency, not accuracy)")
    for canon, field, have, said in drift[:10]:
        print(f"    DRIFT  {canon}.{field}\n           fm:    {have}\n           prose: {said}")
    if len(drift) > 10:
        print(f"    ... {len(drift)-10} more")
    return {"n": n, "drift": len(drift),
            "detail": [list(d) for d in drift[:25]]}


def audit_compare(fs, notes, pairs, seed, verbose):
    """Pairwise "founded first", ordered against years read from PROSE."""
    dated = []
    for _stem, canon, name, text in notes:
        m = YEAR_RE.search(prose_field(text, "Founded") or "")
        if m:
            dated.append((canon, name, int(m.group(1))))
    rng = random.Random(seed)
    ok, wrong, abstain = 0, [], 0
    for _ in range(pairs):
        (a_c, a_n, a_y), (b_c, b_n, b_y) = rng.sample(dated, 2)
        if a_y == b_y:
            continue
        q = f"Which company was founded first, {a_n} or {b_n}?"
        hit = fs.answer(q)
        if hit is None:
            abstain += 1
            continue
        want = a_c if a_y < b_y else b_c
        if hit["entities"][0] == want:
            ok += 1
        else:
            wrong.append((q, hit["answer"], want))
    n = ok + len(wrong) + abstain
    print(f"compare      {ok}/{n} = {100*ok/max(n,1):5.1f}%   "
          f"wrong {len(wrong)}   abstain {abstain}")
    for q, ans, want in wrong[:10]:
        print(f"    WRONG  {q}\n           -> \"{ans}\"  (want {want})")
    return {"n": n, "ok": ok, "wrong": len(wrong), "abstain": abstain,
            "detail": [list(w) for w in wrong[:25]]}


def audit_pinned(fs):
    bad = []
    for q, want in PINNED:
        hit = fs.answer(q)
        got = hit["entities"][0] if hit else None
        if got != want:
            bad.append((q, got, want))
    print(f"pinned       {len(PINNED)-len(bad)}/{len(PINNED)} known regressions held")
    for q, got, want in bad:
        print(f"    REGRESSED  {q}  -> {got}  (want {want})")
    return {"n": len(PINNED), "failed": len(bad),
            "detail": [list(b) for b in bad]}


def audit_aliases(fs, verbose):
    from collections import Counter
    tiers = Counter(fs.tier.values())
    reach = set(fs.alias.values())
    orphan = [c for c in sorted(fs.facts) if c not in reach]
    print(f"aliases      {len(fs.alias)} total  "
          f"(tier1 stem {tiers[1]}, tier2 H1 {tiers[2]}, tier3 link {tiers[3]}, "
          f"tier4 product {tiers[4]}, tier5 known-for {tiers[5]})   "
          f"unreachable notes: {len(orphan)}")
    for c in orphan:
        print(f"    UNREACHABLE  {c}  -- no alias resolves here")
    seen = set()
    shown = 0
    for a, kept, dropped, _t in fs.conflicts:
        if a in seen:
            continue
        seen.add(a)
        if verbose or shown < 8:
            print(f"    collision  \"{a}\": kept {kept}, dropped {dropped}")
            shown += 1
    extra = len(seen) - shown
    if extra > 0:
        print(f"    ... {extra} more distinct collisions (--verbose for all)")
    return {"total": len(fs.alias), "tier1": tiers[1], "tier2": tiers[2],
            "tier3": tiers[3], "tier4": tiers[4], "tier5": tiers[5],
            "unreachable": orphan,
            "collisions": len(seen)}


def main():
    ap = argparse.ArgumentParser(description="Fact tool regression audit (all 95 notes)")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--pairs", type=int, default=300, help="pairwise compare samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    fs = FactStore(args.companies)
    notes = load_notes(args.companies)
    print(f"cycle90 -- fact tool audit over {len(notes)} company notes "
          f"(cycle85's bank covered 12)\n")

    out = {}
    out["resolution"] = audit_resolution(fs, notes, args.verbose)
    out["abstention"] = audit_abstention(fs, args.verbose)
    out["pinned"] = audit_pinned(fs)
    out["display"] = audit_display(fs)
    out["compare"] = audit_compare(fs, notes, args.pairs, args.seed, args.verbose)
    out["agreement"] = audit_agreement(fs, notes, args.verbose)
    out["aliases"] = audit_aliases(fs, args.verbose)

    hard = (out["resolution"]["wrong"] + out["abstention"]["failed"]
            + out["pinned"]["failed"] + out["compare"]["wrong"]
            + out["display"]["failed"]
            + len(out["aliases"]["unreachable"]))
    print()
    if hard:
        print(f"FAIL -- {hard} hard failures. The tool short-circuits run_rag.py, "
              f"so each one is an unrecoverable wrong answer.")
    else:
        print("PASS -- no wrong entity, no unreachable note, every must-abstain "
              "shape refused.")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=2)
        print(f"JSON -> {args.json}")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
