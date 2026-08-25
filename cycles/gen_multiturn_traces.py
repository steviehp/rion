"""
gen_multiturn_traces.py -- multi-turn SFT traces to kill the ECHO bug.

Cycle 78 exposed it: ask about Ford, then "What is Ferrari?" -> the model answers
"Ferrari is known for the Model T, Mustang, and F-150" (Ford's products, copied verbatim from the
previous turn) even though Ferrari's note was retrieved. Root cause: the SFT has ~no multi-turn
examples where consecutive turns answer about DIFFERENT entities, so the model learned "continue the
previous answer's pattern" instead of "attend to THIS turn's context."

Fix = conversations that force the opposite habit. Each conversation walks 3 entities with follow-ups:
    What is A?  -> A's desc            (context = A's note)
    When was it founded?  -> A's year  (follow-up: 'it' = A, resolves to current entity)
    What is B?  -> B's desc            (context = B's note)  <-- SHIFT: answer B despite A in history
    Who founded it?  -> B's founders   (follow-up: 'it' = B, NOT A)
    ... (C)

Entities = company notes (field-based; topic + follow-up) PLUS concept/model notes (prose-based;
topic turn only) so shifts also cross domains (company -> concept -> company). The first anti-echo
tune (rion-500m-rag-mt, 2026-07-02) proved 186 examples (~0.2% of the merged train split) get
drowned -- echo survived. Hence --upsample: train examples are duplicated N x AFTER the val split
(val stays unduplicated; no leakage), concentrating the signal to a few percent of the mix.

Every turn is one training example: prompt = build_prompt(question, context=current-note, history=prior
turns) using the REAL src/rag_prompt.build_prompt (so train-format == run_rag inference format). Loss is
masked to the answer. The anti-echo signal: given a history about other entities + THIS entity's note,
produce THIS entity's answer. The follow-ups teach pronoun resolution to the current topic.

Run:
    python cycles/gen_multiturn_traces.py --out data/multiturn_traces
    python cycles/gen_multiturn_traces.py --out data/rag_sft_v2_mt16 --merge data/rag_sft_v2_all --upsample 15
"""
import os
import re
import sys
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                     # cycles/

EOS_ID = 2
CTX_CHARS = 500
# Paraphrase variety: the mt2 chat test showed "what do you know about ford" hits the refusal
# head because only "What is X?" was ever trained. Same label, many phrasings.
TOPIC_TMPL = [
    "What is {n}?",
    "What do you know about {n}?",
    "Tell me about {n}.",
    "What can you tell me about {n}?",
    "What about {n}?",     # elliptical shift phrasing -- mt3 chat gave "a type of car"
    "How about {n}?",      # for "how about a ferrari" instead of the description
]
EXTRA_DIRS = "rion_memory/04-Concepts,rion_memory/03-Knowledge/models"


def _strip_frontmatter(text):
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            return text[end + 3:].strip()
    return text.strip()


def _field(body, label):
    m = re.search(rf"^- {label}:\s*(.+)$", body, re.M)
    return m.group(1).strip() if m else None


def _dewiki(s):
    """Vault text -> plain prose for a training label. Keeps the DISPLAY side of [[target|display]],
    and if any markup survives (a corrupted/runaway wikilink) drops the broken tail rather than emit
    brackets the model would learn to reproduce."""
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]|]+)\]\]", r"\1", s)
    if "[[" in s or "]]" in s:
        s = re.split(r"[\[\]]", s)[0].rstrip(" ,|")
    return s.strip()


def _desc(name, industry, known):
    if not industry:
        return f"{name} is a company."
    ind = industry[0].lower() + industry[1:]
    art = "an" if ind[:1] in "aeiou" else "a"
    d = f"{name} is {art} {ind} company"
    return d + (f" known for {known}." if known else ".")


def _first_sentence(body):
    """First prose sentence of a prose-style note (concepts/models) -> a 'What is X?' label."""
    text = re.sub(r"^#.*$", "", body, flags=re.M)            # drop headings
    for para in text.split("\n\n"):
        p = _dewiki(" ".join(para.split()))
        if len(p) > 30 and not p.startswith(("-", "|", "!", ">", "*")):
            m = re.match(r"(.+?\.)(\s|$)", p)
            return m.group(1) if m else (p[:200].rstrip() + ".")
    return None


def _company_entities(companies_dir):
    year_re = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
    ents = []
    for fn in sorted(f for f in os.listdir(companies_dir) if f.endswith(".md")):
        body = _strip_frontmatter(open(os.path.join(companies_dir, fn), encoding="utf-8", errors="ignore").read())
        name = _field(body, "Name") or fn[:-3].replace("-", " ")
        founded = _field(body, "Founded")
        year = year_re.search(founded).group(1) if founded and year_re.search(founded) else None
        c = dict(name=name, ctx=body[:CTX_CHARS], desc=_desc(name, _field(body, "Industry"), _field(body, "Known for")),
                 year=year, founders=_field(body, "Founders"), hq=_field(body, "Headquarters"),
                 known=_field(body, "Known for"))
        fparts = [_dewiki(c["desc"])]
        if c["year"] and c["founders"]:
            fparts.append(f"Founded in {c['year']} by {_dewiki(c['founders'])}.")
        elif c["year"]:
            fparts.append(f"Founded in {c['year']}.")
        elif c["founders"]:
            fparts.append(f"Founded by {_dewiki(c['founders'])}.")
        if c["hq"]:
            fparts.append(f"Based in {_dewiki(c['hq'])}.")
        c["facts"] = " ".join(fparts)
        if c["year"] or c["founders"] or c["hq"]:
            ents.append(c)
    return ents


def _prose_entities(d):
    """Concept/model notes: prose body, no fact fields -> topic turn only (widens the shift pool)."""
    dirstem = os.path.basename(d.rstrip("/\\"))
    ents = []
    for fn in sorted(f for f in os.listdir(d) if f.endswith(".md")):
        if fn[:-3] == dirstem:                               # skip the folder index note
            continue
        body = _strip_frontmatter(open(os.path.join(d, fn), encoding="utf-8", errors="ignore").read())
        m = re.search(r"^#\s+(.+)$", body, re.M)
        name = _dewiki(m.group(1)) if m else fn[:-3].replace("-", " ")
        name = re.sub(r"^Concept:?[-\s]*", "", name).strip()
        desc = _first_sentence(body)
        if name and desc:
            ents.append(dict(name=name, ctx=body[:CTX_CHARS], desc=desc,
                             year=None, founders=None, hq=None, known=None, facts=desc))
    return ents


def _thought(rec):
    """Rules-derived gold thought. v3 = SCRATCHPAD (2026-07-08): restate the ask, then WRITE THE
    FACTS DOWN, so the answer is a short-range copy from the thought (~30 tokens back) instead of
    long-range extraction from the full context. v2's payload-free thoughts drifted (copied the
    note header / the Warm line) and left the answer to fend for itself. Extraction-then-copy is
    this model's strongest measured skill (Cycle 75)."""
    name = rec["entity"]
    q = rec["q"].lower()
    if rec["kind"] == "topic":
        ask = f"The user is asking about {name}."
    elif "founded" in q and "who" not in q:
        ask = f"The user is asking when {name} was founded."
    elif "who founded" in q:
        ask = f"The user is asking who founded {name}."
    elif "based" in q or "headquarter" in q:
        ask = f"The user is asking where {name} is based."
    elif "known for" in q:
        ask = f"The user is asking what {name} is known for."
    else:
        ask = f"The user is asking a follow-up about {name}."
    return f"{ask} Notes: {rec['facts']}"


def gen_multiturn_records(companies_dir, n_convos, seed=0, extra_dirs=()):
    """Pure/testable (no torch): -> list of {history:[(q,a)...], q, context, answer, kind}."""
    rng = random.Random(seed)
    ents = _company_entities(companies_dir)
    for d in extra_dirs:
        if os.path.isdir(d):
            ents += _prose_entities(d)
    rng.shuffle(ents)

    records, convos = [], 0
    for i in range(0, len(ents) - 2, 3):
        group = ents[i:i + 3]
        if len(group) < 3:
            break
        demote_style = (convos % 2 == 1)     # odd convos = the post-demotion serving state
        history, warm = [], []
        for gi, c in enumerate(group):
            if demote_style and gi > 0:       # serving demotes BEFORE the prompt: Hot clears,
                for prev in group[:gi]:       # prior topics move to the Warm one-liner
                    nm = prev["name"].lower()
                    if nm not in warm:
                        warm.append(nm)
                history = []
            warm_line = ("Earlier in this conversation the user asked about: "
                         + ", ".join(warm) + ".") if warm else None          # == memory.warm_note()
            ctx = f"{warm_line}\n\n{c['ctx']}" if warm_line else c["ctx"]
            q = rng.choice(TOPIC_TMPL).format(n=c["name"])                  # topic (shift after the first)
            a = _dewiki(c["desc"])
            records.append(dict(history=list(history), q=q, context=ctx, answer=a, kind="topic",
                                entity=c["name"], facts=c["facts"]))
            history.append((q, a))
            opts = []                                                        # follow-ups on the SAME entity
            if c["year"]:
                opts.append(("When was it founded?", f"{c['name']} was founded in {c['year']}."))
            if c["founders"]:
                opts.append(("Who founded it?", f"{c['name']} was founded by {c['founders']}."))
            if c["hq"]:
                opts.append(("Where is it based?", f"{c['name']} is based in {c['hq']}."))
            if c["known"]:
                opts.append(("What are they known for?", f"{c['name']} is known for {c['known']}."))
            # CHAIN of 2 distinct follow-ups: consecutive same-entity turns must produce DIFFERENT
            # facts (mt2 repeated its own previous answer here -- the echo's same-entity cousin)
            for fq, fa in rng.sample(opts, min(2, len(opts))):
                fa = _dewiki(fa)                                             # dewiki BEFORE history: prompts
                records.append(dict(history=list(history), q=fq, context=ctx, answer=fa, kind="followup",
                                    entity=c["name"], facts=c["facts"]))
                history.append((fq, fa))                                     # must match inference (model's own
        convos += 1                                                          # clean answers), not vault markup
        if convos >= n_convos:
            break
    rng.shuffle(records)
    return records


def _concat_packed(p1, p2):
    import torch
    tokens = torch.cat([p1["tokens"], p2["tokens"]])
    off2 = p2["offsets"][1:] + int(p1["tokens"].numel())
    return {"tokens": tokens, "offsets": torch.cat([p1["offsets"], off2]),
            "label_start": torch.cat([p1["label_start"], p2["label_start"]])}


def main():
    ap = argparse.ArgumentParser(description="Generate anti-echo multi-turn SFT traces")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--extra-dirs", default=EXTRA_DIRS,
                    help="comma-separated prose-note dirs (topic turns only); '' to disable")
    ap.add_argument("--out", default="data/multiturn_traces")
    ap.add_argument("--n-convos", type=int, default=120)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--upsample", type=int, default=1,
                    help="duplicate TRAIN examples N x after the val split (val never duplicated)")
    ap.add_argument("--thinking", action="store_true",
                    help="emit BOTH copies of every record: plain system prompt -> plain answer, "
                         "THINK_HINT system prompt -> <thinking>gold thought</thinking> answer. "
                         "The contrast makes the hint a discriminative switch (think2 leaked "
                         "thoughts when served plain because it never saw the plain alternative)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", default=None, help="existing packed dataset dir to prepend")
    args = ap.parse_args()

    import torch
    import sentencepiece as spm
    from prepare_rag_data import pack
    from src.rag_prompt import build_prompt, SYSTEM_PROMPT, THINK_HINT   # the REAL run_rag template

    sp = spm.SentencePieceProcessor(); sp.Load(args.tokenizer)

    extra = [d.strip() for d in args.extra_dirs.split(",") if d.strip()]
    records = gen_multiturn_records(args.companies, args.n_convos, seed=args.seed, extra_dirs=extra)
    examples, skipped = [], 0
    def encode(r, thinking):
        sysmsg = SYSTEM_PROMPT + THINK_HINT if thinking else SYSTEM_PROMPT
        prompt = build_prompt(r["q"], context=r["context"] or None, history=r["history"],
                              system=sysmsg)
        label = f"<thinking>{_thought(r)}</thinking> {r['answer']}" if thinking else r["answer"]
        pids = sp.Encode(prompt)
        lids = sp.Encode(label) + [EOS_ID]
        return (pids + lids, len(pids)) if len(pids) + len(lids) <= args.max_len else None

    variants = (False, True) if args.thinking else (False,)
    groups = []                                  # per-RECORD groups: a record's plain+thinking
    for r in records:                            # twins are near-duplicates and must land on the
        g = []                                   # same side of the val split (else val leaks)
        for tk in variants:
            e = encode(r, tk)
            if e is not None:
                g.append(e)
            else:
                skipped += 1
        if g:
            groups.append(g)
    examples = [e for g in groups for e in g]
    print(f"Convos -> {len(records)} turn-examples ({skipped} too-long) "
          f"[{sum(1 for r in records if r['kind']=='topic')} topic / "
          f"{sum(1 for r in records if r['kind']=='followup')} follow-up]")

    random.Random(args.seed).shuffle(groups)
    val_size = min(args.val_size, len(examples) // 10)   # never let val swallow the train split
    if val_size < args.val_size:
        print(f"val-size clamped {args.val_size} -> {val_size} ({len(examples)} examples total)")
    val, train = [], []
    for g in groups:                             # record-level split: twins stay together
        (val if len(val) < val_size else train).extend(g)
    random.Random(args.seed).shuffle(train)
    if args.upsample > 1:                                # split FIRST, then duplicate train only
        train = train * args.upsample
        random.Random(args.seed + 1).shuffle(train)
        print(f"Upsampled train x{args.upsample} -> {len(train)} examples (val stays {len(val)})")
    train_packed, val_packed = pack(train), pack(val)

    if args.merge:
        for split in ("train", "val"):
            base = torch.load(os.path.join(args.merge, f"{split}.pt"), weights_only=True)
            merged = _concat_packed(base, train_packed if split == "train" else val_packed)
            if split == "train":
                train_packed = merged
            else:
                val_packed = merged
        print(f"Merged with {args.merge}.")

    os.makedirs(args.out, exist_ok=True)
    torch.save(train_packed, os.path.join(args.out, "train.pt"))
    torch.save(val_packed, os.path.join(args.out, "val.pt"))
    print(f"Saved -> {args.out}/train.pt ({len(train)} new examples), val.pt")


if __name__ == "__main__":
    main()
