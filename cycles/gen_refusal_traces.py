"""
gen_refusal_traces.py -- teach "the context does not contain that" as a first-class answer.

WHY. Fixing the no-context hallucination (refusal 3/7 -> 6/7) exposed the deeper
gap: refusal is inconsistent even WHEN context is present. Asked "Who is the
president of Atlantis?" with irrelevant chunks retrieved, the 4b regurgitated a
passage about Steve rather than declining. And with no context block at all it
invented "Wakanda Technologies was founded by Robert M. Wakanda in 1985."

Amending SYSTEM_PROMPT did nothing -- byte-identical output -- because a model
this size follows what it was TRAINED on. So the behaviour has to be trained.

FOUR REFUSAL SHAPES, each a distinct way the answer can be absent:
  mismatch   real question about A, context is about B and C
  fictional  invented entity, context is arbitrary real notes
  absent     real entity, correct context, but a field the notes never carry
             (revenue, CEO, employee count -- the vault has none of these)
  thin       context is a single low-signal fragment

BALANCE IS THE WHOLE DESIGN. A refusal-only set teaches refusing everything,
which would destroy the 92.5% the model already scores. Every batch is paired
with ANSWERABLE controls -- same question shapes, correct context, real answers
-- at --answer-ratio (default 1.5 controls per refusal). The generator refuses
to emit an unbalanced set unless --allow-unbalanced is passed.

Usage:
  python cycles/gen_refusal_traces.py --selftest
  python cycles/gen_refusal_traces.py --n 3000 --out data/refusal_traces \
      --merge data/rag_sft_v2_ext
"""
import os
import re
import sys
import json
import random
import argparse
from collections import Counter

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)
from src.rag_prompt import build_prompt, SYSTEM_PROMPT
from src.rion_text import sanitize
from src.fact_lookup import FactStore, _strip_frontmatter

EOS_ID = 2
CTX_CHARS = 480

# The phrasing the model already produces when it refuses correctly. Keeping the
# primary form identical to observed behaviour keeps train == inference; the
# variants stop it collapsing onto one exact string.
REFUSALS = [
    "I do not know. The context does not contain that information.",
    "I do not know. That information is not in the provided notes.",
    "The provided notes do not contain that information.",
]

# Fields a company note never carries -- asking for these is "context present,
# answer absent", the hardest case and the one Atlantis exposed.
ABSENT_FIELDS = [
    ("revenue", "What was {n}'s revenue last year?"),
    ("ceo", "Who is the current CEO of {n}?"),
    ("employees", "How many people does {n} employ?"),
    ("stock", "What is {n}'s stock price?"),
    ("profit", "How much profit did {n} make?"),
]

FICTIONAL = [
    "Zorbon Industries", "Wakanda Technologies", "Atlantis Holdings",
    "Rivendell Systems", "Narnia Logistics", "Gondor Motors",
    "Krypton Energy", "Hyrule Foods", "Eldoria Robotics", "Valyria Steel",
]

ASK = {
    "founded": "When was {n} founded?",
    "founders": "Who founded {n}?",
    "headquarters": "Where is {n} headquartered?",
    "industry": "What industry is {n} in?",
}


def note_bodies(companies_dir):
    """canonical -> (display name, trimmed body used as a context chunk)."""
    out = {}
    for fn in sorted(os.listdir(companies_dir)):
        if not fn.endswith(".md"):
            continue
        text = open(os.path.join(companies_dir, fn), encoding="utf-8",
                    errors="ignore").read()
        _fm, body = _strip_frontmatter(text)
        body = re.sub(r"\[\[([^\]|]+)(\|[^\]]*)?\]\]", r"\1", body)
        body = re.sub(r"\n{2,}", "\n", body).strip()
        out[fn[:-3].lower()] = (fn[:-3].replace("-", " "), body[:CTX_CHARS])
    return out


def build_records(fs, bodies, n, rng, answer_ratio):
    """Interleaved refusal + answerable records."""
    canon = [c for c in fs.facts if c in bodies]
    recs = []

    def ctx_of(*keys):
        return "\n\n".join(bodies[k][1] for k in keys if k in bodies)

    n_ref = n
    for i in range(n_ref):
        shape = ("mismatch", "fictional", "absent", "thin")[i % 4]
        if shape == "mismatch":
            a, b, c = rng.sample(canon, 3)
            field = rng.choice(list(ASK))
            q = ASK[field].format(n=bodies[a][0])
            ctx = ctx_of(b, c)                      # A's note deliberately absent
        elif shape == "fictional":
            name = rng.choice(FICTIONAL)
            field = rng.choice(list(ASK))
            q = ASK[field].format(n=name)
            ctx = ctx_of(*rng.sample(canon, 2))
        elif shape == "absent":
            a = rng.choice(canon)
            _f, tmpl = rng.choice(ABSENT_FIELDS)
            q = tmpl.format(n=bodies[a][0])
            ctx = ctx_of(a)                         # correct note, missing field
        else:
            a, b = rng.sample(canon, 2)
            field = rng.choice(list(ASK))
            q = ASK[field].format(n=bodies[a][0])
            ctx = bodies[b][1][:120]                # one thin, wrong fragment
        recs.append({"q": q, "ctx": ctx, "a": rng.choice(REFUSALS),
                     "kind": f"refuse:{shape}"})

    # answerable controls -- same shapes, correct context, real answers
    for _ in range(int(n_ref * answer_ratio)):
        a = rng.choice(canon)
        field = rng.choice(list(ASK))
        val = fs.get(a, field)
        if not val:
            continue
        name = bodies[a][0]
        ans = {
            "founded": f"{name} was founded in {val}.",
            "founders": f"{name} was founded by {val}.",
            "headquarters": f"{name} is headquartered in {val}.",
            "industry": f"{name} operates in {val}.",
        }[field]
        distract = rng.choice([c for c in canon if c != a])
        keys = [a, distract]
        rng.shuffle(keys)                            # gold must not always be first
        recs.append({"q": ASK[field].format(n=name), "ctx": ctx_of(*keys),
                     "a": ans, "kind": f"answer:{field}"})
    rng.shuffle(recs)
    return recs


def pack(examples):
    import torch
    offsets, label_starts, flat = [0], [], []
    for ids, ls in examples:
        flat.extend(ids)
        offsets.append(len(flat))
        label_starts.append(ls)
    return {"tokens": torch.tensor(flat, dtype=torch.int32),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "label_start": torch.tensor(label_starts, dtype=torch.int64)}


def concat(p1, p2):
    import torch
    off2 = p2["offsets"][1:] + int(p1["tokens"].numel())
    return {"tokens": torch.cat([p1["tokens"], p2["tokens"]]),
            "offsets": torch.cat([p1["offsets"], off2]),
            "label_start": torch.cat([p1["label_start"], p2["label_start"]])}


def selftest():
    fs = FactStore()
    bodies = note_bodies("rion_memory/03-Knowledge/companies")
    assert fs.facts and bodies, "no company notes found"
    rng = random.Random(0)
    recs = build_records(fs, bodies, 40, rng, 1.5)

    kinds = Counter(r["kind"].split(":")[0] for r in recs)
    assert kinds["refuse"] == 40, kinds
    assert kinds["answer"] > 0, kinds
    print(f"  shapes: {dict(Counter(r['kind'] for r in recs))}")

    # a refusal record must NOT contain its own answer in the context
    bad = 0
    for r in recs:
        if not r["kind"].startswith("refuse"):
            continue
        m = re.match(r"(When was|Who founded|Where is|What industry is) (.+?)(\?| is| headquartered)", r["q"])
        if m:
            name = m.group(2).strip()
            canon = name.lower().replace(" ", "-")
            val = fs.get(canon, "founded")
            if val and r["kind"].endswith("mismatch") and str(val) in r["ctx"]:
                bad += 1
    assert bad == 0, f"{bad} refusal traces leak their answer into the context"
    print(f"  no refusal trace leaks its own answer into context")

    ans = [r for r in recs if r["kind"].startswith("answer")]
    assert all(r["ctx"] for r in ans), "answerable control with empty context"
    print(f"  {len(ans)} answerable controls, all with context")
    print(f"  balance: {kinds['refuse']} refuse : {kinds['answer']} answer "
          f"= 1:{kinds['answer']/kinds['refuse']:.1f}")
    print("  [selftest] ALL PASS")


def main():
    ap = argparse.ArgumentParser(description="Refusal SFT traces")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--n", type=int, default=2000, help="refusal traces (controls scale with it)")
    ap.add_argument("--answer-ratio", type=float, default=1.5,
                    help="answerable controls per refusal; below 1.0 risks over-refusal")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/refusal_traces")
    ap.add_argument("--merge", default=None)
    ap.add_argument("--allow-unbalanced", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.answer_ratio < 1.0 and not args.allow_unbalanced:
        sys.exit(f"--answer-ratio {args.answer_ratio} would emit more refusals than "
                 "answers, which teaches refusing everything. Pass --allow-unbalanced "
                 "to override.")

    import torch
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(); sp.Load(args.tokenizer)
    fs = FactStore(args.companies)
    bodies = note_bodies(args.companies)
    rng = random.Random(args.seed)
    recs = build_records(fs, bodies, args.n, rng, args.answer_ratio)

    examples, skipped = [], 0
    for r in recs:
        prompt = build_prompt(r["q"], context=sanitize(r["ctx"]), system=SYSTEM_PROMPT)
        pids = sp.Encode(prompt)
        lids = sp.Encode(sanitize(r["a"])) + [EOS_ID]
        if len(pids) + len(lids) > args.max_len:
            skipped += 1
            continue
        examples.append((pids + lids, len(pids)))

    kinds = Counter(r["kind"] for r in recs)
    n_ref = sum(v for k, v in kinds.items() if k.startswith("refuse"))
    n_ans = sum(v for k, v in kinds.items() if k.startswith("answer"))
    print(f"records: {len(recs)}  encoded: {len(examples)}  (dropped {skipped} over {args.max_len})")
    for k, v in sorted(kinds.items()):
        print(f"    {v:>5}  {k}")
    print(f"  balance: {n_ref} refuse : {n_ans} answer = 1:{n_ans/max(n_ref,1):.2f}")
    lens = sorted(len(i) for i, _ in examples)
    print(f"  seq len: median {lens[len(lens)//2]}  p95 {lens[int(len(lens)*.95)]}  max {lens[-1]}")
    print(f"\n  sample refusal prompt tail:\n    "
          f"{build_prompt(recs[0]['q'], context=recs[0]['ctx'])[-110:]!r}\n    -> {recs[0]['a']!r}")

    if args.dry_run:
        print("\n*** DRY RUN -- nothing written ***")
        return

    rng.shuffle(examples)
    val_size = min(args.val_size, len(examples) // 10)
    val, train = examples[:val_size], examples[val_size:]
    train_p, val_p = pack(train), pack(val)
    print(f"\nsplit: {len(train)} train / {len(val)} val")

    if args.merge:
        for split in ("train", "val"):
            base = torch.load(os.path.join(args.merge, f"{split}.pt"), weights_only=True)
            new = train_p if split == "train" else val_p
            merged = concat(base, new)
            print(f"  merged {split}: {len(base['label_start']):,} + "
                  f"{len(new['label_start']):,} = {len(merged['label_start']):,}")
            if split == "train":
                train_p = merged
            else:
                val_p = merged

    os.makedirs(args.out, exist_ok=True)
    torch.save(train_p, os.path.join(args.out, "train.pt"))
    torch.save(val_p, os.path.join(args.out, "val.pt"))
    json.dump({"kinds": dict(kinds), "refuse": n_ref, "answer": n_ans,
               "merge": args.merge, "seed": args.seed},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"Saved -> {args.out}/train.pt, val.pt, meta.json")


if __name__ == "__main__":
    main()
