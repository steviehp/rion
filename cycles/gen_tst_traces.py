"""
gen_tst_traces.py -- synthetic Think-Search-Answer SFT traces so the 500M LEARNS the Cycle 76 format.

Cycle 77 ablation proved TST is net-negative pre-retrain: the model never emits <search> (0% fire),
so the 3-call loop collapses below 1-call RAG (B=94%). Root cause: it has never seen the format. This
builds the training data that fixes that.

CRITICAL — format must match inference EXACTLY. The normal SFT builder (prepare_rag_data.encode_example)
scaffolds prompts with src/rag_prompt.build_prompt, but Cycle 76 uses its OWN builders
(build_think_prompt / build_answer_prompt). So we encode with CYCLE 76's builders directly. Each vault
fact becomes TWO training examples, one per real inference call:

  1. THINK call:  prompt = build_think_prompt(q)                 label = "…<search>query</search>"
  2. ANSWER call: prompt = build_answer_prompt(q, context, thoughts)   label = grounded answer

Loss is masked to the label only (same packed format as prepare_rag_data / gen_tool_traces), so this
mixes straight into the SFT. Gold facts + gold retrieved context come from the vault, so labels are
never hallucinated. Questions/answers mirror the Cycle 77 question bank so the harness measures exactly
what we trained.

Run:
    # standalone:
    python cycles/gen_tst_traces.py --out data/tst_traces --n-companies 60
    # merge into the SFT so one fine-tune covers chat + tools + TST:
    python cycles/gen_tst_traces.py --out data/rag_sft_v2_tst --n-companies 60 --merge data/rag_sft_v2
"""
import os
import re
import sys
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                     # cycles/

EOS_ID = 2
CTX_CHARS = 800   # trim the note body to a realistic retrieved-chunk size

# Varied so the model learns the ACT (think then search), not one fixed string.
THOUGHT_TMPL = [
    "The user is asking about {e}. I should check my notes. <search>{q}</search>",
    "This is about {e}. Let me look it up. <search>{q}</search>",
    "I need the facts on {e}. <search>{q}</search>",
    "The user wants to know about {e}. I'll search my vault. <search>{q}</search>",
]


def _strip_frontmatter(text):
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            return text[end + 3:].strip()
    return text.strip()


def _field(text, label):
    m = re.search(rf"^- {label}:\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else None


def gen_tst_records(companies_dir, n_companies, seed=0):
    """Pure/testable (no torch): -> list of dicts {q, entity, query, context, thoughts, answer, src}.

    Derives questions + gold answers from the company notes' own Facts block, so every label is
    verifiable in the vault. Query strings are clean keywords (teach good query-writing, not the raw
    question parroted)."""
    rng = random.Random(seed)
    files = sorted(f for f in os.listdir(companies_dir) if f.endswith(".md"))
    year_re = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
    records, used = [], 0
    for fn in files:
        note = fn[:-3]
        raw = open(os.path.join(companies_dir, fn), encoding="utf-8", errors="ignore").read()
        body = _strip_frontmatter(raw)
        ctx = body[:CTX_CHARS]
        name = _field(body, "Name") or note.replace("-", " ")
        founded, founders, hq = _field(body, "Founded"), _field(body, "Founders"), _field(body, "Headquarters")
        industry, known = _field(body, "Industry"), _field(body, "Known for")

        specs = []
        if founded and year_re.search(founded):
            yr = year_re.search(founded).group(1)
            specs.append((f"When was {name} founded?", f"{name} founded", f"{name} was founded in {yr}."))
        if founders:
            specs.append((f"Who founded {name}?", f"{name} founders", f"{name} was founded by {founders}."))
        if hq:
            specs.append((f"Where is {name} headquartered?", f"{name} headquarters",
                          f"{name} is headquartered in {hq}."))
        if industry:
            ind = industry[0].lower() + industry[1:]                 # "Automotive" -> "automotive"
            art = "an" if ind[:1] in "aeiou" else "a"
            desc = f"{name} is {art} {ind} company"
            desc += f" known for {known}." if known else "."
            specs.append((f"What is {name}?", f"{name}", desc))

        if not specs:
            continue
        for q, query, ans in specs:
            records.append(dict(q=q, entity=name, query=query, context=ctx,
                                thoughts=rng.choice(THOUGHT_TMPL).format(e=name, q=query),
                                answer=ans, src=note))
        used += 1
        if used >= n_companies:
            break
    rng.shuffle(records)
    return records


def _concat_packed(p1, p2):
    """Concatenate two packed datasets (rebasing offsets). Mirrors gen_tool_traces."""
    import torch
    tokens = torch.cat([p1["tokens"], p2["tokens"]])
    off2 = p2["offsets"][1:] + int(p1["tokens"].numel())
    offsets = torch.cat([p1["offsets"], off2])
    label_start = torch.cat([p1["label_start"], p2["label_start"]])
    return {"tokens": tokens, "offsets": offsets, "label_start": label_start}


def _encode(sp, prompt, label, max_len):
    """(prompt_ids + label_ids + EOS, label_start) or None if too long. Loss starts at the label."""
    pids = sp.Encode(prompt)
    lids = sp.Encode(label) + [EOS_ID]
    if len(pids) + len(lids) > max_len:
        return None
    return pids + lids, len(pids)


def main():
    ap = argparse.ArgumentParser(description="Generate Think-Search-Answer SFT traces (Cycle 76 format)")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--out", default="data/tst_traces")
    ap.add_argument("--n-companies", type=int, default=60)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", default=None, help="existing packed dataset dir to prepend (e.g. data/rag_sft_v2)")
    args = ap.parse_args()

    import torch
    import sentencepiece as spm
    from prepare_rag_data import pack
    # Use Cycle 76's OWN prompt builders so train format == inference format (no drift).
    from cycle76_think_search_think import build_think_prompt, build_answer_prompt

    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    records = gen_tst_records(args.companies, args.n_companies, seed=args.seed)
    examples, skipped = [], 0
    for r in records:
        think = _encode(sp, build_think_prompt(r["q"]), r["thoughts"], args.max_len)          # call 1
        answer = _encode(sp, build_answer_prompt(r["q"], r["context"], r["thoughts"]),
                         r["answer"], args.max_len)                                            # call 2
        for enc in (think, answer):
            if enc is not None:
                examples.append(enc)
            else:
                skipped += 1
    print(f"Records: {len(records)} facts -> {len(examples)} examples (2/fact; skipped {skipped} too-long)")

    random.Random(args.seed).shuffle(examples)
    val, train = examples[:args.val_size], examples[args.val_size:]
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
