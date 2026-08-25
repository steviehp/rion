"""
gen_tool_traces.py -- synthetic tool-use SFT traces so the model LEARNS to emit <tool> calls.

Without these, the calc/skill/code dispatch in src/tool_dispatch.py is plumbed but DORMANT: the model
never emits a `<tool ...>` call, so nothing fires (exactly why the 500m-rag chat just answers directly).

Each trace's assistant turn is the full tool-use form:
    <tool name="calc">EXPR</tool><result>VALUE</result>natural-language answer
This uses the STANDARD prepare_rag_data format (answer text + label_start) -> it mixes straight into the
SFT, no loss-masking change needed. At inference the runtime overrides the model's `<result>` with the
real tool output (run_tool_loop discards the model's post-</tool> token), so training on the in-line
result only teaches the FORMAT, not hallucinated answers.

Generation logic verified 5/5 (arithmetic correctness, format, recovery traces, clean questions).

Run:
    # standalone trace dataset:
    python cycles/gen_tool_traces.py --out data/tool_traces --n 4000
    # OR merge directly into your SFT so one fine-tune covers both:
    python cycles/gen_tool_traces.py --out data/rag_sft_v2_tools --n 4000 --merge data/rag_sft_v2
"""
import os
import sys
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                     # cycles/

# Each trace teaches the model to (1) RELIABLY REACH for calc on arithmetic and (2) hand it the math
# phrase VERBATIM -- never a re-typed symbolic expression. normalize_math() in the calc skill owns the
# translation ("9 times 9 times 1" -> "9*9*1"), which it does perfectly; the model's only job is to
# copy the operands out of the question. This removes the step the 475M was failing: transcribing a
# multi-operand expr to symbols (it emitted 9*9*9 = 729 instead of 9*9*1 = 81). Copying a span from
# nearby context is something even small models do reliably; translating to a symbol space is not.
_OPS = {"+": ["plus", "+", "added to"], "-": ["minus", "-"], "*": ["times", "multiplied by", "*", "x"]}
_Q1 = ["what is {p}?", "{p} = ?", "compute {p}", "how much is {p}", "what's {p}", "whats {p}", "{p}"]
_A1 = ["It's {v}.", "The answer is {v}.", "{p} = {v}.", "That's {v}."]


def _expr_and_phrase(rng, nums, ops):
    """Canonical symbolic expr ('9*9*1') + a natural-language phrase ('9 times 9 times 1')."""
    expr = str(nums[0]) + "".join(o + str(n) for o, n in zip(ops, nums[1:]))
    parts = [str(nums[0])]
    for o, n in zip(ops, nums[1:]):
        parts += [rng.choice(_OPS[o]), str(n)]
    return expr, " ".join(parts)


def gen_calc_traces(n, seed=0):
    """Return a list of (question, assistant_answer) pairs. Testable without torch/sentencepiece.

    Mix: 30% small binary (2-12, so '9 times 9' is well covered), 30% big binary (original range),
    40% multi-operand chains of 3-4 terms (the '9*9*1' gap). Values come from the project's own
    _calc_eval, so every training label equals exactly what calc returns at inference."""
    import ast
    from src.tool_dispatch import _calc_eval
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.30:                                    # small binary -> covers "9 times 9"
            nums, ops = [rng.randint(2, 12), rng.randint(2, 12)], [rng.choice("+-*")]
        elif r < 0.60:                                  # big binary (original distribution)
            nums, ops = [rng.randint(2, 999), rng.randint(2, 99)], [rng.choice("+-*")]
        else:                                           # multi-operand -> covers "9 times 9 times 1"
            k = rng.choice([3, 3, 4])
            nums = [rng.randint(1, 20) for _ in range(k)]
            ops = [rng.choice("+-*") for _ in range(k - 1)]
        expr, phrase = _expr_and_phrase(rng, nums, ops)
        v = _calc_eval(ast.parse(expr, mode="eval"))    # exact same value calc returns at inference
        q = rng.choice(_Q1).format(p=phrase)
        nat = rng.choice(_A1).format(p=phrase, v=v)
        # TOOL BODY = the natural-language phrase, NOT the symbolic expr. The model only has to COPY
        # the operands straight from the question (a copy task it does reliably) instead of TRANSLATE
        # to "9*9*1" (where the 475M fumbles a 3rd operand -> emitted 9*9*9 = 729). normalize_math in
        # the skill turns the phrase into the expression; `v` (from _calc_eval on expr) is the label.
        out.append((q, f'<tool name="calc">{phrase}</tool><result>{v}</result>{nat}'))
    for _ in range(max(1, n // 25)):     # recovery: error result -> GENERIC graceful answer
        a = rng.randint(2, 99)
        q = rng.choice(["what is {a} divided by 0?", "{a} / 0", "compute {a}/0"]).format(a=a)
        out.append((q, f'<tool name="calc">{a}/0</tool>'
                       f'<result error="TOOL_ERROR: ZeroDivisionError">I could not compute that.'))
    rng.shuffle(out)
    return out


def _concat_packed(p1, p2):
    """Concatenate two packed datasets (rebasing offsets)."""
    import torch
    tokens = torch.cat([p1["tokens"], p2["tokens"]])
    off2 = p2["offsets"][1:] + int(p1["tokens"].numel())
    offsets = torch.cat([p1["offsets"], off2])
    label_start = torch.cat([p1["label_start"], p2["label_start"]])
    return {"tokens": tokens, "offsets": offsets, "label_start": label_start}


def main():
    ap = argparse.ArgumentParser(description="Generate calc tool-use SFT traces")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--out", default="data/tool_traces")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", default=None,
                    help="optional existing packed dataset dir (e.g. data/rag_sft_v2) to prepend")
    args = ap.parse_args()

    import torch
    import sentencepiece as spm
    from prepare_rag_data import encode_example, pack   # same tokenize+pack path as the SFT builder

    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    traces = gen_calc_traces(args.n, seed=args.seed)
    examples = []
    for q, a in traces:
        # clean=False: do NOT run sanitize() — it maps < > = to ( ) : (a TinyStories-tokenizer
        # workaround) and would mangle the <tool>/<result> markers. tokenizer_v2 has byte-fallback,
        # so the literal markers tokenize fine.
        enc = encode_example(sp, q, a, None, args.max_len, clean=False)
        if enc is not None:
            examples.append(enc)
    print(f"Encoded {len(examples)}/{len(traces)} tool-use traces.")

    random.Random(args.seed).shuffle(examples)
    val = examples[:args.val_size]
    train = examples[args.val_size:]
    train_packed, val_packed = pack(train), pack(val)

    if args.merge:
        for split, packed in (("train", train_packed), ("val", val_packed)):
            base = torch.load(os.path.join(args.merge, f"{split}.pt"), weights_only=True)
            merged = _concat_packed(base, packed)
            if split == "train":
                train_packed = merged
            else:
                val_packed = merged
        print(f"Merged with {args.merge}.")

    os.makedirs(args.out, exist_ok=True)
    torch.save(train_packed, os.path.join(args.out, "train.pt"))
    torch.save(val_packed, os.path.join(args.out, "val.pt"))
    print(f"Saved -> {args.out}/train.pt ({len(train)} new traces), val.pt")


if __name__ == "__main__":
    main()
