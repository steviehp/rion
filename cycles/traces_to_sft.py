"""
traces_to_sft.py -- turn the answers you rated up in the web app into fine-tuning data.

rion_web saves research parts and file/tool answers to data/traces/ (src/traces.py). Only the
ones you rated thumbs-up are exported: the 500M's unrated answers are too uneven to train on
(training on them would teach it its own mistakes). Output is the same packed format as
cycles/gen_external_traces.py, so it drops straight into the SFT mixes with --merge.

  python cycles/traces_to_sft.py --dry-run                     # counts only
  python cycles/traces_to_sft.py --out data/rag_sft_traces --merge data/rag_sft_v2_ext
"""
import argparse
import json
import os
import sys

import sentencepiece as spm
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cycles.gen_external_traces import EOS_ID, concat_packed, pack
from src import traces
from src.rag_prompt import SYSTEM_PROMPT, build_prompt
from src.rion_text import sanitize


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/rag_sft_traces")
    ap.add_argument("--merge", default=None, help="packed dataset dir to append to (its train.pt/val.pt)")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--ctx-budget", type=int, default=416, help="max context tokens, as run_rag fits them")
    ap.add_argument("--min-rating", type=int, default=1, help="1 = thumbs-up only")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = traces.load()
    keep = [r for r in rows if r["rating"] >= args.min_rating]
    print(f"{len(rows)} saved answers: {sum(r['rating'] > 0 for r in rows)} up, "
          f"{sum(r['rating'] < 0 for r in rows)} down, {sum(r['rating'] == 0 for r in rows)} unrated -> exporting {len(keep)}")
    if not keep or args.dry_run:
        return

    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    examples, too_long = [], 0
    for r in keep:
        ctx = r.get("ctx")
        if ctx:
            ids = sp.Encode(ctx)
            if len(ids) > args.ctx_budget:
                ctx = sp.Decode(ids[:args.ctx_budget]) + " ..."
        pids = sp.Encode(build_prompt(sanitize(r["q"]), context=ctx, system=SYSTEM_PROMPT))
        lids = sp.Encode(sanitize(r["a"])) + [EOS_ID]
        if len(pids) + len(lids) > args.max_len:
            too_long += 1
            continue
        examples.append((pids + lids, len(pids)))
    print(f"encoded {len(examples)} (dropped {too_long} over {args.max_len} tokens)")

    new = pack(examples)
    os.makedirs(args.out, exist_ok=True)
    for split in ("train", "val"):
        if args.merge:
            base = torch.load(os.path.join(args.merge, f"{split}.pt"), weights_only=True)
            # rated traces are few and precious: they go to train only; val stays the base's
            out = concat_packed(base, new) if split == "train" else base
        else:
            out = new
        torch.save(out, os.path.join(args.out, f"{split}.pt"))
    json.dump({"exported": len(examples), "dropped_too_long": too_long, "merge": args.merge,
               "kinds": {k: sum(r["kind"] == k for r in keep) for k in {r["kind"] for r in keep}}},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"wrote {args.out}/train.pt" + (f" (merged with {args.merge})" if args.merge else ""))


if __name__ == "__main__":
    main()
