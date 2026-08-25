"""
prepare_pretrain_data.py  --  Build the memmap pretrain corpus for Rion-500M.

Implements the futureplans.md section 3 proposal: tokens are written to raw
uint16 binary files (vocab 32000 < 65536) and consumed via numpy.memmap with
zero RAM footprint, instead of a multi-GB train_tokens.pt loaded into memory.

Mix (by document count, streamed -- nothing is fully downloaded):
  - FineWeb-Edu sample-10BT : general/technical English (the coherence fix)
  - TinyStories             : ~10% replay, keeps the narrative register

Each document is tokenized with the v2 tokenizer and terminated with EOS.

Output:
  data/pretrain_v2/train.bin   (uint16 tokens)
  data/pretrain_v2/val.bin
  data/pretrain_v2/meta.json   (token counts, tokenizer path)

Usage:
  python cycles/train_tokenizer_v2.py                  # first
  python cycles/prepare_pretrain_data.py --target-tokens 7000000000
"""

import os
import sys
import json
import argparse

import numpy as np

EOS_ID = 2


def main():
    parser = argparse.ArgumentParser(description="Build memmap pretrain corpus")
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--out", default="data/pretrain_v2")
    parser.add_argument("--target-tokens", type=int, default=7_000_000_000,
                        help="Total train tokens to write (default 7B "
                             "~= 100k steps x batch 64 x ctx 1024)")
    parser.add_argument("--tinystories-frac", type=float, default=0.10,
                        help="Fraction of tokens from TinyStories replay")
    parser.add_argument("--val-tokens", type=int, default=5_000_000)
    parser.add_argument("--flush-every", type=int, default=10_000_000,
                        help="Tokens buffered in RAM before appending to disk")
    args = parser.parse_args()

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    if not os.path.exists(args.tokenizer):
        sys.exit(f"v2 tokenizer not found at {args.tokenizer} -- "
                 f"run cycles/train_tokenizer_v2.py first.")
    sp.Load(args.tokenizer)
    assert sp.GetPieceSize() <= 65536, "uint16 requires vocab <= 65536"

    from datasets import load_dataset
    os.makedirs(args.out, exist_ok=True)

    def write_stream(path, sources, target_tokens, label):
        """sources: list of (iterator, fraction). Round-robin by fraction."""
        written = 0
        buf = []
        # interleave: each step pick the source whose deficit is largest
        counts = [0] * len(sources)
        f = open(path, "wb")
        try:
            while written < target_tokens:
                # pick source with largest (wanted - actual) share
                deficits = [frac * (written + 1) - counts[i]
                            for i, (_, frac) in enumerate(sources)]
                si = max(range(len(sources)), key=lambda i: deficits[i])
                it = sources[si][0]
                try:
                    text = next(it)
                except StopIteration:
                    print(f"  source {si} exhausted; dropping it")
                    sources[si] = (sources[si][0], 0.0)
                    if all(frac == 0.0 for _, frac in sources):
                        break
                    continue
                ids = sp.Encode(text) + [EOS_ID]
                buf.extend(ids)
                counts[si] += len(ids)
                written += len(ids)
                if len(buf) >= args.flush_every:
                    np.asarray(buf, dtype=np.uint16).tofile(f)
                    buf.clear()
                    pct = 100.0 * written / target_tokens
                    print(f"  [{label}] {written:,}/{target_tokens:,} "
                          f"tokens ({pct:.1f} percent)")
            if buf:
                np.asarray(buf, dtype=np.uint16).tofile(f)
        finally:
            f.close()
        return written

    def fineweb_iter():
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                          split="train", streaming=True)
        for ex in ds:
            yield ex["text"]

    def tinystories_iter():
        ds = load_dataset("roneneldan/TinyStories", split="train",
                          streaming=True)
        for ex in ds:
            yield ex["text"]

    fw_frac = 1.0 - args.tinystories_frac

    print(f"Writing validation split ({args.val_tokens:,} tokens) ...")
    fw_it, ts_it = fineweb_iter(), tinystories_iter()
    # val uses the head of the streams; train continues from the same
    # iterators, so train/val never overlap.
    n_val = write_stream(os.path.join(args.out, "val.bin"),
                         [(fw_it, fw_frac), (ts_it, args.tinystories_frac)],
                         args.val_tokens, "val")

    print(f"Writing train split ({args.target_tokens:,} tokens) ...")
    n_train = write_stream(os.path.join(args.out, "train.bin"),
                           [(fw_it, fw_frac), (ts_it, args.tinystories_frac)],
                           args.target_tokens, "train")

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": sp.GetPieceSize(),
        "dtype": "uint16",
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "tinystories_frac": args.tinystories_frac,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    gb = n_train * 2 / 1e9
    print(f"\nDone. train.bin: {n_train:,} tokens ({gb:.1f} GB on disk), "
          f"val.bin: {n_val:,} tokens.")
    print("Consume with numpy.memmap -- zero RAM footprint (futureplans s3).")


if __name__ == "__main__":
    main()
