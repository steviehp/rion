"""
train_tokenizer_v2.py  --  Train the v2 SentencePiece tokenizer for Rion-500M.

Why v2: the v1 tokenizer was trained only on TinyStories, so ordinary
characters ('[', '|', '<', '>', '=', '%', '@', accents, emoji) encode to UNK
(measured 4.2% UNK on the rion_memory vault). v2 fixes this permanently:

  - byte_fallback=True  -> NO character can ever become UNK; unknown chars
    decompose into byte tokens instead.
  - Trained on a mixed corpus matching the v2 pretrain mix:
    FineWeb-Edu (general/technical English) + TinyStories (narrative)
    + the local docs/ and rion_memory/ markdown (domain symbols).

Output: data/tokenizer_v2/tokenizer.model (+ .vocab)

Usage:
  python cycles/train_tokenizer_v2.py
  python cycles/train_tokenizer_v2.py --fineweb-docs 200000 --vocab-size 32000
"""

import os
import sys
import glob
import argparse

# Special token IDs (same convention as v1: unk=0, bos=1, eos=2, pad=3)
UNK_ID, BOS_ID, EOS_ID, PAD_ID = 0, 1, 2, 3


def collect_corpus(corpus_path: str, fineweb_docs: int, tinystories_docs: int,
                   repo_root: str):
    """Stream the mixed corpus to a single text file for spm training."""
    from datasets import load_dataset

    n_lines = 0
    with open(corpus_path, "w", encoding="utf-8") as out:
        # 1. FineWeb-Edu: general + technical English (streamed, no full download)
        print(f"Streaming {fineweb_docs:,} FineWeb-Edu docs ...")
        fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                          split="train", streaming=True)
        for i, ex in enumerate(fw):
            if i >= fineweb_docs:
                break
            out.write(ex["text"].replace("\n", " ") + "\n")
            n_lines += 1
            if (i + 1) % 20000 == 0:
                print(f"  fineweb {i + 1:,}/{fineweb_docs:,}")

        # 2. TinyStories: keep narrative register represented
        print(f"Loading {tinystories_docs:,} TinyStories ...")
        ts = load_dataset("roneneldan/TinyStories", split="train")
        for i in range(min(tinystories_docs, len(ts))):
            out.write(ts[i]["text"].replace("\n", " ") + "\n")
            n_lines += 1

        # 3. Local markdown (docs/ + rion_memory/): domain symbols & vocabulary
        md_files = (glob.glob(os.path.join(repo_root, "docs", "**", "*.md"),
                              recursive=True)
                    + glob.glob(os.path.join(repo_root, "rion_memory", "**", "*.md"),
                                recursive=True))
        print(f"Adding {len(md_files)} local markdown files ...")
        for f in md_files:
            try:
                txt = open(f, encoding="utf-8", errors="ignore").read()
                out.write(txt.replace("\n", " ") + "\n")
                n_lines += 1
            except OSError:
                pass

    size_mb = os.path.getsize(corpus_path) / 1e6
    print(f"Corpus: {n_lines:,} lines, {size_mb:.0f} MB -> {corpus_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Rion v2 tokenizer")
    parser.add_argument("--out-dir", default="data/tokenizer_v2")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--fineweb-docs", type=int, default=200000)
    parser.add_argument("--tinystories-docs", type=int, default=50000)
    parser.add_argument("--keep-corpus", action="store_true")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(args.out_dir, exist_ok=True)
    corpus_path = os.path.join(args.out_dir, "tokenizer_corpus.txt")
    model_prefix = os.path.join(args.out_dir, "tokenizer")

    if not os.path.exists(corpus_path):
        collect_corpus(corpus_path, args.fineweb_docs, args.tinystories_docs,
                       repo_root)
    else:
        print(f"Reusing existing corpus: {corpus_path}")

    import sentencepiece as spm
    print(f"Training SentencePiece BPE (vocab={args.vocab_size}, byte_fallback) ...")
    spm.SentencePieceTrainer.Train(
        input=corpus_path,
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
        model_type="bpe",
        byte_fallback=True,           # <- the fix: UNK becomes impossible
        character_coverage=0.9995,
        unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID, pad_id=PAD_ID,
        num_threads=os.cpu_count(),
        input_sentence_size=2000000,
        shuffle_input_sentence=True,
        max_sentence_length=16384,
    )

    # ---- Verification: hostile strings must produce zero UNK ----------------
    sp = spm.SentencePieceProcessor()
    sp.Load(model_prefix + ".model")
    hostile = [
        "[[02-Projects/Rion|wikilink]] | table | row |",
        "x = y < z > w {a} 58.3% @home ^2 \\path",
        "Beyoncé naïve café — em-dash → arrow ✅ emoji 🧠",
        "def f(x): return x**2  # code",
    ]
    total_unk = 0
    for s in hostile:
        ids = sp.Encode(s)
        unks = sum(1 for i in ids if i == UNK_ID)
        total_unk += unks
        print(f"  {unks} UNK | {s!r}")
    if total_unk == 0:
        print("VERIFIED: zero UNK on hostile inputs.")
    else:
        print("WARNING: UNKs remain -- check byte_fallback support "
              "(needs sentencepiece >= 0.1.9x).")

    if not args.keep_corpus and os.path.exists(corpus_path):
        os.remove(corpus_path)
        print("Removed temp corpus.")
    print(f"\nDone: {model_prefix}.model")


if __name__ == "__main__":
    main()
