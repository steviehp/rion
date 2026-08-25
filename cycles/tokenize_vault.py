"""
tokenize_vault.py -- tokenize the rion_memory vault into train/val token .bins for the vault-recall
kNN-LM test (feeds cycles/knn_lm.py).

Splits BY FILE (held-out val = whole unseen notes, the real "can the vault predict a new note" test),
tokenizes with tokenizer_v2, and sanitizes each note the same way run_rag feeds vault text to the model
(so the tokens match what the model actually sees). Writes data/vault_train.bin and data/vault_val.bin
as uint16 ids.

Usage:
  python cycles/tokenize_vault.py
  python cycles/knn_lm.py build --corpus data/vault_train.bin --index flat --n-tokens 0 --min-pos 16 --out data/knn_vault
  python cycles/knn_lm.py eval  --corpus data/vault_train.bin --eval-corpus data/vault_val.bin --store data/knn_vault --min-pos 16
"""
import os
import sys
import glob
import random
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sentencepiece as spm
from src.rion_text import sanitize

VAULT = os.environ.get("RION_VAULT", "rion_memory")
TOK = os.environ.get("RION_TOKENIZER", "data/tokenizer_v2/tokenizer.model")


def main():
    sp = spm.SentencePieceProcessor()
    sp.Load(TOK)
    files = sorted(glob.glob(os.path.join(VAULT, "**", "*.md"), recursive=True))
    if not files:
        sys.exit(f"No .md files under {VAULT}/ — set RION_VAULT to your vault path.")
    random.Random(0).shuffle(files)                      # file-level split -> held-out = unseen notes
    cut = max(1, int(len(files) * 0.85))
    # train/val for the held-out PPL test; "all" for fact-recall (datastore must contain the queried note)
    splits = {"train": files[:cut], "val": files[cut:] or files[-1:], "all": files}

    os.makedirs("data", exist_ok=True)
    for name, fl in splits.items():
        text = "\n\n".join(sanitize(open(f, encoding="utf-8", errors="ignore").read()) for f in fl)
        ids = np.array(sp.Encode(text), dtype=np.uint16)
        out = f"data/vault_{name}.bin"
        ids.tofile(out)
        print(f"{name}: {len(fl)} files -> {len(ids):,} tokens -> {out}")
    print("Done. Now run knn_lm.py build/eval (see this file's docstring).")


if __name__ == "__main__":
    main()
