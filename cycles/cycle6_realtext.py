"""
cycle6_realtext.py  --  real-text data substrate (tiny-shakespeare)

Builds a windowed char-level next-char prediction dataset and exposes:
    Xtr, Ytr   training windows (one-hot, width k*V) and next-char labels
    Xva, Yva   held-out windows / labels
    V          vocab size
    k          context window length

Input encoding: each sample is the previous `k` characters, one-hot encoded
and concatenated -> a vector of width k*V. Label is the following character.

Downloads tiny-shakespeare once and caches it next to this file. If the
network isn't reachable, falls back to a small bundled passage so the module
still imports (the trajectory just won't match the full run).
"""

import os
import urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.dirname(HERE), "data", "tinyshakespeare.txt")
URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")

# --- knobs ---------------------------------------------------------------
k = 8           # context window
N_CHARS = 40000  # cap raw chars used (keeps CPU training tractable)
VAL_FRAC = 0.1
SEED = 0

_FALLBACK = (
    "to be or not to be that is the question\n"
    "whether tis nobler in the mind to suffer\n"
    "the slings and arrows of outrageous fortune\n"
) * 200


def _load_text():
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as f:
            return f.read()
    try:
        with urllib.request.urlopen(URL, timeout=30) as r:
            txt = r.read().decode("utf-8")
        with open(CACHE, "w", encoding="utf-8") as f:
            f.write(txt)
        return txt
    except Exception as e:  # offline -> bundled sample
        print("cycle6_realtext: download failed (%s); using fallback text" % e)
        return _FALLBACK


def _build():
    text = _load_text().lower()[:N_CHARS]
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    codes = np.array([stoi[c] for c in text], dtype=np.int64)

    n = len(codes) - k
    # one-hot windowed design matrix, width k*V
    X = np.zeros((n, k * V), dtype=np.float32)
    Y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for j in range(k):
            X[i, j * V + codes[i + j]] = 1.0
        Y[i] = codes[i + k]

    rng = np.random.RandomState(SEED)
    idx = rng.permutation(n)
    n_val = int(n * VAL_FRAC)
    va, tr = idx[:n_val], idx[n_val:]
    return X[tr], Y[tr], X[va], Y[va], V


Xtr, Ytr, Xva, Yva, V = _build()

if __name__ == "__main__":
    print("vocab V=%d  context k=%d  input width=%d" % (V, k, k * V))
    print("train windows: %d   val windows: %d" % (len(Xtr), len(Xva)))
