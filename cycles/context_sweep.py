"""
context_sweep.py -- watch coherence improve as the context window grows.

Standalone: builds its own windowed dataset at a chosen k, trains the plastic
governor, reports held-out perplexity, and samples text. Run with one arg = k.

    python3 context_sweep.py 8
    python3 context_sweep.py 16
    python3 context_sweep.py 24
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_lm import SeqMLP
from cycles import cycle6_realtext as data

K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
N_CHARS = 30000

text = data._load_text().lower()[:N_CHARS]
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
codes = np.array([stoi[c] for c in text], dtype=np.int64)

n = len(codes) - K
X = np.zeros((n, K * V), dtype=np.float32)
Y = np.zeros(n, dtype=np.int64)
for i in range(n):
    rows = np.arange(K)
    X[i, rows * V + codes[i:i + K]] = 1.0
    Y[i] = codes[i + K]
rng = np.random.RandomState(0); idx = rng.permutation(n); nv = int(n * 0.1)
Xva, Yva = X[idx[:nv]], Y[idx[:nv]]
Xtr, Ytr = X[idx[nv:]], Y[idx[nv:]]


def plastic_train(hmax=44, block=2, grow_every=140, settle=900, lr=0.01, bs=256, seed=2):
    net = SeqMLP(Xtr.shape[1], 2, V, seed=seed)
    keys = ['W1', 'b1', 'W2', 'b2']; bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    Vv = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    nn = len(Xtr); order = np.arange(nn); r2 = np.random.RandomState(0); t = [0]; pos = [0]
    best = (1e9, None)

    def step():
        if pos[0] + bs > nn:
            r2.shuffle(order); pos[0] = 0
        b = order[pos[0]:pos[0] + bs]; pos[0] += bs; nb = len(b)
        Yoh = np.zeros((nb, V)); Yoh[np.arange(nb), Ytr[b]] = 1
        t[0] += 1; p = net.forward(Xtr[b]); dlog = (p - Yoh) / nb
        g = {'W2': net.A1.T @ dlog, 'b2': dlog.sum(0)}
        dA1 = (dlog @ net.W2.T) * (1 - net.A1 ** 2)
        g['W1'] = Xtr[b].T @ dA1; g['b1'] = dA1.sum(0)
        for kk in keys:
            M[kk] = bb1 * M[kk] + (1 - bb1) * g[kk]; Vv[kk] = bb2 * Vv[kk] + (1 - bb2) * g[kk] ** 2
            mh = M[kk] / (1 - bb1 ** t[0]); vh = Vv[kk] / (1 - bb2 ** t[0])
            setattr(net, kk, getattr(net, kk) - lr * mh / (np.sqrt(vh) + eps))

    def grow():
        D0 = net.W1.shape[0]; r = np.random.RandomState(net.h + 777)
        net.W1 = np.hstack([net.W1, r.randn(D0, block) * np.sqrt(1.0 / D0)])
        net.b1 = np.concatenate([net.b1, np.zeros(block)])
        net.W2 = np.vstack([net.W2, np.zeros((block, V))])
        M['W1'] = np.hstack([M['W1'], np.zeros((D0, block))]); Vv['W1'] = np.hstack([Vv['W1'], np.zeros((D0, block))])
        M['b1'] = np.concatenate([M['b1'], np.zeros(block)]); Vv['b1'] = np.concatenate([Vv['b1'], np.zeros(block)])
        M['W2'] = np.vstack([M['W2'], np.zeros((block, V))]); Vv['W2'] = np.vstack([Vv['W2'], np.zeros((block, V))])

    while net.h < hmax:
        for _ in range(grow_every):
            step()
        v = net.loss(Xva, Yva)
        if v < best[0]:
            best = (v, net.copy())
        grow()
    for i in range(settle):
        step()
        if i % 100 == 0 and net.loss(Xva, Yva) < best[0]:
            best = (net.loss(Xva, Yva), net.copy())
    return best[1], best[0], t[0]


def generate(net, prompt, length=220, temp=0.7, seed=1):
    rng = np.random.RandomState(seed)
    ctx = [stoi.get(c, 0) for c in prompt.lower()]
    ctx = ([stoi.get(' ', 0)] * K + ctx)[-K:]
    out = list(prompt)
    for _ in range(length):
        x = np.zeros((1, K * V), dtype=np.float32)
        x[0, np.arange(K) * V + np.array(ctx[-K:])] = 1.0
        p = net.forward(x)[0]
        logits = np.log(p + 1e-12) / temp
        p = np.exp(logits - logits.max()); p /= p.sum()
        nxt = rng.choice(V, p=p)
        out.append(itos[nxt]); ctx.append(nxt)
    return "".join(out)


if __name__ == "__main__":
    print("=== k=%d (input width %d, V=%d) ===" % (K, K * V, V))
    net, val, steps = plastic_train()
    print("self-sized H=%d | held-out CE %.3f | perplexity %.2f | %d steps"
          % (net.h, val, np.exp(val), steps))
    print("--- sample @ temp 0.7 ---")
    print(generate(net, "first citizen:\n", temp=0.7))
