"""
train_and_test.py -- train a char-LM with the plastic governor, then probe it.

Capabilities tested:
  1. held-out cross-entropy + perplexity (how well it predicts unseen text)
  2. temperature-sampled generation from a prompt (what it can actually produce)
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_lm import SeqMLP
from cycles.cycle6_realtext import Xtr, Ytr, Xva, Yva, V, k
import cycles.cycle6_realtext as data

# rebuild char<->index from the cached corpus so we can encode prompts / decode
text = data._load_text().lower()[:data.N_CHARS]
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}


def plastic_train(hmax=48, block=2, grow_every=160, settle=1200, lr=0.01, bs=256, seed=2):
    D = Xtr.shape[1]; net = SeqMLP(D, 2, V, seed=seed)
    keys = ['W1', 'b1', 'W2', 'b2']; bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    Vv = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    n = len(Xtr); idx = np.arange(n); rng = np.random.RandomState(0); t = [0]; pos = [0]
    best = (1e9, None)

    def step():
        if pos[0] + bs > n:
            rng.shuffle(idx); pos[0] = 0
        b = idx[pos[0]:pos[0] + bs]; pos[0] += bs; nb = len(b)
        Yoh = np.zeros((nb, net.V)); Yoh[np.arange(nb), Ytr[b]] = 1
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
        net.b1 = np.concatenate([net.b1, np.zeros(block)]); net.W2 = np.vstack([net.W2, np.zeros((block, net.V))])
        for kk, sh in [('W1', (D0, block)), ('b1', (block,)), ('W2', (block, net.V))]:
            M[kk] = (np.hstack if kk != 'b1' else np.concatenate)([M[kk], np.zeros(sh)]) if kk == 'W1' \
                else (np.concatenate([M[kk], np.zeros(sh)]) if kk == 'b1' else np.vstack([M[kk], np.zeros(sh)]))
            Vv[kk] = (np.hstack if kk != 'b1' else np.concatenate)([Vv[kk], np.zeros(sh)]) if kk == 'W1' \
                else (np.concatenate([Vv[kk], np.zeros(sh)]) if kk == 'b1' else np.vstack([Vv[kk], np.zeros(sh)]))

    while net.h < hmax:
        for _ in range(grow_every):
            step()
        v = net.loss(Xva, Yva)
        if v < best[0]:
            best = (v, net.copy())
        grow()
    for i in range(settle):
        step()
        if i % 100 == 0:
            v = net.loss(Xva, Yva)
            if v < best[0]:
                best = (v, net.copy())
    return best[1], best[0], t[0]


def generate(net, prompt, length=300, temp=0.8, seed=1):
    rng = np.random.RandomState(seed)
    ctx = [stoi.get(c, 0) for c in prompt.lower()[-k:]]
    while len(ctx) < k:
        ctx = [stoi[' ']] + ctx if ' ' in stoi else [0] + ctx
    out = list(prompt)
    for _ in range(length):
        x = np.zeros((1, k * V), dtype=np.float32)
        for j, c in enumerate(ctx[-k:]):
            x[0, j * V + c] = 1.0
        p = net.forward(x)[0]
        logits = np.log(p + 1e-12) / temp
        p = np.exp(logits - logits.max()); p /= p.sum()
        nxt = rng.choice(V, p=p)
        out.append(itos[nxt]); ctx.append(nxt)
    return "".join(out)


if __name__ == "__main__":
    print("Training plastic-governor char-LM on tiny-shakespeare (V=%d, k=%d)...\n" % (V, k))
    net, val, steps = plastic_train()
    print("DONE: self-sized to H=%d | held-out CE %.3f | perplexity %.2f | %d steps\n"
          % (net.h, val, np.exp(val), steps))

    for temp in (0.5, 0.8, 1.0):
        print("--- generation @ temp %.1f ---" % temp)
        print(generate(net, "first citizen:\n", length=240, temp=temp))
        print()
