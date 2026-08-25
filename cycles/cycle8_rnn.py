"""
cycle8_rnn.py  --  RNN self-sizing training and context sweep

Loads tiny-shakespeare, builds windowed datasets for varying context lengths,
and runs the plastic RNN governor to test the sequence modeling baseline.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles import cycle6_realtext as data

N_CHARS = 20000  # Smaller subset for CPU tractability in sandbox
VAL_FRAC = 0.1

text = data._load_text().lower()[:N_CHARS]
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
codes = np.array([stoi[c] for c in text], dtype=np.int64)


def build_dataset(k):
    n = len(codes) - k
    X = np.zeros((n, k * V), dtype=np.float32)
    Y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        rows = np.arange(k)
        X[i, rows * V + codes[i:i + k]] = 1.0
        Y[i] = codes[i + k]
    
    rng = np.random.RandomState(42)
    idx = rng.permutation(n)
    n_val = int(n * VAL_FRAC)
    va, tr = idx[:n_val], idx[n_val:]
    return X[tr], Y[tr], X[va], Y[va]


def train_rnn_governor(Xtr, Ytr, Xva, Yva, hmax=32, block=2, grow_every=100,
                       margin=0.002, patience=4, lr=0.01, bs=256, seed=2, settle=600):
    D = Xtr.shape[1]
    net = SeqRNN(D, 2, V, seed=seed)
    
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    Vv = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    
    nn = len(Xtr)
    order = np.arange(nn)
    rng = np.random.RandomState(0)
    t = [0]
    pos = [0]
    
    best = (1e9, None, 0)
    
    def step():
        if pos[0] + bs > nn:
            rng.shuffle(order)
            pos[0] = 0
        b = order[pos[0]:pos[0] + bs]
        pos[0] += bs
        nb = len(b)
        
        Yoh = np.zeros((nb, V))
        Yoh[np.arange(nb), Ytr[b]] = 1
        t[0] += 1
        
        p = net.forward(Xtr[b])
        dlog = (p - Yoh) / nb
        
        # backward pass
        gWhy = net.H[-1].T @ dlog
        gby = dlog.sum(0)
        
        gWxh = np.zeros_like(net.Wxh)
        gWhh = np.zeros_like(net.Whh)
        gbh = np.zeros_like(net.bh)
        
        dH = dlog @ net.Why.T
        for step_idx in reversed(range(net.K)):
            Ht = net.H[step_idx]
            Ht_prev = net.H[step_idx - 1] if step_idx > 0 else np.zeros((nb, net.h))
            dAt = dH * (1 - Ht ** 2)
            
            gbh += dAt.sum(0)
            gWhh += Ht_prev.T @ dAt
            np.add.at(gWxh, net.C[:, step_idx], dAt)
            
            dH = dAt @ net.Whh.T
            
        g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
        for kk in keys:
            g[kk] = np.clip(g[kk], -5.0, 5.0)
            M[kk] = bb1 * M[kk] + (1 - bb1) * g[kk]
            Vv[kk] = bb2 * Vv[kk] + (1 - bb2) * g[kk] ** 2
            mh = M[kk] / (1 - bb1 ** t[0])
            vh = Vv[kk] / (1 - bb2 ** t[0])
            setattr(net, kk, getattr(net, kk) - lr * mh / (np.sqrt(vh) + eps))

    def grow():
        D0 = net.Wxh.shape[0]  # V
        h_old = net.Whh.shape[0]
        r_grow = np.random.RandomState(net.h + 777)
        
        # Grow Wxh
        new_Wxh_cols = r_grow.randn(D0, block) * np.sqrt(1.0 / D0)
        net.Wxh = np.hstack([net.Wxh, new_Wxh_cols])
        
        # Grow bh
        net.bh = np.concatenate([net.bh, np.zeros(block)])
        
        # Grow Whh
        Whh_old_new = np.zeros((h_old, block))
        Whh_new_old = r_grow.randn(block, h_old) * np.sqrt(1.0 / h_old)
        Whh_new_new = r_grow.randn(block, block) * np.sqrt(1.0 / h_old)
        
        top = np.hstack([net.Whh, Whh_old_new])
        bottom = np.hstack([Whh_new_old, Whh_new_new])
        net.Whh = np.vstack([top, bottom])
        
        # Grow Why
        net.Why = np.vstack([net.Why, np.zeros((block, V))])
        
        # Grow optimizer states
        M['Wxh'] = np.hstack([M['Wxh'], np.zeros((D0, block))])
        Vv['Wxh'] = np.hstack([Vv['Wxh'], np.zeros((D0, block))])
        
        M['bh'] = np.concatenate([M['bh'], np.zeros(block)])
        Vv['bh'] = np.concatenate([Vv['bh'], np.zeros(block)])
        
        top_M = np.hstack([M['Whh'], np.zeros((h_old, block))])
        bottom_M = np.zeros((block, h_old + block))
        M['Whh'] = np.vstack([top_M, bottom_M])
        
        top_Vv = np.hstack([Vv['Whh'], np.zeros((h_old, block))])
        bottom_Vv = np.zeros((block, h_old + block))
        Vv['Whh'] = np.vstack([top_Vv, bottom_Vv])
        
        M['Why'] = np.vstack([M['Why'], np.zeros((block, V))])
        Vv['Why'] = np.vstack([Vv['Why'], np.zeros((block, V))])

    def slice_optimizer_states(h):
        for state in (M, Vv):
            state['Wxh'] = state['Wxh'][:, :h]
            state['bh'] = state['bh'][:h]
            state['Whh'] = state['Whh'][:h, :h]
            state['Why'] = state['Why'][:h, :]

    fails = 0
    # Capture initial network as baseline
    best = (net.loss(Xva, Yva), net.copy(), net.h)
    
    while net.h < hmax:
        for _ in range(grow_every):
            step()
        v = net.loss(Xva, Yva)
        if v < best[0] - margin:
            best = (v, net.copy(), net.h)
            fails = 0
        else:
            fails += 1
            if fails >= patience:
                break
        grow()
        
    # Settle period on the best network size
    best_net = best[1]
    best_loss = best[0]
    best_h = best[2]
    
    # Rollback net and optimizer states to matching shape
    net = best_net.copy()
    slice_optimizer_states(best_h)
    
    for _ in range(settle):
        step()
        v = net.loss(Xva, Yva)
        if v < best_loss:
            best_loss = v
            best_net = net.copy()
            
    return best_net, best_loss, best_h, t[0]


def generate(net, prompt, length=120, temp=0.7, seed=1):
    rng = np.random.RandomState(seed)
    ctx = [stoi.get(c, 0) for c in prompt.lower()]
    ctx = ([stoi.get(' ', 0)] * net.K + ctx)[-net.K:]
    out = list(prompt)
    for _ in range(length):
        x = np.zeros((1, net.K * net.V), dtype=np.float32)
        for j, c in enumerate(ctx[-net.K:]):
            x[0, j * net.V + c] = 1.0
        p = net.forward(x)[0]
        logits = np.log(p + 1e-12) / temp
        p = np.exp(logits - logits.max()); p /= p.sum()
        nxt = rng.choice(net.V, p=p)
        out.append(itos[nxt])
        ctx.append(nxt)
    return "".join(out)


if __name__ == "__main__":
    print("Running Cycle 8 context length sweep for RNN substrate...")
    print("Corpus size: %d | Vocab V=%d" % (N_CHARS, V))
    print("-" * 50)
    
    results = {}
    for K_val in [8, 12, 16, 24]:
        print("\n--- Training RNN with context K=%d ---" % K_val)
        Xtr, Ytr, Xva, Yva = build_dataset(K_val)
        net, val_loss, final_h, steps = train_rnn_governor(Xtr, Ytr, Xva, Yva)
        perplexity = np.exp(val_loss)
        results[K_val] = (val_loss, perplexity, final_h)
        print("Done: self-sized to H=%d | validation loss: %.3f | perplexity: %.2f | steps: %d" 
              % (final_h, val_loss, perplexity, steps))
        print("Sample generation:")
        print(generate(net, "first citizen:\n", length=120))
        print("-" * 50)
        
    print("\nSummary of Context Length Sweep:")
    print("K\tWidth H\tVal Loss\tPerplexity")
    for K_val in sorted(results.keys()):
        vl, perp, fh = results[K_val]
        print("%d\t%d\t%.3f\t\t%.2f" % (K_val, fh, vl, perp))
