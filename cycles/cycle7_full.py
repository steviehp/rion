import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_lm import SeqMLP
from cycles.cycle6_realtext import Xtr, Ytr, Xva, Yva, V, k

def gated_plastic(hmax=64, block=2, grow_every=200, margin=0.002, patience=4, lr=0.01, bs=256, seed=2):
    D = Xtr.shape[1]; net = SeqMLP(D, 2, V, seed=seed)
    keys = ['W1', 'b1', 'W2', 'b2']; bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    Vv = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    n = len(Xtr); idx = np.arange(n); rng = np.random.RandomState(0); t = [0]; pos = [0]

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
        M['W1'] = np.hstack([M['W1'], np.zeros((D0, block))]); Vv['W1'] = np.hstack([Vv['W1'], np.zeros((D0, block))])
        M['b1'] = np.concatenate([M['b1'], np.zeros(block)]); Vv['b1'] = np.concatenate([Vv['b1'], np.zeros(block)])
        M['W2'] = np.vstack([M['W2'], np.zeros((block, net.V))]); Vv['W2'] = np.vstack([Vv['W2'], np.zeros((block, net.V))])

    best, best_net, best_h, fails = 1e9, None, 0, 0
    while net.h < hmax:
        for _ in range(grow_every):
            step()
        v = net.loss(Xva, Yva)
        if v < best - margin:
            best, best_net, best_h, fails = v, net.copy(), net.h, 0
        else:
            fails += 1
            if fails >= patience:
                break
        grow()
    return best_net, best_h, best, t[0]

if __name__ == "__main__":
    print("best swept (cycle 6): H=32 @ 2.084")
    print("old train-then-grow governor (cycle 6): H=18 @ 2.107  (BEHIND)\n")
    bn, bh, bce, steps = gated_plastic()
    print("PLASTIC governor: self-sized to H=%d, held-out %.3f  (%d steps)" % (bh, bce, steps))
    print("VERDICT vs best swept 2.084 -> %s" % ("MATCHES (cycle-6 wall is down)" if bce <= 2.084 + 0.02 else "still behind by %.3f" % (bce - 2.084)))
