"""
seq_rnn.py  --  windowed char-level RNN language model (numpy only)

A single hidden layer RNN over a window of characters, processed sequentially,
with a softmax output over the vocab at the final step.
"""

import numpy as np


def _softmax(Z, xp=np):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = xp.exp(Z)
    return E / E.sum(axis=1, keepdims=True)



class SeqRNN:
    def __init__(self, D, h, V, seed=0, xp=np):
        self.xp = xp
        rng = self.xp.random.RandomState(seed)
        self.D = D
        self.V = V
        self.K = D // V
        
        # Wxh: input to hidden, shape (V, h)
        self.Wxh = rng.randn(V, h) * self.xp.sqrt(1.0 / V)
        # Whh: hidden to hidden, shape (h, h)
        self.Whh = rng.randn(h, h) * self.xp.sqrt(1.0 / h)
        # bh: hidden bias, shape (h,)
        self.bh = self.xp.zeros(h)
        
        # Why: hidden to output, shape (h, V)
        self.Why = rng.randn(h, V) * self.xp.sqrt(1.0 / max(h, 1)) * 0.1
        # by: output bias, shape (V,)
        self.by = self.xp.zeros(V)
        
        self.H = None
        self.C = None

    @property
    def h(self):
        return self.Wxh.shape[1]

    def forward(self, X):
        xp = self.xp
        N = X.shape[0]
        self.C = X.reshape(N, self.K, self.V).argmax(axis=2)
        self.H = []
        H_prev = xp.zeros((N, self.h))
        for t in range(self.K):
            Xt = self.Wxh[self.C[:, t]]
            Ht = xp.tanh(Xt + H_prev @ self.Whh + self.bh)
            self.H.append(Ht)
            H_prev = Ht
        logits = self.H[-1] @ self.Why + self.by
        return _softmax(logits, xp=xp)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-self.xp.log(p[np.arange(n), Y] + 1e-12).mean())

    def copy(self):
        c = SeqRNN.__new__(SeqRNN)
        c.D, c.V, c.K = self.D, self.V, self.K
        c.xp = self.xp
        c.Wxh = self.Wxh.copy()
        c.Whh = self.Whh.copy()
        c.bh = self.bh.copy()
        c.Why = self.Why.copy()
        c.by = self.by.copy()
        c.H = None
        c.C = None
        return c

    def train(self, X, Y, epochs, lr=0.01, batch_size=256, seed=0):
        """Plain minibatch SGD with Adam and gradient clipping."""
        xp = self.xp
        rng = xp.random.RandomState(seed)
        n = len(X)
        keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
        bb1, bb2, eps = 0.9, 0.999, 1e-8
        M = {k: xp.zeros_like(getattr(self, k)) for k in keys}
        Vv = {k: xp.zeros_like(getattr(self, k)) for k in keys}
        t_opt = 0
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                nb = len(b)
                Yoh = xp.zeros((nb, self.V)); Yoh[xp.arange(nb), Y[b]] = 1
                t_opt += 1
                
                p = self.forward(X[b])
                dlog = (p - Yoh) / nb
                
                gWhy = self.H[-1].T @ dlog
                gby = dlog.sum(0)
                
                gWxh = xp.zeros_like(self.Wxh)
                gWhh = xp.zeros_like(self.Whh)
                gbh = xp.zeros_like(self.bh)
                
                dH = dlog @ self.Why.T
                for t in reversed(range(self.K)):
                    Ht = self.H[t]
                    Ht_prev = self.H[t-1] if t > 0 else xp.zeros((nb, self.h))
                    dAt = dH * (1 - Ht ** 2)
                    
                    gbh += dAt.sum(0)
                    gWhh += Ht_prev.T @ dAt
                    xp.add.at(gWxh, self.C[:, t], dAt)
                    
                    dH = dAt @ self.Whh.T
                
                g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
                for k in keys:
                    g[k] = xp.clip(g[k], -5.0, 5.0)
                    M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                    Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                    mh = M[k] / (1 - bb1 ** t_opt)
                    vh = Vv[k] / (1 - bb2 ** t_opt)
                    setattr(self, k, getattr(self, k) - lr * mh / (xp.sqrt(vh) + eps))
        return self

