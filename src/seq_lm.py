"""
seq_lm.py  --  windowed char-level MLP language model (numpy only)

The substrate the cycle-7 growth experiments stand on. A single hidden layer
(tanh) over a window of one-hot characters, softmax output over the vocab.

Interface required by cycle7_plastic.py / cycle7_full.py:
    net = SeqMLP(D, h, V, seed)
    p   = net.forward(X)      # (n, V) probabilities; also caches net.A1
    net.A1                    # (n, h) hidden activations from the last forward
    net.W1, net.b1, net.W2, net.b2
    net.h                     # property: current hidden width  (= W1.shape[1])
    net.V                     # vocab size
    net.loss(X, Y)            # mean cross-entropy (nats)
    net.copy()                # deep copy
    net.train(X, Y, epochs, lr, batch_size)   # from-scratch SGD baseline
"""

import numpy as np


def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class SeqMLP:
    def __init__(self, D, h, V, seed=0):
        rng = np.random.RandomState(seed)
        self.D = D
        self.V = V
        # tanh-friendly init for W1; W2 small so early logits are near-uniform
        self.W1 = rng.randn(D, h) * np.sqrt(1.0 / D)
        self.b1 = np.zeros(h)
        self.W2 = rng.randn(h, V) * np.sqrt(1.0 / max(h, 1)) * 0.1
        self.b2 = np.zeros(V)
        self.A1 = None

    @property
    def h(self):
        return self.W1.shape[1]

    def forward(self, X):
        self.A1 = np.tanh(X @ self.W1 + self.b1)
        return _softmax(self.A1 @ self.W2 + self.b2)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())

    def copy(self):
        c = SeqMLP.__new__(SeqMLP)
        c.D, c.V = self.D, self.V
        c.W1 = self.W1.copy(); c.b1 = self.b1.copy()
        c.W2 = self.W2.copy(); c.b2 = self.b2.copy()
        c.A1 = None
        return c

    def train(self, X, Y, epochs, lr=0.01, batch_size=256, seed=0):
        """Plain minibatch SGD with Adam — the from-scratch baseline."""
        rng = np.random.RandomState(seed)
        n = len(X)
        keys = ['W1', 'b1', 'W2', 'b2']
        bb1, bb2, eps = 0.9, 0.999, 1e-8
        M = {k: np.zeros_like(getattr(self, k)) for k in keys}
        Vv = {k: np.zeros_like(getattr(self, k)) for k in keys}
        t = 0
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                nb = len(b)
                Yoh = np.zeros((nb, self.V)); Yoh[np.arange(nb), Y[b]] = 1
                t += 1
                p = self.forward(X[b]); dlog = (p - Yoh) / nb
                g = {'W2': self.A1.T @ dlog, 'b2': dlog.sum(0)}
                dA1 = (dlog @ self.W2.T) * (1 - self.A1 ** 2)
                g['W1'] = X[b].T @ dA1; g['b1'] = dA1.sum(0)
                for k in keys:
                    M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                    Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                    mh = M[k] / (1 - bb1 ** t); vh = Vv[k] / (1 - bb2 ** t)
                    setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + eps))
        return self
