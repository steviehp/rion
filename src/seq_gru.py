"""
seq_gru.py  --  windowed Gated Recurrent Unit (GRU) language model (numpy only)
"""

import numpy as np

def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

class SeqGRU:
    def __init__(self, D, h, V, seed=0):
        rng = np.random.RandomState(seed)
        self.D = D
        self.V = V
        self.K = D // V
        self.h = h
        
        # Gates parameters
        # Update gate
        self.Wxz = rng.randn(V, h) * np.sqrt(1.0 / V)
        self.Whz = rng.randn(h, h) * np.sqrt(1.0 / h)
        self.bz = np.zeros(h)
        
        # Reset gate
        self.Wxr = rng.randn(V, h) * np.sqrt(1.0 / V)
        self.Whr = rng.randn(h, h) * np.sqrt(1.0 / h)
        self.br = np.zeros(h)
        
        # Candidate state
        self.Wxh = rng.randn(V, h) * np.sqrt(1.0 / V)
        self.Whh = rng.randn(h, h) * np.sqrt(1.0 / h)
        self.bh = np.zeros(h)
        
        # Output parameters
        self.Why = rng.randn(h, V) * np.sqrt(1.0 / max(h, 1)) * 0.1
        self.by = np.zeros(V)
        
        # Cache variables
        self.H = None
        self.Z = None
        self.R = None
        self.H_tilde = None
        self.C = None

    def forward(self, X):
        N = X.shape[0]
        self.C = X.reshape(N, self.K, self.V).argmax(axis=2)
        self.H = []
        self.Z = []
        self.R = []
        self.H_tilde = []
        
        H_prev = np.zeros((N, self.h))
        for t in range(self.K):
            X_t_z = self.Wxz[self.C[:, t]]
            X_t_r = self.Wxr[self.C[:, t]]
            X_t_h = self.Wxh[self.C[:, t]]
            
            # z_t = sigmoid(Wxz * x_t + Whz * h_prev + bz)
            zt = _sigmoid(X_t_z + H_prev @ self.Whz + self.bz)
            # r_t = sigmoid(Wxr * x_t + Whr * h_prev + br)
            rt = _sigmoid(X_t_r + H_prev @ self.Whr + self.br)
            # h_tilde = tanh(Wxh * x_t + Whh * (r_t * h_prev) + bh)
            h_tilde_t = np.tanh(X_t_h + (rt * H_prev) @ self.Whh + self.bh)
            # h_t = (1 - z_t) * h_prev + z_t * h_tilde
            ht = (1.0 - zt) * H_prev + zt * h_tilde_t
            
            self.H.append(ht)
            self.Z.append(zt)
            self.R.append(rt)
            self.H_tilde.append(h_tilde_t)
            H_prev = ht
            
        logits = self.H[-1] @ self.Why + self.by
        return _softmax(logits)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())

    def copy(self):
        c = SeqGRU.__new__(SeqGRU)
        c.D, c.V, c.K, c.h = self.D, self.V, self.K, self.h
        c.Wxz, c.Whz, c.bz = self.Wxz.copy(), self.Whz.copy(), self.bz.copy()
        c.Wxr, c.Whr, c.br = self.Wxr.copy(), self.Whr.copy(), self.br.copy()
        c.Wxh, c.Whh, c.bh = self.Wxh.copy(), self.Whh.copy(), self.bh.copy()
        c.Why, c.by = self.Why.copy(), self.by.copy()
        c.H = None
        c.Z = None
        c.R = None
        c.H_tilde = None
        c.C = None
        return c
