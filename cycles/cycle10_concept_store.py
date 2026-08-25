"""
concept_store.py  --  concept store experiment

Implements an external key-value concept store on top of a recurrent neural network
substrate. Compares:
  1. Pure RNN (H=8)
  2. RNN (H=8) + Concept Store (M=16)
  3. Pure RNN (H=16) - parameter-equivalent baseline
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles import cycle6_realtext as data

N_CHARS = 20000
VAL_FRAC = 0.1
K_LEN = 16

# Load data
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


Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)


class SeqRNNWithStore:
    def __init__(self, D, h, V, M_size=16, seed=0):
        rng = np.random.RandomState(seed)
        self.D = D
        self.V = V
        self.K = D // V
        self.h_dim = h
        self.M_size = M_size
        
        # RNN weights
        self.Wxh = rng.randn(V, h) * np.sqrt(1.0 / V)
        self.Whh = rng.randn(h, h) * np.sqrt(1.0 / h)
        self.bh = np.zeros(h)
        self.Why = rng.randn(h, V) * np.sqrt(1.0 / max(h, 1)) * 0.1
        self.by = np.zeros(V)
        
        # Concept Store weights
        self.K_store = rng.randn(M_size, h) * np.sqrt(1.0 / h)
        self.U_store = rng.randn(M_size, V) * 0.01  # small initially
        
        self.H = None
        self.C = None
        self.alpha = None  # Caches attention/softmax weights over memory

    @property
    def h(self):
        return self.Wxh.shape[1]

    def forward(self, X):
        N = X.shape[0]
        self.C = X.reshape(N, self.K, self.V).argmax(axis=2)
        self.H = []
        H_prev = np.zeros((N, self.h_dim))
        for t in range(self.K):
            Xt = self.Wxh[self.C[:, t]]
            Ht = np.tanh(Xt + H_prev @ self.Whh + self.bh)
            self.H.append(Ht)
            H_prev = Ht
            
        # Retrieve from Concept Store
        # H_final shape: (N, h)
        # K_store shape: (M, h)
        # S (similarity) shape: (N, M)
        H_final = self.H[-1]
        S = (H_final @ self.K_store.T) / np.sqrt(self.h_dim)
        
        # Softmax over memory
        S = S - S.max(axis=1, keepdims=True)
        E = np.exp(S)
        self.alpha = E / E.sum(axis=1, keepdims=True)  # (N, M)
        
        # O shape: (N, V)
        O = self.alpha @ self.U_store
        
        # Final logits
        logits = H_final @ self.Why + self.by + O
        
        # Softmax over vocabulary
        logits = logits - logits.max(axis=1, keepdims=True)
        E_vocab = np.exp(logits)
        return E_vocab / E_vocab.sum(axis=1, keepdims=True)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())

    def train(self, X, Y, Xva, Yva, epochs=15, lr=0.01, batch_size=256, seed=0):
        rng = np.random.RandomState(seed)
        n = len(X)
        keys = ['Wxh', 'Whh', 'bh', 'Why', 'by', 'K_store', 'U_store']
        bb1, bb2, eps = 0.9, 0.999, 1e-8
        M = {k: np.zeros_like(getattr(self, k)) for k in keys}
        Vv = {k: np.zeros_like(getattr(self, k)) for k in keys}
        t_opt = 0
        
        history = []
        for epoch in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                nb = len(b)
                Yoh = np.zeros((nb, self.V)); Yoh[np.arange(nb), Y[b]] = 1
                t_opt += 1
                
                # forward
                p = self.forward(X[b])
                dlog = (p - Yoh) / nb
                
                # Gradients from final output layer
                H_final = self.H[-1]
                gWhy = H_final.T @ dlog
                gby = dlog.sum(0)
                
                # Gradients to Concept Store
                # O = alpha @ U
                # loss gradient wrt O is dlog
                gU_store = self.alpha.T @ dlog  # (M, V)
                dalpha = dlog @ self.U_store.T  # (N, M)
                
                # Softmax backward for S
                dS = self.alpha * (dalpha - np.sum(dalpha * self.alpha, axis=1, keepdims=True))  # (N, M)
                
                # S = H_final @ K_store.T / sqrt(h)
                gK_store = (dS.T @ H_final) / np.sqrt(self.h_dim)  # (M, h)
                dh_final_store = (dS @ self.K_store) / np.sqrt(self.h_dim)  # (N, h)
                
                # Total gradient backpropagating into RNN final hidden state
                dH = dlog @ self.Why.T + dh_final_store
                
                # BPTT
                gWxh = np.zeros_like(self.Wxh)
                gWhh = np.zeros_like(self.Whh)
                gbh = np.zeros_like(self.bh)
                
                for step_idx in reversed(range(self.K)):
                    Ht = self.H[step_idx]
                    Ht_prev = self.H[step_idx - 1] if step_idx > 0 else np.zeros((nb, self.h_dim))
                    dAt = dH * (1 - Ht ** 2)
                    
                    gbh += dAt.sum(0)
                    gWhh += Ht_prev.T @ dAt
                    np.add.at(gWxh, self.C[:, step_idx], dAt)
                    
                    dH = dAt @ self.Whh.T
                
                g = {
                    'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 
                    'Why': gWhy, 'by': gby, 
                    'K_store': gK_store, 'U_store': gU_store
                }
                
                # Gradient clipping
                for k in keys:
                    g[k] = np.clip(g[k], -5.0, 5.0)
                    M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                    Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                    mh = M[k] / (1 - bb1 ** t_opt)
                    vh = Vv[k] / (1 - bb2 ** t_opt)
                    setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + eps))
                    
            val_l = self.loss(Xva, Yva)
            history.append(val_l)
            
        return history


def count_rnn_params(h_dim, V_dim):
    # Wxh: V*h, Whh: h*h, bh: h, Why: h*V, by: V
    return 2 * V_dim * h_dim + h_dim**2 + h_dim + V_dim


def count_store_params(h_dim, V_dim, M_size):
    # RNN: 2*V*h + h^2 + h + V, Store: M*h + M*V
    return count_rnn_params(h_dim, V_dim) + M_size * (h_dim + V_dim)


def generate_with_store(net, prompt, length=120, temp=0.7, seed=1):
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


def generate_rnn(net, prompt, length=120, temp=0.7, seed=1):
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


def run_experiment():
    epochs = 20
    lr = 0.01
    
    # Model A: Pure RNN H=8
    pA = count_rnn_params(8, V)
    print("Training Model A: Pure RNN (H=8, %d params)..." % pA)
    netA = SeqRNN(K_LEN * V, 8, V, seed=42)
    # We train using netA's train API but need to capture validation loss history
    history_A = []
    for ep in range(epochs):
        netA.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
        history_A.append(netA.loss(Xva, Yva))
    valA = history_A[-1]
    
    # Model B: RNN H=8 + Store M=16
    pB = count_store_params(8, V, 16)
    print("Training Model B: RNN (H=8) + Concept Store (M=16, %d params)..." % pB)
    netB = SeqRNNWithStore(K_LEN * V, 8, V, M_size=16, seed=42)
    history_B = netB.train(Xtr, Ytr, Xva, Yva, epochs=epochs, lr=lr, batch_size=256, seed=42)
    valB = history_B[-1]
    
    # Model C: Pure RNN H=16
    pC = count_rnn_params(16, V)
    print("Training Model C: Pure RNN (H=16, %d params)..." % pC)
    netC = SeqRNN(K_LEN * V, 16, V, seed=42)
    history_C = []
    for ep in range(epochs):
        netC.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
        history_C.append(netC.loss(Xva, Yva))
    valC = history_C[-1]
    
    print("\n" + "=" * 50)
    print("Experiment Results:")
    print("Model\t\tParams\tVal Loss\tPerplexity")
    print("Pure RNN (H=8)\t%d\t%.4f\t\t%.2f" % (pA, valA, np.exp(valA)))
    print("RNN+Store(M=16)\t%d\t%.4f\t\t%.2f" % (pB, valB, np.exp(valB)))
    print("Pure RNN (H=16)\t%d\t%.4f\t\t%.2f" % (pC, valC, np.exp(valC)))
    print("=" * 50)
    
    print("\nSample Generation Comparison:")
    print("\n--- Model A: Pure RNN (H=8) ---")
    print(generate_rnn(netA, "first citizen:\n"))
    print("\n--- Model B: RNN (H=8) + Concept Store (M=16) ---")
    print(generate_with_store(netB, "first citizen:\n"))
    print("\n--- Model C: Pure RNN (H=16) ---")
    print(generate_rnn(netC, "first citizen:\n"))


if __name__ == "__main__":
    run_experiment()
