"""
brute_force_eq3.py  --  Equation 3: Memory-Augmented Step Transitions

Implements step-by-step memory lookup inside the recurrent state updates:
    h_t = tanh(h_{t-1} W_hh + x_t W_xh + b_h + O_t)
where O_t is read from the concept store at each step using key similarity.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
import cycles.cycle6_realtext as data
from cycles.cycle10_concept_store import build_dataset, V, K_LEN

N_CHARS = 20000
VAL_FRAC = 0.1

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)


def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class RNNWithStepMemory:
    def __init__(self, D, h, V, M_size=8, seed=0):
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
        
        # Memory Store (Keys & Values inside the hidden representation space)
        self.K_store = rng.randn(M_size, h) * np.sqrt(1.0 / h)
        self.V_store = rng.randn(M_size, h) * np.sqrt(1.0 / h) * 0.05
        
        self.H = None  # (K, N, h)
        self.C = None  # (N, K)
        self.alphas = None  # (K, N, M)

    @property
    def h(self):
        return self.Wxh.shape[1]

    def forward(self, X):
        N = X.shape[0]
        self.C = X.reshape(N, self.K, self.V).argmax(axis=2)
        self.H = []
        self.alphas = []
        
        H_prev = np.zeros((N, self.h_dim))
        for t in range(self.K):
            # Compute memory read O_t based on H_prev
            # Similarity score between H_prev (N, h) and K_store (M, h)
            S_t = (H_prev @ self.K_store.T) / np.sqrt(self.h_dim)  # (N, M)
            alpha_t = _softmax(S_t)  # (N, M)
            self.alphas.append(alpha_t)
            
            # Read vector O_t (N, h)
            O_t = alpha_t @ self.V_store
            
            # Update state
            Xt = self.Wxh[self.C[:, t]]
            Ht = np.tanh(Xt + H_prev @ self.Whh + self.bh + O_t)
            self.H.append(Ht)
            H_prev = Ht
            
        logits = self.H[-1] @ self.Why + self.by
        return _softmax(logits)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())

    def train(self, X, Y, Xva, Yva, epochs=15, lr=0.01, batch_size=256, seed=0):
        rng = np.random.RandomState(seed)
        n = len(X)
        keys = ['Wxh', 'Whh', 'bh', 'Why', 'by', 'K_store', 'V_store']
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
                
                # Initialize gradients
                gWhy = self.H[-1].T @ dlog
                gby = dlog.sum(0)
                
                gWxh = np.zeros_like(self.Wxh)
                gWhh = np.zeros_like(self.Whh)
                gbh = np.zeros_like(self.bh)
                gK_store = np.zeros_like(self.K_store)
                gV_store = np.zeros_like(self.V_store)
                
                # BPTT
                dH = dlog @ self.Why.T  # Gradient wrt final hidden state h_K
                
                for step_idx in reversed(range(self.K)):
                    Ht = self.H[step_idx]
                    Ht_prev = self.H[step_idx - 1] if step_idx > 0 else np.zeros((nb, self.h_dim))
                    alpha_t = self.alphas[step_idx]
                    
                    # dtanh local gradient
                    dAt = dH * (1 - Ht ** 2)
                    
                    # Accumulate standard RNN grads
                    gbh += dAt.sum(0)
                    gWhh += Ht_prev.T @ dAt
                    np.add.at(gWxh, self.C[:, step_idx], dAt)
                    
                    # Gradients backpropagated through memory read O_t = alpha_t @ V_store
                    # Since H_t = tanh(Xt + H_prev W_hh + bh + O_t)
                    # dO_t is exactly dAt!
                    dO_t = dAt
                    gV_store += alpha_t.T @ dO_t
                    dalpha_t = dO_t @ self.V_store.T
                    
                    # Softmax backward
                    dS_t = alpha_t * (dalpha_t - np.sum(dalpha_t * alpha_t, axis=1, keepdims=True))
                    
                    # Similarity backward: S_t = H_prev @ K_store.T / sqrt(h)
                    gK_store += (dS_t.T @ Ht_prev) / np.sqrt(self.h_dim)
                    dh_prev_mem = (dS_t @ self.K_store) / np.sqrt(self.h_dim)
                    
                    # Total gradient backpropagated to H_prev
                    dH = dAt @ self.Whh.T + dh_prev_mem
                    
                g = {
                    'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 
                    'Why': gWhy, 'by': gby, 
                    'K_store': gK_store, 'V_store': gV_store
                }
                
                # Optimizer step with clipping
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
    return 2 * V_dim * h_dim + h_dim**2 + h_dim + V_dim


def count_step_memory_params(h_dim, V_dim, M_size):
    return count_rnn_params(h_dim, V_dim) + 2 * M_size * h_dim


if __name__ == "__main__":
    print("=== Brute-Forcing Equation 3: Memory-Augmented Step Transitions ===")
    epochs = 20
    lr = 0.01
    
    # Model A: Pure RNN H=8
    pA = count_rnn_params(8, V)
    print("Training Model A: Pure RNN (H=8, %d params)..." % pA)
    netA = SeqRNN(K_LEN * V, 8, V, seed=42)
    history_A = []
    for ep in range(epochs):
        netA.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
        history_A.append(netA.loss(Xva, Yva))
    valA = history_A[-1]
    
    # Model B: RNN H=8 + Step Memory M=8 (Equation 3)
    pB = count_step_memory_params(8, V, 8)
    print("Training Model B: RNN (H=8) + Step Memory (M=8, %d params)..." % pB)
    netB = RNNWithStepMemory(K_LEN * V, 8, V, M_size=8, seed=42)
    history_B = netB.train(Xtr, Ytr, Xva, Yva, epochs=epochs, lr=lr, batch_size=256, seed=42)
    valB = history_B[-1]
    
    # Model C: Pure RNN H=10
    pC = count_rnn_params(10, V)
    print("Training Model C: Pure RNN (H=10, %d params)..." % pC)
    netC = SeqRNN(K_LEN * V, 10, V, seed=42)
    history_C = []
    for ep in range(epochs):
        netC.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
        history_C.append(netC.loss(Xva, Yva))
    valC = history_C[-1]
    
    print("\n" + "=" * 60)
    print("Experiment Results:")
    print("Model\t\t\tParams\tVal Loss\tPerplexity")
    print("Pure RNN (H=8)\t\t%d\t%.4f\t\t%.2f" % (pA, valA, np.exp(valA)))
    print("RNN+StepMemory (M=8)\t%d\t%.4f\t\t%.2f" % (pB, valB, np.exp(valB)))
    print("Pure RNN (H=10)\t\t%d\t%.4f\t\t%.2f" % (pC, valC, np.exp(valC)))
    print("=" * 60)
    
    # Plot curves
    import matplotlib.pyplot as plt
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(8, 4.5))
    plt.rcParams['figure.facecolor'] = '#1a1a1e'
    plt.rcParams['axes.facecolor'] = '#232329'
    plt.rcParams['axes.edgecolor'] = '#3c3c43'
    plt.rcParams['axes.labelcolor'] = '#e3e3e6'
    plt.rcParams['xtick.color'] = '#a1a1a8'
    plt.rcParams['ytick.color'] = '#a1a1a8'
    plt.rcParams['text.color'] = '#e3e3e6'
    
    x_axis = np.arange(1, epochs + 1)
    plt.plot(x_axis, history_A, linewidth=2.0, color='#ef5350', label='Model A: Pure RNN H=8')
    plt.plot(x_axis, history_B, linewidth=2.5, color='#ffb74d', label='Model B: RNN H=8 + StepMemory M=8 (Eq 3)')
    plt.plot(x_axis, history_C, linewidth=2.0, color='#26a69a', label='Model C: Pure RNN H=10')
    
    plt.title('Cycle 12: Equation 3 vs Baselines', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=10, labelpad=10)
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    plot_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "brute_force_eq3.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"\nSaved learning curve comparison to: {plot_path}")
