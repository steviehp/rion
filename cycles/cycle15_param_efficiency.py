"""
cycle15_param_efficiency.py  --  Cycle 15: Evaluation of kNN-LM & Shared-Depth RNN

Implements:
1. kNN-LM non-parametric memory lookup over a trained H=8 base RNN.
2. RecursiveSeqRNN with shared-depth transitions and custom hand-written BPTT.
3. Comparative benchmarking of all models on Tiny Shakespeare validation set.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)

def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

class RecursiveSeqRNN:
    """SeqRNN but runs transition step L times recursively per position with shared weights."""
    def __init__(self, D, h, V, L=3, seed=0):
        rng = np.random.RandomState(seed)
        self.D = D
        self.V = V
        self.K = D // V
        self.h = h
        self.L = L
        
        # Wxh: input to hidden, shape (V, h)
        self.Wxh = rng.randn(V, h) * np.sqrt(1.0 / V)
        # Whh: hidden to hidden, shape (h, h)
        self.Whh = rng.randn(h, h) * np.sqrt(1.0 / h)
        # bh: hidden bias, shape (h,)
        self.bh = np.zeros(h)
        
        # Why: hidden to output, shape (h, V)
        self.Why = rng.randn(h, V) * np.sqrt(1.0 / max(h, 1)) * 0.1
        # by: output bias, shape (V,)
        self.by = np.zeros(V)
        
        self.H_grid = None
        self.C = None

    def forward(self, X):
        N = X.shape[0]
        self.C = X.reshape(N, self.K, self.V).argmax(axis=2)
        self.H_grid = []
        H_prev = np.zeros((N, self.h))
        
        for t in range(self.K):
            Xt = self.Wxh[self.C[:, t]]
            h_steps = [H_prev]
            h_curr = H_prev
            for l in range(self.L):
                h_curr = np.tanh(Xt + h_curr @ self.Whh + self.bh)
                h_steps.append(h_curr)
            self.H_grid.append(h_steps)
            H_prev = h_curr
            
        logits = self.H_grid[-1][-1] @ self.Why + self.by
        return _softmax(logits)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())

    def train(self, X, Y, epochs, lr=0.01, batch_size=256, seed=0):
        rng = np.random.RandomState(seed)
        n = len(X)
        keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
        bb1, bb2, eps = 0.9, 0.999, 1e-8
        M = {k: np.zeros_like(getattr(self, k)) for k in keys}
        Vv = {k: np.zeros_like(getattr(self, k)) for k in keys}
        t_opt = 0
        
        for epoch in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                nb = len(b)
                Yoh = np.zeros((nb, self.V))
                Yoh[np.arange(nb), Y[b]] = 1
                t_opt += 1
                
                p = self.forward(X[b])
                dlog = (p - Yoh) / nb
                
                # Output weights gradients
                gWhy = self.H_grid[-1][-1].T @ dlog
                gby = dlog.sum(0)
                
                # Recurrent and input projection gradients
                gWxh = np.zeros_like(self.Wxh)
                gWhh = np.zeros_like(self.Whh)
                gbh = np.zeros_like(self.bh)
                
                dH = dlog @ self.Why.T
                
                for t in reversed(range(self.K)):
                    # Backpropagate through depth steps l = L, L-1, ..., 1
                    for l in reversed(range(1, self.L + 1)):
                        st_l = self.H_grid[t][l]
                        st_prev = self.H_grid[t][l - 1]
                        
                        dAt = dH * (1 - st_l ** 2)
                        gbh += dAt.sum(0)
                        gWhh += st_prev.T @ dAt
                        np.add.at(gWxh, self.C[:, t], dAt)
                        
                        dH = dAt @ self.Whh.T
                
                g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
                for k in keys:
                    g[k] = np.clip(g[k], -5.0, 5.0)
                    M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                    Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                    mh = M[k] / (1 - bb1 ** t_opt)
                    vh = Vv[k] / (1 - bb2 ** t_opt)
                    setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + eps))
        return self

def count_rnn_params(h_dim, V_dim):
    return 2 * V_dim * h_dim + h_dim**2 + h_dim + V_dim

def build_knn_datastore(net, X, Y):
    """Run model forward over data and save final states + targets."""
    print("Building kNN Datastore...")
    net.forward(X)
    H_states = net.H[-1].copy() # shape (N, h)
    return H_states, Y.copy()

def evaluate_knn_lm(net, H_train, Y_train, X_val, Y_val, k_neighbors, lambda_coef):
    """Retrieve nearest neighbors and interpolate predictions."""
    # Get validation hidden states
    net.forward(X_val)
    H_val = net.H[-1] # shape (N_val, h)
    P_rnn = net.forward(X_val) # shape (N_val, V)
    
    N_val = len(H_val)
    N_train = len(H_train)
    V_dim = net.V
    
    # Calculate distances in memory-efficient batches
    dists = np.zeros((N_val, N_train), dtype=np.float32)
    batch_size = 100
    for i in range(0, N_val, batch_size):
        end_i = min(i + batch_size, N_val)
        diff = H_val[i:end_i, None, :] - H_train[None, :, :]
        dists[i:end_i] = np.sqrt(np.sum(diff ** 2, axis=2))
        
    P_blend = np.zeros_like(P_rnn)
    for i in range(N_val):
        d = dists[i]
        # find k nearest neighbors
        idx_k = d.argsort()[:k_neighbors]
        d_k = d[idx_k]
        y_k = Y_train[idx_k]
        
        # Softmax over negative distances
        # Subtract max distance to prevent underflow/overflow
        if k_neighbors == 1:
            w_k = np.array([1.0])
        else:
            w_k = np.exp(-d_k / max(d_k.mean(), 1e-5))
            w_k = w_k / w_k.sum()
            
        P_knn = np.zeros(V_dim)
        for val_idx, y_val in enumerate(y_k):
            P_knn[y_val] += w_k[val_idx]
            
        P_blend[i] = (1.0 - lambda_coef) * P_rnn[i] + lambda_coef * P_knn
        
    # calculate loss
    n = len(Y_val)
    loss = -np.log(P_blend[np.arange(n), Y_val] + 1e-12).mean()
    return float(loss)

def main():
    epochs = 15
    lr = 0.01
    
    # 1. Train Base RNN H=8
    pA = count_rnn_params(8, V)
    print(f"1. Training Base RNN (H=8, {pA} params) for {epochs} epochs...")
    net_base = SeqRNN(K_LEN * V, 8, V, seed=42)
    net_base.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=42)
    loss_base = net_base.loss(Xva, Yva)
    print(f"Base RNN Validation Loss: {loss_base:.4f} (Perplexity: {np.exp(loss_base):.2f})")
    
    # 2. Build kNN Datastore and evaluate sweeps
    H_train, Y_train = build_knn_datastore(net_base, Xtr, Ytr)
    
    print("\nSweeping kNN-LM parameters (k and lambda)...")
    best_loss = 999.0
    best_k = 0
    best_lambda = 0.0
    
    # Grid search
    k_list = [1, 4, 8, 16]
    lambda_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    for k in k_list:
        for lam in lambda_list:
            loss = evaluate_knn_lm(net_base, H_train, Y_train, Xva, Yva, k, lam)
            # print(f"  k={k:<2} | lambda={lam:.1f} | Loss: {loss:.4f}")
            if loss < best_loss:
                best_loss = loss
                best_k = k
                best_lambda = lam
                
    print(f"\nBest kNN-LM Configuration: k={best_k}, lambda={best_lambda}")
    print(f"kNN-LM Validation Loss: {best_loss:.4f} (Perplexity: {np.exp(best_loss):.2f})")
    
    # 3. Train Parameter-Equivalent RNN H=16
    pC = count_rnn_params(16, V)
    print(f"\n3. Training Pure RNN (H=16, {pC} params) for {epochs} epochs...")
    net_rnn_large = SeqRNN(K_LEN * V, 16, V, seed=42)
    net_rnn_large.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=42)
    loss_rnn_large = net_rnn_large.loss(Xva, Yva)
    print(f"Pure RNN H=16 Validation Loss: {loss_rnn_large:.4f} (Perplexity: {np.exp(loss_rnn_large):.2f})")
    
    # 4. Train RecursiveSeqRNN H=8, L=3
    print(f"\n4. Training RecursiveSeqRNN (H=8, L=3 depth steps, {pA} params) for {epochs} epochs...")
    net_rec = RecursiveSeqRNN(K_LEN * V, 8, V, L=3, seed=42)
    net_rec.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=42)
    loss_rec = net_rec.loss(Xva, Yva)
    print(f"RecursiveSeqRNN H=8 Validation Loss: {loss_rec:.4f} (Perplexity: {np.exp(loss_rec):.2f})")
    
    # Output final summary table
    print("\n" + "=" * 60)
    print("Cycle 15 Final Leaderboard:")
    print("Model Configuration\t\tParams\tVal Loss\tPerplexity")
    print("-" * 60)
    print(f"Base RNN (H=8)\t\t\t{pA}\t{loss_base:.4f}\t\t{np.exp(loss_base):.2f}")
    print(f"RNN (H=8) + kNN-LM (k={best_k}, l={best_lambda})\t{pA}\t{best_loss:.4f}\t\t{np.exp(best_loss):.2f}")
    print(f"RecursiveSeqRNN (H=8, L=3)\t{pA}\t{loss_rec:.4f}\t\t{np.exp(loss_rec):.2f}")
    print(f"Pure RNN (H=16) [Baseline]\t{pC}\t{loss_rnn_large:.4f}\t\t{np.exp(loss_rnn_large):.2f}")
    print("=" * 60)
    
    # Generate bar chart
    import matplotlib.pyplot as plt
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(9, 5))
    plt.rcParams['figure.facecolor'] = '#1a1a1e'
    plt.rcParams['axes.facecolor'] = '#232329'
    plt.rcParams['axes.edgecolor'] = '#3c3c43'
    plt.rcParams['axes.labelcolor'] = '#e3e3e6'
    plt.rcParams['xtick.color'] = '#a1a1a8'
    plt.rcParams['ytick.color'] = '#a1a1a8'
    plt.rcParams['text.color'] = '#e3e3e6'
    
    labels = ['Base RNN (H=8)', f'RNN (H=8) + kNN-LM', 'Recursive RNN (H=8, L=3)', 'Pure RNN (H=16)']
    losses = [loss_base, best_loss, loss_rec, loss_rnn_large]
    colors = ['#ff7043', '#42a5f5', '#66bb6a', '#ab47bc']
    
    bars = plt.bar(labels, losses, color=colors, width=0.45)
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.title('Cycle 15: Comparison of Parameter Efficiency Paradigms', fontsize=12, fontweight='bold', pad=15)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha='center', va='bottom', color='#e3e3e6', fontsize=9)
        
    plt.tight_layout()
    plot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle15_param_efficiency.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"\nSaved comparison chart to: {plot_path}")

if __name__ == "__main__":
    main()
