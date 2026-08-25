"""
cycle20_substrate_sweep.py  --  Cycle 20: Substrate & Tokenization Sweep

Trains 4 models under gated-gradient training (Eq 3) and compares their validation
loss in a normalized metric: nats per character.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.seq_rnn import SeqRNN
from src.seq_gru import SeqGRU
from src.tokenizer import BPETokenizer
from cycles.cycle10_concept_store import text as raw_text
from cycles.cycle17_gated_gradients import train_gated_gradient
from cycles.cycle18_generation_benchmark import generate_hybrid, save_generation_demo

# Dummy character-level tokenizer to unify API
class CharTokenizer:
    def __init__(self, text):
        self.vocab = sorted(list(set(text)))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = {i: c for i, c in enumerate(self.vocab)}
    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]
    def decode(self, ids):
        return "".join([self.itos[int(i)] for i in ids])

# GRU training function with Gated-Gradient Discounting (Eq 3)
def train_gru_gated_gradient(net, X, Y, X_val, Y_val, epochs, lr=0.01, batch_size=256, seed=42):
    rng = np.random.RandomState(seed)
    n = len(X)
    keys = ['Wxz', 'Whz', 'bz', 'Wxr', 'Whr', 'br', 'Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: np.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: np.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    
    net.forward(X)
    H_train = net.H[-1].copy()
    
    history_train = []
    history_val = []
    
    max_entropy = np.log(net.V)
    
    for epoch in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            nb = len(b)
            Yoh = np.zeros((nb, net.V))
            Yoh[np.arange(nb), Y[b]] = 1
            t_opt += 1
            
            p = net.forward(X[b])
            H_final = net.H[-1]
            
            # Matrix-vector distance computation to training set
            H_final_sq = np.sum(H_final**2, axis=1, keepdims=True)
            H_train_sq = np.sum(H_train**2, axis=1, keepdims=True).T
            dists = np.sqrt(np.maximum(0.0, H_final_sq + H_train_sq - 2.0 * (H_final @ H_train.T)))
            
            d_mins = dists.min(axis=1)
            ents = -np.sum(p * np.log(p + 1e-12), axis=1)
            ent_norms = ents / max_entropy
            lam_i = 0.85 * np.exp(-(d_mins**2) / 0.6) * ent_norms
            discount = 1.0 - lam_i
            
            dlog = (p - Yoh) / nb
            dlog = dlog * discount[:, None]
            
            # Gradients
            gWhy = H_final.T @ dlog
            gby = dlog.sum(0)
            
            gWxz = np.zeros_like(net.Wxz)
            gWhz = np.zeros_like(net.Whz)
            gbz = np.zeros_like(net.bz)
            
            gWxr = np.zeros_like(net.Wxr)
            gWhr = np.zeros_like(net.Whr)
            gbr = np.zeros_like(net.br)
            
            gWxh = np.zeros_like(net.Wxh)
            gWhh = np.zeros_like(net.Whh)
            gbh = np.zeros_like(net.bh)
            
            dH = dlog @ net.Why.T
            
            for t in reversed(range(net.K)):
                ht = net.H[t]
                h_prev = net.H[t-1] if t > 0 else np.zeros((nb, net.h))
                zt = net.Z[t]
                rt = net.R[t]
                h_tilde_t = net.H_tilde[t]
                
                dh_tilde = dH * zt
                dzt = dH * (h_tilde_t - h_prev)
                dh_prev = dH * (1.0 - zt)
                
                da_z = dzt * zt * (1.0 - zt)
                gbz += da_z.sum(0)
                gWhz += h_prev.T @ da_z
                np.add.at(gWxz, net.C[:, t], da_z)
                
                da_h = dh_tilde * (1.0 - h_tilde_t**2)
                gbh += da_h.sum(0)
                h_reset = rt * h_prev
                gWhh += h_reset.T @ da_h
                np.add.at(gWxh, net.C[:, t], da_h)
                
                dh_reset = da_h @ net.Whh.T
                drt = dh_reset * h_prev
                da_r = drt * rt * (1.0 - rt)
                gbr += da_r.sum(0)
                gWhr += h_prev.T @ da_r
                np.add.at(gWxr, net.C[:, t], da_r)
                
                dh_prev += dh_reset * rt + da_z @ net.Whz.T + da_r @ net.Whr.T
                dH = dh_prev
                
            g = {'Wxz': gWxz, 'Whz': gWhz, 'bz': gbz, 'Wxr': gWxr, 'Whr': gWhr, 'br': gbr, 'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
            for k in keys:
                g[k] = np.clip(g[k], -5.0, 5.0)
                M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                mh = M[k] / (1 - bb1 ** t_opt)
                vh = Vv[k] / (1 - bb2 ** t_opt)
                setattr(net, k, getattr(net, k) - lr * mh / (np.sqrt(vh) + eps))
                
        net.forward(X)
        H_train = net.H[-1].copy()
        
        train_l = net.loss(X, Y)
        val_l = net.loss(X_val, Y_val)
        history_train.append(train_l)
        history_val.append(val_l)
        print(f"  Epoch {epoch+1:<2} | Train Loss: {train_l:.4f} | Val Loss: {val_l:.4f}")
        
    return history_train, history_val

# Helper to build dataset based on tokenizer
def build_dataset_for_tok(tokenizer, codes, k, V_size):
    n = len(codes) - k
    X = np.zeros((n, k * V_size), dtype=np.float32)
    Y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        rows = np.arange(k)
        X[i, rows * V_size + codes[i:i + k]] = 1.0
        Y[i] = codes[i + k]
    
    rng = np.random.RandomState(42)
    idx = rng.permutation(n)
    n_val = int(n * 0.1)
    va, tr = idx[:n_val], idx[n_val:]
    return X[tr], Y[tr], X[va], Y[va]

# Unified loss per character calculation (both standard and hybrid kNN)
def evaluate_loss_per_char(net, H_train, Y_train, X_val, Y_val, tokenizer, k_neighbors=16, lambda_coef=0.7):
    # Run model forward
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
        idx_k = d.argsort()[:k_neighbors]
        d_k = d[idx_k]
        y_k = Y_train[idx_k]
        
        if k_neighbors == 1:
            w_k = np.array([1.0])
        else:
            w_k = np.exp(-d_k / max(d_k.mean(), 1e-5))
            w_k = w_k / w_k.sum()
            
        P_knn = np.zeros(V_dim)
        for val_idx, y_val in enumerate(y_k):
            P_knn[y_val] += w_k[val_idx]
            
        P_blend[i] = (1.0 - lambda_coef) * P_rnn[i] + lambda_coef * P_knn
        
    # Calculate total cross-entropy in nats
    total_loss_nats = -np.sum(np.log(P_blend[np.arange(N_val), Y_val] + 1e-12))
    
    # Calculate total characters decoded from Y_val targets
    total_chars = sum(len(tokenizer.decode([y])) for y in Y_val)
    
    return float(total_loss_nats / total_chars)

def main():
    epochs = 30
    K_LEN = 16
    
    # Setup tokenizers
    print("Fitting tokenizers...")
    char_tok = CharTokenizer(raw_text)
    bpe_tok = BPETokenizer()
    bpe_tok.fit(raw_text, 128)
    
    V_char = len(char_tok.vocab)
    V_bpe = len(bpe_tok.vocab)
    
    # Encode codes
    char_codes = np.array(char_tok.encode(raw_text), dtype=np.int64)
    bpe_codes = np.array(bpe_tok.encode(raw_text), dtype=np.int64)
    
    # Build datasets
    Xtr_char, Ytr_char, Xva_char, Yva_char = build_dataset_for_tok(char_tok, char_codes, K_LEN, V_char)
    Xtr_bpe, Ytr_bpe, Xva_bpe, Yva_bpe = build_dataset_for_tok(bpe_tok, bpe_codes, K_LEN, V_bpe)
    
    results = {}
    
    # Configuration 1: Character RNN Baseline (h=8)
    print("\n=== Config 1: Character RNN Baseline (h=8) ===")
    net1 = SeqRNN(K_LEN * V_char, 8, V_char, seed=42)
    train_gated_gradient(net1, Xtr_char, Ytr_char, Xva_char, Yva_char, epochs=epochs, seed=42)
    net1.forward(Xtr_char)
    H1_train = net1.H[-1].copy()
    val_loss_char1 = evaluate_loss_per_char(net1, H1_train, Ytr_char, Xva_char, Yva_char, char_tok)
    results['Config 1 (Char RNN)'] = val_loss_char1
    
    # Configuration 2: Character GRU (h=4)
    print("\n=== Config 2: Character GRU (h=4) ===")
    net2 = SeqGRU(K_LEN * V_char, 4, V_char, seed=42)
    train_gru_gated_gradient(net2, Xtr_char, Ytr_char, Xva_char, Yva_char, epochs=epochs, seed=42)
    net2.forward(Xtr_char)
    H2_train = net2.H[-1].copy()
    val_loss_char2 = evaluate_loss_per_char(net2, H2_train, Ytr_char, Xva_char, Yva_char, char_tok)
    results['Config 2 (Char GRU)'] = val_loss_char2
    
    # Configuration 3: Subword RNN (h=2)
    print("\n=== Config 3: Subword RNN (h=2) ===")
    net3 = SeqRNN(K_LEN * V_bpe, 2, V_bpe, seed=42)
    train_gated_gradient(net3, Xtr_bpe, Ytr_bpe, Xva_bpe, Yva_bpe, epochs=epochs, seed=42)
    net3.forward(Xtr_bpe)
    H3_train = net3.H[-1].copy()
    val_loss_char3 = evaluate_loss_per_char(net3, H3_train, Ytr_bpe, Xva_bpe, Yva_bpe, bpe_tok)
    results['Config 3 (Subword RNN)'] = val_loss_char3
    
    # Configuration 4: Subword GRU (h=1)
    print("\n=== Config 4: Subword GRU (h=1) ===")
    net4 = SeqGRU(K_LEN * V_bpe, 1, V_bpe, seed=42)
    train_gru_gated_gradient(net4, Xtr_bpe, Ytr_bpe, Xva_bpe, Yva_bpe, epochs=epochs, seed=42)
    net4.forward(Xtr_bpe)
    H4_train = net4.H[-1].copy()
    val_loss_char4 = evaluate_loss_per_char(net4, H4_train, Ytr_bpe, Xva_bpe, Yva_bpe, bpe_tok)
    results['Config 4 (Subword GRU)'] = val_loss_char4
    
    print("\n" + "=" * 60)
    print("Cycle 20 head-to-head results (Nats per Character):")
    print("-" * 60)
    for k, v in results.items():
        print(f"{k:<30} {v:.6f} nats/char (PPL: {np.exp(v):.2f})")
    print("=" * 60)
    
    # Plot results
    plt.figure(figsize=(9, 5))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['figure.facecolor'] = '#1a1a1e'
    plt.rcParams['axes.facecolor'] = '#232329'
    plt.rcParams['axes.edgecolor'] = '#3c3c43'
    plt.rcParams['axes.labelcolor'] = '#e3e3e6'
    plt.rcParams['xtick.color'] = '#a1a1a8'
    plt.rcParams['ytick.color'] = '#a1a1a8'
    plt.rcParams['text.color'] = '#e3e3e6'
    
    labels = list(results.keys())
    losses = list(results.values())
    colors = ['#ff7043', '#42a5f5', '#66bb6a', '#ab47bc']
    
    bars = plt.bar(labels, losses, color=colors, width=0.45)
    plt.ylabel('Validation Loss (Nats per Character)', fontsize=10, labelpad=10)
    plt.title('Cycle 20: Substrate vs. Tokenization Normalized Comparison', fontsize=12, fontweight='bold', pad=15)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha='center', va='bottom', color='#e3e3e6', fontsize=9)
        
    plt.tight_layout()
    plot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    plot_path = os.path.join(plot_dir, "cycle20_substrate_sweep.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"\nSaved comparison chart to: {plot_path}")

if __name__ == "__main__":
    main()
