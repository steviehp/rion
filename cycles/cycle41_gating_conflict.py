"""
cycle41_gating_conflict.py  --  Cycle 41: Gating under Representation Conflict

Evaluates standard (target-agnostic) and target-aware factual-consistency gating 
under noisy and contradictory database conditions on character-level Shakespeare.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add project root to python path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

from src.seq_rnn import SeqRNN
from cycles import cycle6_realtext as data
from cycles.cycle15_param_efficiency import evaluate_knn_lm

# Force printing to flush immediately
import builtins
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)
sys.stdout.reconfigure(line_buffering=True)

# ---------------------------------------------------------------------------
# Load Dataset (Tiny Shakespeare character level)
# ---------------------------------------------------------------------------
N_CHARS = 20000
VAL_FRAC = 0.1
K_LEN = 16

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

# ---------------------------------------------------------------------------
# Training Gated RNN with custom conflict injections
# ---------------------------------------------------------------------------
def train_gated(net, X, Y, X_val, Y_val, epochs, conflict_type, conflict_rate, target_aware=False, lr=0.01, batch_size=256, seed=42):
    rng = np.random.RandomState(seed)
    n = len(X)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: np.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: np.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    
    # 1. Build initial training datastore
    net.forward(X)
    H_train = net.H[-1].copy()
    Y_train = Y.copy()
    
    # 2. Corrupt training target database to simulate conflict or noise
    Y_db = Y_train.copy()
    if conflict_rate > 0:
        n_corrupt = int(n * conflict_rate)
        # Select random indices to corrupt
        corrupt_idx = rng.choice(n, n_corrupt, replace=False)
        if conflict_type == "noise":
            # Substitute with random vocab tokens
            Y_db[corrupt_idx] = rng.choice(net.V, n_corrupt)
        elif conflict_type == "contradiction":
            # Systematic contradiction (shift by 1)
            Y_db[corrupt_idx] = (Y_train[corrupt_idx] + 1) % net.V
            
    # Track metrics
    history_core_val_loss = []
    history_hybrid_val_loss = []
    history_lam_clean = []
    history_lam_conflict = []
    
    max_entropy = np.log(net.V)
    
    for epoch in range(epochs):
        idx = rng.permutation(n)
        
        # Track gating rates for this epoch
        epoch_lams_clean = []
        epoch_lams_conflict = []
        
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            nb = len(b)
            Yoh = np.zeros((nb, net.V))
            Yoh[np.arange(nb), Y[b]] = 1
            t_opt += 1
            
            # Forward pass
            p = net.forward(X[b])
            H_final = net.H[-1]
            
            # Distance matrix to database keys
            H_final_sq = np.sum(H_final**2, axis=1, keepdims=True)
            H_train_sq = np.sum(H_train**2, axis=1, keepdims=True).T
            # Safe sqrt
            dists = np.sqrt(np.maximum(0.0, H_final_sq + H_train_sq - 2.0 * (H_final @ H_train.T)))
            
            # For each item in batch, find nearest neighbor in database
            nn_indices = dists.argmin(axis=1) # shape (nb,)
            d_mins = dists[np.arange(nb), nn_indices]
            
            # Base gating calculation
            ents = -np.sum(p * np.log(p + 1e-12), axis=1)
            ent_norms = ents / max_entropy
            lam_i = 0.85 * np.exp(-(d_mins**2) / 0.6) * ent_norms # shape (nb,)
            
            # Apply target-aware factual consistency gating
            if target_aware:
                # Retrieve targets from the database
                y_retrieved = Y_db[nn_indices]
                # Compare retrieved target with ground truth target
                y_true = Y[b]
                is_consistent = (y_retrieved == y_true).astype(np.float32)
                # If contradictory/noisy, indicator is 0, turning off the discount
                lam_i = lam_i * is_consistent
                
            discount = 1.0 - lam_i
            
            # Split clean vs conflict indices for logging
            for i, idx_in_dataset in enumerate(b):
                is_corrupted = (Y_db[idx_in_dataset] != Y_train[idx_in_dataset])
                if is_corrupted:
                    epoch_lams_conflict.append(lam_i[i])
                else:
                    epoch_lams_clean.append(lam_i[i])
                    
            dlog = (p - Yoh) / nb
            dlog = dlog * discount[:, None]
            
            # BPTT and gradient updates
            gWhy = H_final.T @ dlog
            gby = dlog.sum(0)
            
            gWxh = np.zeros_like(net.Wxh)
            gWhh = np.zeros_like(net.Whh)
            gbh = np.zeros_like(net.bh)
            
            dH = dlog @ net.Why.T
            for t in reversed(range(net.K)):
                Ht = net.H[t]
                Ht_prev = net.H[t-1] if t > 0 else np.zeros((nb, net.h))
                dAt = dH * (1 - Ht ** 2)
                
                gbh += dAt.sum(0)
                gWhh += Ht_prev.T @ dAt
                np.add.at(gWxh, net.C[:, t], dAt)
                
                dH = dAt @ net.Whh.T
                
            g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
            for k in keys:
                g[k] = np.clip(g[k], -5.0, 5.0)
                M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                mh = M[k] / (1 - bb1 ** t_opt)
                vh = Vv[k] / (1 - bb2 ** t_opt)
                setattr(net, k, getattr(net, k) - lr * mh / (np.sqrt(vh) + eps))
                
        # Re-build training datastore at the end of epoch
        net.forward(X)
        H_train = net.H[-1].copy()
        
        # Validation evaluation
        val_loss = net.loss(X_val, Y_val)
        history_core_val_loss.append(val_loss)
        
        # Blended validation loss
        hybrid_val_loss = evaluate_knn_lm(net, H_train, Y_db, X_val, Y_val, k_neighbors=16, lambda_coef=0.7)
        history_hybrid_val_loss.append(hybrid_val_loss)
        
        history_lam_clean.append(np.mean(epoch_lams_clean) if len(epoch_lams_clean) > 0 else 0.0)
        history_lam_conflict.append(np.mean(epoch_lams_conflict) if len(epoch_lams_conflict) > 0 else 0.0)
        
    return history_core_val_loss, history_hybrid_val_loss, history_lam_clean, history_lam_conflict

# ---------------------------------------------------------------------------
# Main Sweep Execution
# ---------------------------------------------------------------------------
def main():
    epochs = 15
    lr = 0.01
    h_dim = 8
    
    # Define Sweep configurations
    sweeps = [
        # (name, conflict_type, conflict_rate, target_aware, color, linestyle)
        ("Baseline (No Gating)", "none", 0.0, False, "#e57373", "--"),
        ("Agnostic (20% Contradiction)", "contradiction", 0.2, False, "#ffa726", "-"),
        ("Aware (20% Contradiction)", "contradiction", 0.2, True, "#66bb6a", "-"),
        ("Agnostic (50% Contradiction)", "contradiction", 0.5, False, "#ab47bc", "-"),
        ("Aware (50% Contradiction)", "contradiction", 0.5, True, "#26a69a", "-"),
        ("Agnostic (50% Noise)", "noise", 0.5, False, "#29b6f6", "-"),
        ("Aware (50% Noise)", "noise", 0.5, True, "#5c6bc0", "-"),
    ]
    
    results = {}
    
    for name, c_type, rate, aware, color, style in sweeps:
        print(f"\n--- Training: {name} ---")
        net = SeqRNN(K_LEN * V, h_dim, V, seed=42)
        
        # If baseline, train using plain SGD
        if c_type == "none":
            # For baseline, we just train with normal train loop
            history_train = []
            history_val = []
            for ep in range(epochs):
                net.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
                history_val.append(net.loss(Xva, Yva))
            # Mock empty hybrid and lam histories for baseline
            results[name] = (history_val, history_val, [0.0]*epochs, [0.0]*epochs, color, style)
        else:
            core_val, hybrid_val, lam_clean, lam_conflict, = train_gated(
                net, Xtr, Ytr, Xva, Yva, epochs=epochs, 
                conflict_type=c_type, conflict_rate=rate, target_aware=aware, 
                lr=lr, batch_size=256, seed=42
            )
            results[name] = (core_val, hybrid_val, lam_clean, lam_conflict, color, style)
            
    # -----------------------------------------------------------------------
    # Plotting Results
    # -----------------------------------------------------------------------
    # Setup premium dark theme style
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    epoch_list = np.arange(1, epochs + 1)
    
    # Subplot 1: Core Validation Perplexity
    ax1.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    for name, (core_val, _, _, _, color, style) in results.items():
        ppl_val = np.exp(core_val)
        ax1.plot(epoch_list, ppl_val, label=name, color=color, linestyle=style, linewidth=2.0)
    ax1.set_xlabel("Epochs", fontsize=10, labelpad=8)
    ax1.set_ylabel("Core Validation Perplexity (PPL)", fontsize=10, labelpad=8)
    ax1.set_title("Core Language Representation Quality (PPL)", fontsize=11, fontweight="bold", pad=12)
    ax1.legend(facecolor="#16171d", edgecolor="#2c2d38", fontsize=8)
    
    # Subplot 2: Gating Rates (lam) on clean vs conflicting steps
    ax2.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    for name, (_, _, lam_clean, lam_conflict, color, style) in results.items():
        if "Baseline" in name:
            continue
        ax2.plot(epoch_list, lam_clean, label=f"{name} - Clean", color=color, linestyle="-", linewidth=1.5)
        if np.max(lam_conflict) > 0:
            ax2.plot(epoch_list, lam_conflict, label=f"{name} - Conflict/Noise", color=color, linestyle=":", linewidth=2.0)
    ax2.set_xlabel("Epochs", fontsize=10, labelpad=8)
    ax2.set_ylabel("Gating Discount Coefficient (lambda)", fontsize=10, labelpad=8)
    ax2.set_title("Gating Discount Rate: Clean vs. Conflict Steps", fontsize=11, fontweight="bold", pad=12)
    ax2.legend(facecolor="#16171d", edgecolor="#2c2d38", fontsize=7, ncol=2)
    
    plt.suptitle("Cycle 41: Gating under Representation Conflict & Factual Consistency", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle41_gating_conflict.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    # Print final summary table
    print("\n" + "="*80)
    print("Cycle 41 Leaderboard:")
    print(f"{'Model / Gating Configuration':<35} | {'Core PPL':<10} | {'Hybrid PPL':<10} | {'Lam (Conflict)':<15}")
    print("-"*80)
    for name, (core_val, hybrid_val, _, lam_conflict, _, _) in results.items():
        print(f"{name:<35} | {np.exp(core_val[-1]):<10.2f} | {np.exp(hybrid_val[-1]):<10.2f} | {lam_conflict[-1]:<15.4f}")
    print("="*80)
    
if __name__ == "__main__":
    main()
