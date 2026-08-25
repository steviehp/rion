"""
neuron_importance.py  --  neuron importance and pruning study

Trains a SeqMLP, computes activation and weight metrics for each neuron,
calculates ablation importance, runs correlation analyses, and simulates pruning.
"""

import os
import numpy as np
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_lm import SeqMLP
from cycles import cycle6_realtext as data

N_CHARS = 20000
VAL_FRAC = 0.1

# Load data
text = data._load_text().lower()[:N_CHARS]
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
codes = np.array([stoi[c] for c in text], dtype=np.int64)

# Build windowed dataset for k=8
k = 8
n = len(codes) - k
X = np.zeros((n, k * V), dtype=np.float32)
Y = np.zeros(n, dtype=np.int64)
for i in range(n):
    for j in range(k):
        X[i, j * V + codes[i + j]] = 1.0
    Y[i] = codes[i + k]

rng = np.random.RandomState(42)
idx = rng.permutation(n)
n_val = int(n * VAL_FRAC)
va, tr = idx[:n_val], idx[n_val:]
Xtr, Ytr, Xva, Yva = X[tr], Y[tr], X[va], Y[va]


def rank_data(x):
    return x.argsort().argsort().astype(float)


def spearman_correlation(x, y):
    n = len(x)
    if n <= 1:
        return 0.0
    rx = rank_data(x)
    ry = rank_data(y)
    d = rx - ry
    return 1.0 - (6.0 * np.sum(d**2)) / (n * (n**2 - 1.0))


def run_importance_study(h=32, epochs=40, lr=0.01, seed=0):
    print("Training baseline MLP with H=%d..." % h)
    D = Xtr.shape[1]
    net = SeqMLP(D, h, V, seed=seed)
    net.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=seed)
    
    base_loss = net.loss(Xva, Yva)
    print("Baseline validation loss: %.4f" % base_loss)
    
    # Cache activations on validation set
    net.forward(Xva)
    A1_val = net.A1  # (N_val, h)
    
    # Metrics per neuron
    delta_ls = []
    w1_norms = []
    w2_norms = []
    act_means = []
    act_stds = []
    
    W2_orig = net.W2.copy()
    
    for i in range(h):
        # 1. Ablation Importance (Delta L)
        net.W2 = W2_orig.copy()
        net.W2[i, :] = 0.0
        loss_ablate = net.loss(Xva, Yva)
        delta_l = loss_ablate - base_loss
        delta_ls.append(delta_l)
        
        # 2. Weight Norms
        w1_norm = np.linalg.norm(net.W1[:, i])
        w2_norm = np.linalg.norm(W2_orig[i, :])
        w1_norms.append(w1_norm)
        w2_norms.append(w2_norm)
        
        # 3. Activation statistics
        act_means.append(np.mean(np.abs(A1_val[:, i])))
        act_stds.append(np.std(A1_val[:, i]))
        
    net.W2 = W2_orig  # Restore
    
    delta_ls = np.array(delta_ls)
    w1_norms = np.array(w1_norms)
    w2_norms = np.array(w2_norms)
    act_means = np.array(act_means)
    act_stds = np.array(act_stds)
    
    print("\nNeuron Importance Results:")
    print("Neuron\tDelta L\t\tW1 Norm\t\tW2 Norm\t\tMean |Act|")
    for i in range(h):
        print("%d\t%.6f\t%.4f\t\t%.4f\t\t%.4f" % (i, delta_ls[i], w1_norms[i], w2_norms[i], act_means[i]))
        
    # Correlations
    corr_w1 = spearman_correlation(delta_ls, w1_norms)
    corr_w2 = spearman_correlation(delta_ls, w2_norms)
    corr_act = spearman_correlation(delta_ls, act_means)
    
    print("\nSpearman Rank Correlations with functional importance (Delta L):")
    print("  Correlation with W1 norm   : %.4f" % corr_w1)
    print("  Correlation with W2 norm   : %.4f" % corr_w2)
    print("  Correlation with Mean |Act|: %.4f" % corr_act)
    
    # Pruning Simulation
    print("\n--- Pruning Simulation ---")
    print("Pruned\tMagnitude Loss\tAblation Loss\tRandom Loss")
    
    prune_counts = [1, 2, 4, 8, 12, 16, 20]
    for p in prune_counts:
        # Magnitude pruning: prune smallest W2 norm
        net_mag = net.copy()
        idx_mag = np.argsort(w2_norms)[:p]
        net_mag.W2[idx_mag, :] = 0.0
        loss_mag = net_mag.loss(Xva, Yva)
        
        # Ablation pruning: prune smallest Delta L
        net_abl = net.copy()
        idx_abl = np.argsort(delta_ls)[:p]
        net_abl.W2[idx_abl, :] = 0.0
        loss_abl = net_abl.loss(Xva, Yva)
        
        # Random pruning (average over 20 trials)
        losses_rand = []
        for r_seed in range(20):
            net_rand = net.copy()
            r_rng = np.random.RandomState(r_seed)
            idx_rand = r_rng.choice(h, p, replace=False)
            net_rand.W2[idx_rand, :] = 0.0
            losses_rand.append(net_rand.loss(Xva, Yva))
        loss_rand = np.mean(losses_rand)
        
        print("%d/%d\t%.4f\t\t%.4f\t\t%.4f" % (p, h, loss_mag, loss_abl, loss_rand))


if __name__ == "__main__":
    run_importance_study()
