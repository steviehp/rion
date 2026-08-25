"""
cycle11_mdl_extractor.py  --  MDL-Gated Concept Extraction Experiment

Implements:
1. Baseline RNN training (H=4).
2. Sleep-phase: K-Means clustering of hidden states, MDL validation, and extraction of concepts.
3. Hybrid RNN + MDL Concept Store model.
4. Parameter-equivalent Pure RNN baseline.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN

N_CHARS = 20000
VAL_FRAC = 0.1

# Load dataset
Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)


def kmeans(X, k_clusters, max_iter=25, seed=42):
    """NumPy-only K-Means clustering."""
    rng = np.random.RandomState(seed)
    N_samples = len(X)
    if N_samples < k_clusters:
        k_clusters = N_samples
    idx = rng.choice(N_samples, k_clusters, replace=False)
    centroids = X[idx].copy()
    
    for _ in range(max_iter):
        # Distances to centroids
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)
        
        # Update centroids
        new_centroids = np.zeros_like(centroids)
        for i in range(k_clusters):
            mask = (labels == i)
            if mask.sum() > 0:
                new_centroids[i] = X[mask].mean(axis=0)
            else:
                new_centroids[i] = X[rng.choice(N_samples)]
                
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids, labels


class SeqRNNWithMDLStore:
    def __init__(self, base_rnn, K_store, V_store, sigma=0.6):
        self.base_rnn = base_rnn.copy()
        self.K_store = K_store  # shape (M, h)
        self.V_store = V_store  # shape (M, V)
        self.sigma = sigma
        self.K = base_rnn.K
        self.V = base_rnn.V
        self.h = base_rnn.h

    def forward(self, X):
        N = X.shape[0]
        # Get base RNN predictions and cache hidden states
        P_base = self.base_rnn.forward(X)
        H_final = self.base_rnn.H[-1]  # (N, h)
        
        if len(self.K_store) == 0:
            return P_base
            
        P_final = np.zeros_like(P_base)
        for i in range(N):
            hi = H_final[i]
            # Compute Euclidean distances to keys
            dists = np.linalg.norm(self.K_store - hi, axis=1)
            j = dists.argmin()
            dist_min = dists[j]
            
            # Soft weight based on distance
            w = np.exp(- (dist_min ** 2) / (2 * (self.sigma ** 2)))
            # Interpolate prediction
            P_final[i] = (1.0 - w) * P_base[i] + w * self.V_store[j]
            
        # Normalize just in case of precision issues
        P_final = P_final / P_final.sum(axis=1, keepdims=True)
        return P_final

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())


def count_rnn_params(h_dim, V_dim):
    return 2 * V_dim * h_dim + h_dim**2 + h_dim + V_dim


def run_mdl_experiment(lambda_mdl=0.6, k_clusters=24):
    print("=== Cycle 11: MDL-Gated Concept Extraction Experiment ===")
    epochs = 15
    lr = 0.01
    
    # 1. Train Model A: Tiny base RNN (H=4)
    print("\nTraining Model A: Base RNN (H=4)...")
    netA = SeqRNN(K_LEN * V, 4, V, seed=42)
    netA.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=42)
    lossA = netA.loss(Xva, Yva)
    print("Model A Validation Loss: %.4f" % lossA)
    
    # 2. Sleep Phase: Extract hidden states and evaluate clusters under MDL
    print("\nSleep Phase: Clustering hidden states and applying MDL filter...")
    # Gather hidden states on a subset of training data to extract concepts
    subset_size = 6000
    X_sub, Y_sub = Xtr[:subset_size], Ytr[:subset_size]
    netA.forward(X_sub)
    H_sub = netA.H[-1]  # (subset_size, h)
    P_base_sub = netA.forward(X_sub)
    
    centroids, labels = kmeans(H_sub, k_clusters=k_clusters)
    
    accepted_keys = []
    accepted_values = []
    
    # MDL parameters
    # Complexity of one concept = h + V = 4 + 36 = 40 parameters
    complexity_cost = 4 + V
    penalty_nats = lambda_mdl * complexity_cost
    
    for c in range(k_clusters):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) < 3:  # ignore tiny clusters
            continue
            
        # Compute empirical target distribution
        counts = np.zeros(V)
        for idx in idx_c:
            counts[Y_sub[idx]] += 1
        counts += 0.05  # Laplace smoothing
        v_dist = counts / counts.sum()
        
        # Calculate Information Gain
        gain = 0.0
        for idx in idx_c:
            y_true = Y_sub[idx]
            base_loss = -np.log(P_base_sub[idx, y_true] + 1e-12)
            concept_loss = -np.log(v_dist[y_true] + 1e-12)
            gain += (base_loss - concept_loss)
            
        # MDL Decision
        q_score = gain - penalty_nats
        if q_score > 0:
            accepted_keys.append(centroids[c])
            accepted_values.append(v_dist)
            print(f"  Concept {c} ACCEPTED: Size={len(idx_c)} | Gain={gain:.2f} nats | Penalty={penalty_nats:.2f} nats | Q={q_score:.2f}")
        else:
            pass  # Rejected
            
    M_accepted = len(accepted_keys)
    print(f"\nMDL Filter completed. Accepted {M_accepted}/{k_clusters} concept candidates.")
    
    # 3. Create Model B: RNN (H=4) + MDL Concept Store
    K_store = np.array(accepted_keys)
    V_store = np.array(accepted_values)
    netB = SeqRNNWithMDLStore(netA, K_store, V_store)
    lossB = netB.loss(Xva, Yva)
    
    paramsA = count_rnn_params(4, V)
    paramsB = paramsA + M_accepted * (4 + V)
    
    print("\nModel B (RNN H=4 + MDL Store) Validation Loss: %.4f" % lossB)
    
    # 4. Find and train Model C: Parameter-equivalent Pure RNN baseline
    # Find h_C such that count_rnn_params(h_C) approx paramsB
    h_c = 4
    for test_h in range(4, 24):
        if count_rnn_params(test_h, V) <= paramsB:
            h_c = test_h
            
    paramsC = count_rnn_params(h_c, V)
    print(f"\nTraining Model C: Pure RNN (H={h_c}, {paramsC} params) to match Model B's size ({paramsB} params)...")
    netC = SeqRNN(K_LEN * V, h_c, V, seed=42)
    netC.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=42)
    lossC = netC.loss(Xva, Yva)
    print("Model C Validation Loss: %.4f" % lossC)
    
    print("\n" + "=" * 60)
    print("Cycle 11 Comparison:")
    print("Model\t\t\tParams\tVal Loss\tPerplexity")
    print("Model A: Pure RNN (H=4)\t%d\t%.4f\t\t%.2f" % (paramsA, lossA, np.exp(lossA)))
    print("Model B: RNN+MDL Store\t%d\t%.4f\t\t%.2f" % (paramsB, lossB, np.exp(lossB)))
    print("Model C: Pure RNN (H=%d)\t%d\t%.4f\t\t%.2f" % (h_c, paramsC, lossC, np.exp(lossC)))
    print("=" * 60)
    
    # Let's save a plot of these results to data/concept_store_mdl.png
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
    
    models = ['Model A (H=4)', f'Model B (H=4 + Store M={M_accepted})', f'Model C (H={h_c})']
    losses = [lossA, lossB, lossC]
    colors = ['#ef5350', '#ab47bc', '#26a69a']
    
    bars = plt.bar(models, losses, color=colors, width=0.5)
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.title('Cycle 11: MDL-Gated Concept Extraction Performance', fontsize=12, fontweight='bold', pad=15)
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha='center', va='bottom', color='#e3e3e6')
        
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "concept_store_mdl.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"\nSaved comparison chart to: {plot_path}")


if __name__ == "__main__":
    run_mdl_experiment()
