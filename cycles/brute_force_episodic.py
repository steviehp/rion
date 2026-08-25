"""
brute_force_episodic.py  --  Cycle 13: Brute-Forcing 5 Decoupled Memory Variants

Compares 5 different mathematical paradigms for decoupled episodic memory:
1. Variant 1: One-Shot Surprisal Writing (Dynamic Online Store)
2. Variant 2: Online MDL Pool (Information Gain Gating)
3. Variant 3: Concept-Discounted Gradients
4. Variant 4: Ignorance-Frontier Clustering
5. Variant 5: Robust Random Projection Matching
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN

N_CHARS = 20000
VAL_FRAC = 0.1

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)


def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def kmeans(X, k_clusters, max_iter=20, seed=42):
    rng = np.random.RandomState(seed)
    N_samples = len(X)
    if N_samples < k_clusters:
        k_clusters = N_samples
    idx = rng.choice(N_samples, k_clusters, replace=False)
    centroids = X[idx].copy()
    
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)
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


class HybridModel:
    """Wrapper that combines an RNN core with an episodic memory lookup."""
    def __init__(self, rnn, K_store, V_store, sigma=0.6, proj_mat=None):
        self.rnn = rnn.copy()
        self.K_store = K_store  # (M, h)
        self.V_store = V_store  # (M, V)
        self.sigma = sigma
        self.proj_mat = proj_mat  # For Variant 5 (orthogonal matching)
        self.K = rnn.K
        self.V = rnn.V
        self.h = rnn.h

    def forward(self, X):
        N = X.shape[0]
        P_base = self.rnn.forward(X)
        H_final = self.rnn.H[-1]
        
        if len(self.K_store) == 0:
            return P_base
            
        P_final = np.zeros_like(P_base)
        for i in range(N):
            hi = H_final[i]
            
            # Project if using Variant 5
            if self.proj_mat is not None:
                hi_proj = hi @ self.proj_mat
                keys_proj = self.K_store @ self.proj_mat
                dists = np.linalg.norm(keys_proj - hi_proj, axis=1)
            else:
                dists = np.linalg.norm(self.K_store - hi, axis=1)
                
            j = dists.argmin()
            dist_min = dists[j]
            
            w = np.exp(-(dist_min**2) / (2 * (self.sigma**2)))
            P_final[i] = (1.0 - w) * P_base[i] + w * self.V_store[j]
            
        return P_final / P_final.sum(axis=1, keepdims=True)

    def loss(self, X, Y):
        p = self.forward(X)
        n = len(Y)
        return float(-np.log(p[np.arange(n), Y] + 1e-12).mean())


# === Implement Variant 1: One-Shot Surprisal Writing ===
def run_variant1(net_base, theta=2.5, max_mem=40):
    print("Running Variant 1: One-Shot Surprisal Writing...")
    # Gather activations and write high-surprise states
    net = net_base.copy()
    N_samples = 4000
    X_sub, Y_sub = Xtr[:N_samples], Ytr[:N_samples]
    
    net.forward(X_sub)
    H_sub = net.H[-1]
    
    K_store = []
    V_store = []
    
    for i in range(N_samples):
        p_base = net.forward(X_sub[i:i+1])[0]
        y_true = Y_sub[i]
        err = -np.log(p_base[y_true] + 1e-12)
        
        if err > theta:
            h_state = H_sub[i]
            y_oh = np.zeros(V)
            y_oh[y_true] = 1.0
            
            # Check if similar key exists to average it out
            if len(K_store) > 0:
                dists = np.linalg.norm(np.array(K_store) - h_state, axis=1)
                j = dists.argmin()
                if dists[j] < 0.6:
                    K_store[j] = 0.8 * K_store[j] + 0.2 * h_state
                    V_store[j] = 0.8 * V_store[j] + 0.2 * y_oh
                    V_store[j] /= V_store[j].sum()
                    continue
            
            # Append if new
            K_store.append(h_state)
            V_store.append(y_oh)
            
            if len(K_store) >= max_mem:
                break
                
    K_store = np.array(K_store)
    V_store = np.array(V_store)
    
    model = HybridModel(net, K_store, V_store)
    return model, len(K_store)


# === Implement Variant 2: Online MDL Pool ===
def run_variant2(net_base, lambda_mdl=0.4, k_clusters=24):
    print("Running Variant 2: Online MDL Gating...")
    net = net_base.copy()
    subset_size = 5000
    X_sub, Y_sub = Xtr[:subset_size], Ytr[:subset_size]
    net.forward(X_sub)
    H_sub = net.H[-1]
    P_base_sub = net.forward(X_sub)
    
    centroids, labels = kmeans(H_sub, k_clusters=k_clusters)
    
    accepted_keys = []
    accepted_values = []
    
    # MDL Cost
    complexity_cost = net.h + V
    penalty_nats = lambda_mdl * complexity_cost
    
    for c in range(k_clusters):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) < 3:
            continue
            
        counts = np.zeros(V)
        for idx in idx_c:
            counts[Y_sub[idx]] += 1
        counts += 0.05
        v_dist = counts / counts.sum()
        
        # Calculate info gain
        gain = 0.0
        for idx in idx_c:
            y_true = Y_sub[idx]
            base_loss = -np.log(P_base_sub[idx, y_true] + 1e-12)
            concept_loss = -np.log(v_dist[y_true] + 1e-12)
            gain += (base_loss - concept_loss)
            
        if gain > penalty_nats:
            accepted_keys.append(centroids[c])
            accepted_values.append(v_dist)
            
    K_store = np.array(accepted_keys)
    V_store = np.array(accepted_values)
    
    model = HybridModel(net, K_store, V_store)
    return model, len(K_store)


# === Implement Variant 3: Concept-Discounted Gradients ===
def run_variant3(net_base, K_store, V_store, lr=0.01, epochs=5, bs=256):
    print("Running Variant 3: Concept-Discounted Gradients...")
    # Train with discounted gradients on steps where concepts match
    net = net_base.copy()
    
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    Vv = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    
    nn = len(Xtr)
    order = np.arange(nn)
    t = 0
    
    # For matching keys
    sigma = 0.6
    
    for epoch in range(epochs):
        pos = 0
        while pos + bs <= nn:
            b = order[pos:pos + bs]
            pos += bs
            nb = len(b)
            
            Yoh = np.zeros((nb, V))
            Yoh[np.arange(nb), Ytr[b]] = 1
            t += 1
            
            # forward
            p = net.forward(Xtr[b])
            H_final = net.H[-1]
            
            # Compute discount factor based on similarity to store
            discount = np.ones(nb)
            if len(K_store) > 0:
                for i in range(nb):
                    hi = H_final[i]
                    dists = np.linalg.norm(K_store - hi, axis=1)
                    dist_min = dists.min()
                    w = np.exp(-(dist_min**2) / (2 * (sigma**2)))
                    discount[i] = 1.0 - w  # Discount gradient if we match concept
                    
            dlog = (p - Yoh) / nb
            # Apply discount to loss gradient
            dlog = dlog * discount[:, None]
            
            gWhy = net.H[-1].T @ dlog
            gby = dlog.sum(0)
            gWxh = np.zeros_like(net.Wxh)
            gWhh = np.zeros_like(net.Whh)
            gbh = np.zeros_like(net.bh)
            
            dH = dlog @ net.Why.T
            for step_idx in reversed(range(net.K)):
                Ht = net.H[step_idx]
                Ht_prev = net.H[step_idx - 1] if step_idx > 0 else np.zeros((nb, net.h))
                dAt = dH * (1 - Ht ** 2)
                gbh += dAt.sum(0)
                gWhh += Ht_prev.T @ dAt
                np.add.at(gWxh, net.C[:, step_idx], dAt)
                dH = dAt @ net.Whh.T
                
            g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
            for kk in keys:
                g[kk] = np.clip(g[kk], -5.0, 5.0)
                M[kk] = bb1 * M[kk] + (1 - bb1) * g[kk]
                Vv[kk] = bb2 * Vv[kk] + (1 - bb2) * g[kk] ** 2
                mh = M[kk] / (1 - bb1 ** t)
                vh = Vv[kk] / (1 - bb2 ** t)
                setattr(net, kk, getattr(net, kk) - lr * mh / (np.sqrt(vh) + eps))
                
    model = HybridModel(net, K_store, V_store)
    return model, len(K_store)


# === Implement Variant 4: Ignorance-Frontier Clustering ===
def run_variant4(net_base, k_clusters=24):
    print("Running Variant 4: Ignorance-Frontier Clustering...")
    net = net_base.copy()
    subset_size = 5000
    X_sub, Y_sub = Xtr[:subset_size], Ytr[:subset_size]
    
    # Run predictions to get losses
    P_sub = net.forward(X_sub)
    losses_sub = -np.log(P_sub[np.arange(subset_size), Y_sub] + 1e-12)
    
    # Filter only "ignorance frontier" states (higher than median error)
    median_err = np.median(losses_sub)
    idx_high_err = np.where(losses_sub > median_err)[0]
    
    H_sub = net.H[-1][idx_high_err]
    P_base_sub = P_sub[idx_high_err]
    Y_sub_high = Y_sub[idx_high_err]
    
    centroids, labels = kmeans(H_sub, k_clusters=k_clusters)
    
    K_store = []
    V_store = []
    
    for c in range(k_clusters):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) < 3:
            continue
            
        counts = np.zeros(V)
        for idx in idx_c:
            counts[Y_sub_high[idx]] += 1
        counts += 0.05
        v_dist = counts / counts.sum()
        
        K_store.append(centroids[c])
        V_store.append(v_dist)
        
    K_store = np.array(K_store)
    V_store = np.array(V_store)
    
    model = HybridModel(net, K_store, V_store)
    return model, len(K_store)


# === Implement Variant 5: Robust Random Projection Matching ===
def run_variant5(net_base, K_store, V_store, proj_dim=3):
    print("Running Variant 5: Robust Random Projection Matching...")
    net = net_base.copy()
    h_dim = net.h
    
    # Generate fixed random orthogonal-like projection matrix
    rng = np.random.RandomState(1337)
    proj_mat = rng.randn(h_dim, proj_dim)
    # Orthonormalize columns
    proj_mat, _ = np.linalg.qr(proj_mat)
    
    model = HybridModel(net, K_store, V_store, proj_mat=proj_mat)
    return model, len(K_store)


if __name__ == "__main__":
    print("=== Brute-Forcing Cycle 13: 5 Decoupled Memory Variants ===")
    epochs = 15
    lr = 0.01
    h_dim = 6  # Tiny core hidden state
    
    print("\nTraining common base RNN (H=%d)..." % h_dim)
    net_base = SeqRNN(K_LEN * V, h_dim, V, seed=42)
    net_base.train(Xtr, Ytr, epochs=epochs, lr=lr, batch_size=256, seed=42)
    base_loss = net_base.loss(Xva, Yva)
    print("Base Core RNN validation loss: %.4f" % base_loss)
    
    # Standard MDL Concept Store from Cycle 11 (used as reference/pre-requisite for V3 & V5)
    print("\nPre-computing reference Concept Store...")
    ref_model, M_ref = run_variant2(net_base, lambda_mdl=0.4, k_clusters=24)
    ref_loss = ref_model.loss(Xva, Yva)
    print("Reference Concept Store loss: %.4f (M=%d)" % (ref_loss, M_ref))
    
    results = {}
    
    # 1. Variant 1
    m1, M1 = run_variant1(net_base, theta=2.6, max_mem=30)
    results['V1: One-Shot Writing'] = (m1.loss(Xva, Yva), M1)
    
    # 2. Variant 2
    m2, M2 = run_variant2(net_base, lambda_mdl=0.4, k_clusters=24)
    results['V2: Online MDL Gating'] = (m2.loss(Xva, Yva), M2)
    
    # 3. Variant 3
    # Concept-Discounted Gradients trains the core weights further under the discount
    m3, M3 = run_variant3(net_base, ref_model.K_store, ref_model.V_store, lr=lr, epochs=5)
    results['V3: Concept-Discounted Grads'] = (m3.loss(Xva, Yva), M3)
    
    # 4. Variant 4
    m4, M4 = run_variant4(net_base, k_clusters=24)
    results['V4: Ignorance-Frontier Cluster'] = (m4.loss(Xva, Yva), M4)
    
    # 5. Variant 5
    m5, M5 = run_variant5(net_base, ref_model.K_store, ref_model.V_store, proj_dim=4)
    results['V5: Random Projection Matching'] = (m5.loss(Xva, Yva), M5)
    
    print("\n" + "=" * 60)
    print("Cycle 13 Experiment Results (Base Core Loss: %.4f):" % base_loss)
    print("Variant\t\t\t\tStore Size M\tVal Loss\tPerplexity")
    for name, (loss, M) in results.items():
        print("%-32s\t%d\t\t%.4f\t\t%.2f" % (name, M, loss, np.exp(loss)))
    print("=" * 60)
    
    # Save a comparison bar chart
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
    
    names = list(results.keys())
    losses = [val[0] for val in results.values()]
    
    # Add base loss as a dashed baseline line
    plt.axhline(y=base_loss, color='#ef5350', linestyle='--', linewidth=1.5, label=f'Base RNN Core H=6 ({base_loss:.4f})')
    
    colors = ['#ff7043', '#42a5f5', '#66bb6a', '#ab47bc', '#26a69a']
    bars = plt.bar(names, losses, color=colors, width=0.4)
    
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.title('Cycle 13: Decoupled Memory Variants Comparison', fontsize=12, fontweight='bold', pad=15)
    plt.xticks(rotation=15, ha='right')
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.4f}", ha='center', va='bottom', color='#e3e3e6')
        
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "brute_force_episodic.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"\nSaved comparison chart to: {plot_path}")
