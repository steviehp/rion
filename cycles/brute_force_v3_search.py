"""
brute_force_v3_search.py  --  Optimizing Rion Gradient Discounting

Benchmarks 10 different mathematical formulations of the Concept-Discounted
Gradients paradigm (Variant 3) to locate the absolute best training equation.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN
from cycles.brute_force_episodic import HybridModel, run_variant2

N_CHARS = 20000
VAL_FRAC = 0.1

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)


def train_discounted_formulation(formulation_id, K_store, V_store, epochs=10, lr=0.01, bs=256):
    net = SeqRNN(K_LEN * V, 6, V, seed=42)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    Vv = {kk: np.zeros_like(getattr(net, kk)) for kk in keys}
    
    nn = len(Xtr)
    order = np.arange(nn)
    t = 0
    sigma = 0.6
    
    # For frequency counting (Formulation 10)
    concept_frequencies = np.zeros(len(K_store)) if len(K_store) > 0 else []
    
    for epoch in range(epochs):
        np.random.shuffle(order)
        pos = 0
        while pos + bs <= nn:
            b = order[pos:pos + bs]
            pos += bs
            nb = len(b)
            t += 1
            
            Yoh = np.zeros((nb, V))
            Yoh[np.arange(nb), Ytr[b]] = 1
            
            p = net.forward(Xtr[b])
            H_final = net.H[-1]
            
            discount = np.ones(nb)
            matched_indices = []
            
            if len(K_store) > 0:
                for i in range(nb):
                    hi = H_final[i]
                    dists = np.linalg.norm(K_store - hi, axis=1)
                    j = dists.argmin()
                    dist_min = dists[j]
                    w_i = np.exp(-(dist_min**2) / (2 * (sigma**2)))
                    matched_indices.append(j)
                    
                    # 1. Linear Discounting
                    if formulation_id == 1:
                        discount[i] = 1.0 - w_i
                    # 2. Quadratic Discounting
                    elif formulation_id == 2:
                        discount[i] = 1.0 - w_i**2
                    # 3. Hard-Threshold Gating
                    elif formulation_id == 3:
                        discount[i] = 0.0 if w_i > 0.5 else 1.0
                    # 4. Exponential Discounting
                    elif formulation_id == 4:
                        discount[i] = np.exp(-5.0 * w_i)
                    # 5. Sigmoidal Gating
                    elif formulation_id == 5:
                        discount[i] = 1.0 - 1.0 / (1.0 + np.exp(-10.0 * (w_i - 0.5)))
                    # 6. Distance-Weighted Scaling
                    elif formulation_id == 6:
                        discount[i] = min(1.0, dist_min / 1.2)
                    # 7. Output-Only Discounting
                    elif formulation_id == 7:
                        discount[i] = 1.0 - w_i
                    # 8. Transition-Only Discounting
                    elif formulation_id == 8:
                        discount[i] = 1.0 - w_i
                    # 9. Decaying Discount Rate
                    elif formulation_id == 9:
                        discount[i] = 1.0 - (1.0 - epoch / epochs) * w_i
                    # 10. Frequency-Weighted Discounting
                    elif formulation_id == 10:
                        discount[i] = 1.0 - w_i * (np.log(1.0 + concept_frequencies[j]) / np.log(1.0 + t))
            
            # Record frequencies
            for j in matched_indices:
                if len(concept_frequencies) > 0:
                    concept_frequencies[j] += 1
                    
            dlog = (p - Yoh) / nb
            
            # Handle gradients
            if formulation_id == 7:
                # Output only: discount output layers, keep full transitions
                dlog_discounted = dlog * discount[:, None]
                gWhy = H_final.T @ dlog_discounted
                gby = dlog_discounted.sum(0)
                dH = dlog @ net.Why.T
            elif formulation_id == 8:
                # Transition only: keep full outputs, discount transitions
                gWhy = H_final.T @ dlog
                gby = dlog.sum(0)
                dH = (dlog @ net.Why.T) * discount[:, None]
            else:
                # General discounting on both layers
                dlog_discounted = dlog * discount[:, None]
                gWhy = H_final.T @ dlog_discounted
                gby = dlog_discounted.sum(0)
                dH = dlog_discounted @ net.Why.T
                
            # BPTT
            gWxh = np.zeros_like(net.Wxh)
            gWhh = np.zeros_like(net.Whh)
            gbh = np.zeros_like(net.bh)
            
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
    return model


if __name__ == "__main__":
    print("=== Brute-Forcing Cycle 14: 10 Discounting Formulations ===")
    
    # 1. Pre-compute reference store using H=6 base core
    print("Training base core RNN (H=6)...")
    net_base = SeqRNN(K_LEN * V, 6, V, seed=42)
    net_base.train(Xtr, Ytr, epochs=12, lr=0.01, batch_size=256, seed=42)
    base_loss = net_base.loss(Xva, Yva)
    print("Base Core RNN validation loss: %.4f" % base_loss)
    
    ref_model, M_ref = run_variant2(net_base, lambda_mdl=0.4, k_clusters=24)
    K_store = ref_model.K_store
    V_store = ref_model.V_store
    
    formulations = {
        1: "Linear Discounting",
        2: "Quadratic Discounting",
        3: "Hard-Threshold Gating",
        4: "Exponential Discounting",
        5: "Sigmoidal Gating",
        6: "Distance-Weighted Scaling",
        7: "Output-Only Discounting",
        8: "Transition-Only Discounting",
        9: "Decaying Discount Rate",
        10: "Frequency-Weighted Discount"
    }
    
    results = {}
    for fid, name in formulations.items():
        print(f"\nTraining Formulation {fid}: {name}...")
        model = train_discounted_formulation(fid, K_store, V_store, epochs=10)
        val_l = model.loss(Xva, Yva)
        results[name] = val_l
        print(f"-> Validation Loss: {val_l:.4f}")
        
    print("\n" + "=" * 60)
    print(f"Cycle 14 Leaderboard (Base Core Loss: {base_loss:.4f}):")
    print("Rank\tFormulation\t\t\tVal Loss\tPerplexity")
    ranked = sorted(results.items(), key=lambda x: x[1])
    for rank, (name, val) in enumerate(ranked):
        print("%d\t%-30s\t%.4f\t\t%.2f" % (rank + 1, name, val, np.exp(val)))
    print("=" * 60)
    
    # Generate bar chart
    import matplotlib.pyplot as plt
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(10, 5))
    plt.rcParams['figure.facecolor'] = '#1a1a1e'
    plt.rcParams['axes.facecolor'] = '#232329'
    plt.rcParams['axes.edgecolor'] = '#3c3c43'
    plt.rcParams['axes.labelcolor'] = '#e3e3e6'
    plt.rcParams['xtick.color'] = '#a1a1a8'
    plt.rcParams['ytick.color'] = '#a1a1a8'
    plt.rcParams['text.color'] = '#e3e3e6'
    
    names = [r[0] for r in ranked]
    losses = [r[1] for r in ranked]
    
    plt.axhline(y=base_loss, color='#ef5350', linestyle='--', linewidth=1.5, label=f'Base RNN Core ({base_loss:.4f})')
    
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(names)))
    bars = plt.bar(names, losses, color=colors, width=0.45)
    
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.title('Cycle 14: Comparison of 10 Discounting Formulations', fontsize=12, fontweight='bold', pad=15)
    plt.xticks(rotation=20, ha='right')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.4f}", ha='center', va='bottom', color='#e3e3e6', fontsize=9)
        
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    plot_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "brute_force_v3_search.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"\nSaved comparison chart to: {plot_path}")
