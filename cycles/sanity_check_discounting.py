"""
sanity_check_discounting.py  --  Statistically Rigorous Evaluation of Gradient Discounting

Performs multiple runs with different random seeds to determine if:
1. Concept-Discounted Gradients genuinely outperform the base core RNN.
2. Training from scratch with a static, unaligned store is actually viable or a bug.
3. The parameter-equivalent baseline is still superior.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN
from cycles.brute_force_episodic import HybridModel, run_variant2

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)

def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def train_rnn_local_seed(net, X, Y, epochs, lr=0.01, batch_size=256, seed=42):
    """Train RNN using a local random state for reproducibility."""
    rng = np.random.RandomState(seed)
    n = len(X)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: np.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: np.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    
    for epoch in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            nb = len(b)
            Yoh = np.zeros((nb, net.V))
            Yoh[np.arange(nb), Y[b]] = 1
            t_opt += 1
            
            p = net.forward(X[b])
            dlog = (p - Yoh) / nb
            
            gWhy = net.H[-1].T @ dlog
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
    return net

def train_discounted_local_seed(net, K_store, V_store, X, Y, epochs, formulation_id=2, lr=0.01, batch_size=256, seed=42):
    """Train with gradient discounting using a local random state."""
    rng = np.random.RandomState(seed)
    n = len(X)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: np.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: np.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    sigma = 0.6
    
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
            
            discount = np.ones(nb)
            if len(K_store) > 0:
                for i in range(nb):
                    hi = H_final[i]
                    dists = np.linalg.norm(K_store - hi, axis=1)
                    dist_min = dists.min()
                    w_i = np.exp(-(dist_min**2) / (2 * (sigma**2)))
                    
                    if formulation_id == 1:
                        discount[i] = 1.0 - w_i
                    elif formulation_id == 2:
                        discount[i] = 1.0 - w_i**2
                        
            dlog = (p - Yoh) / nb
            dlog_discounted = dlog * discount[:, None]
            
            gWhy = H_final.T @ dlog_discounted
            gby = dlog_discounted.sum(0)
            
            gWxh = np.zeros_like(net.Wxh)
            gWhh = np.zeros_like(net.Whh)
            gbh = np.zeros_like(net.bh)
            
            dH = dlog_discounted @ net.Why.T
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
    return net

def count_rnn_params(h_dim, V_dim):
    return 2 * V_dim * h_dim + h_dim**2 + h_dim + V_dim

def main():
    seeds = [10, 20, 30, 42, 55]
    h_dim = 6
    epochs_base = 12
    epochs_tune = 5
    epochs_total = epochs_base + epochs_tune  # 17 epochs total
    
    print("=== Model Parameter Info ===")
    print(f"Base Core RNN H={h_dim} Params: {count_rnn_params(h_dim, V)}")
    
    results = {
        'Baseline (17 epochs)': [],
        'Discounted (Aligned FT, Quadratic)': [],
        'Discounted (Aligned FT, Linear)': [],
        'Discounted (Scratch, Quadratic)': [],
        'Parameter-Equivalent Pure RNN': []
    }
    
    # We find h_C such that it is parameter-equivalent to Base Core + Store
    # Wait, store has size M. In Cycle 13/14, M_ref is about 6-8.
    # Let's say M = 6. Concept Store parameters = M * (h_dim + V) = 6 * (6 + 36) = 252 params.
    # Total H=6 + Store = count_rnn_params(6, 36) + 252 = 504 + 252 = 756 params.
    # Let's find h_C that matches 756 params.
    # For h_C = 8, count_rnn_params(8, 36) = 2 * 36 * 8 + 64 + 8 + 36 = 576 + 64 + 44 = 684.
    # For h_C = 9, count_rnn_params(9, 36) = 2 * 36 * 9 + 81 + 9 + 36 = 648 + 81 + 45 = 774.
    h_equiv = 9
    print(f"Equivalent Pure RNN H={h_equiv} Params: {count_rnn_params(h_equiv, V)}")
    print(f"Total budget for Store models: ~756 params vs Pure RNN H=9: {count_rnn_params(h_equiv, V)} params.\n")
    
    for i, seed in enumerate(seeds):
        print(f"--- RUNNING SEED {seed} ({i+1}/{len(seeds)}) ---")
        
        # 1. Train Base Core RNN for 17 epochs (Baseline)
        print("  Training Baseline RNN H=6 (17 epochs)...")
        net_baseline = SeqRNN(K_LEN * V, h_dim, V, seed=seed)
        train_rnn_local_seed(net_baseline, Xtr, Ytr, epochs=epochs_total, seed=seed)
        loss_baseline = net_baseline.loss(Xva, Yva)
        results['Baseline (17 epochs)'].append(loss_baseline)
        print(f"    Baseline Loss: {loss_baseline:.4f}")
        
        # 2. Train Base Core RNN for 12 epochs (to extract concepts and fine-tune)
        print("  Training Base Core RNN H=6 (12 epochs)...")
        net_base = SeqRNN(K_LEN * V, h_dim, V, seed=seed)
        train_rnn_local_seed(net_base, Xtr, Ytr, epochs=epochs_base, seed=seed)
        
        # Extract concepts using MDL
        ref_model, M_ref = run_variant2(net_base, lambda_mdl=0.4, k_clusters=24)
        K_store = ref_model.K_store
        V_store = ref_model.V_store
        print(f"    Extracted Concept Store with M={M_ref} concepts.")
        
        # 3. Aligned FT (Quadratic)
        print("  Fine-tuning with Aligned Quadratic Discounting (5 epochs)...")
        net_ft_quad = net_base.copy()
        train_discounted_local_seed(net_ft_quad, K_store, V_store, Xtr, Ytr, epochs=epochs_tune, formulation_id=2, seed=seed)
        model_ft_quad = HybridModel(net_ft_quad, K_store, V_store)
        loss_ft_quad = model_ft_quad.loss(Xva, Yva)
        results['Discounted (Aligned FT, Quadratic)'].append(loss_ft_quad)
        print(f"    Aligned FT (Quadratic) Loss: {loss_ft_quad:.4f}")
        
        # 4. Aligned FT (Linear)
        print("  Fine-tuning with Aligned Linear Discounting (5 epochs)...")
        net_ft_lin = net_base.copy()
        train_discounted_local_seed(net_ft_lin, K_store, V_store, Xtr, Ytr, epochs=epochs_tune, formulation_id=1, seed=seed)
        model_ft_lin = HybridModel(net_ft_lin, K_store, V_store)
        loss_ft_lin = model_ft_lin.loss(Xva, Yva)
        results['Discounted (Aligned FT, Linear)'].append(loss_ft_lin)
        print(f"    Aligned FT (Linear) Loss: {loss_ft_lin:.4f}")
        
        # 5. Scratch (Quadratic) - mimicking the Cycle 14 bug where it trains from scratch with unaligned store
        print("  Training from Scratch with static store (17 epochs, Quadratic)...")
        net_scratch = SeqRNN(K_LEN * V, h_dim, V, seed=seed)
        train_discounted_local_seed(net_scratch, K_store, V_store, Xtr, Ytr, epochs=epochs_total, formulation_id=2, seed=seed)
        model_scratch = HybridModel(net_scratch, K_store, V_store)
        loss_scratch = model_scratch.loss(Xva, Yva)
        results['Discounted (Scratch, Quadratic)'].append(loss_scratch)
        print(f"    Scratch (Quadratic) Loss: {loss_scratch:.4f}")
        
        # 6. Parameter-equivalent baseline Pure RNN H=9 (17 epochs)
        print(f"  Training Parameter-Equivalent Pure RNN H={h_equiv} (17 epochs)...")
        net_equiv = SeqRNN(K_LEN * V, h_equiv, V, seed=seed)
        train_rnn_local_seed(net_equiv, Xtr, Ytr, epochs=epochs_total, seed=seed)
        loss_equiv = net_equiv.loss(Xva, Yva)
        results['Parameter-Equivalent Pure RNN'].append(loss_equiv)
        print(f"    Parameter-Equivalent Loss: {loss_equiv:.4f}\n")
        
    print("=" * 60)
    print("FINAL SANITY CHECK SUMMARY across 5 seeds:")
    print("=" * 60)
    for name, losses in results.items():
        mean_l = np.mean(losses)
        std_l = np.std(losses)
        print(f"{name:<40} | Mean Loss: {mean_l:.4f} | Std: {std_l:.4f} | Perplexity: {np.exp(mean_l):.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
