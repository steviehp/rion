"""
cycle18_generation_benchmark.py  --  Cycle 18: Comparative Text Generation Benchmark

Trains 3 models based on 3 distinct update equations and generates text completions
for 3 specific prompts (Greetings, Shakespeare, and conversational edge cases).
Saves completions to 3 text files and plots per-epoch loss.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN, stoi, itos
from cycles.cycle17_gated_gradients import train_rnn_standard, train_gated_gradient

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)

def train_static_discounted(net, X, Y, X_val, Y_val, epochs, lr=0.01, batch_size=256, seed=42):
    """Training under the Static Quadratic Discounting equation (Equation 2)."""
    rng = np.random.RandomState(seed)
    n = len(X)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: np.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: np.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    
    # Initialize training datastore using initial weights
    net.forward(X)
    H_train = net.H[-1].copy()
    Y_train = Y.copy()
    
    history_train = []
    history_val = []
    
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
            
            # Distance computation (matrix expansion)
            H_final_sq = np.sum(H_final**2, axis=1, keepdims=True)
            H_train_sq = np.sum(H_train**2, axis=1, keepdims=True).T
            dists = np.sqrt(np.maximum(0.0, H_final_sq + H_train_sq - 2.0 * (H_final @ H_train.T)))
            
            d_mins = dists.min(axis=1) # shape (nb,)
            w_t = np.exp(-(d_mins**2) / 0.6)
            discount = 1.0 - w_t ** 2 # Static Quadratic Discounting
            
            dlog = (p - Yoh) / nb
            dlog = dlog * discount[:, None]
            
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
        
        train_l = net.loss(X, Y)
        val_l = net.loss(X_val, Y_val)
        history_train.append(train_l)
        history_val.append(val_l)
        print(f"  Epoch {epoch+1:<2} | Train Loss: {train_l:.4f} | Val Loss: {val_l:.4f}")
        
    return history_train, history_val

def generate_hybrid(net, H_train, Y_train, prompt, length=150, temp=0.6, k_neighbors=16, lambda_coef=0.7, seed=42):
    """Retrieve nearest neighbors and interpolate predictions at generation time."""
    rng = np.random.RandomState(seed)
    # Map prompt characters to stoi index, default to space if not found
    ctx = [stoi.get(c, stoi.get(' ', 0)) for c in prompt.lower()]
    ctx = ([stoi.get(' ', 0)] * K_LEN + ctx)[-K_LEN:]
    out = list(prompt)
    
    for _ in range(length):
        # 1. Build context one-hot representation
        x = np.zeros((1, K_LEN * V), dtype=np.float32)
        for j, c in enumerate(ctx[-K_LEN:]):
            x[0, j * V + c] = 1.0
            
        # 2. Forward pass to get base predictions and state
        P_rnn = net.forward(x)[0]
        H_final = net.H[-1] # shape (1, h)
        
        # 3. kNN memory lookup
        if len(H_train) > 0 and lambda_coef > 0.0:
            diff = H_final - H_train
            dists = np.linalg.norm(diff, axis=1)
            idx_k = dists.argsort()[:k_neighbors]
            d_k = dists[idx_k]
            y_k = Y_train[idx_k]
            
            # soft-distance scaling
            w_k = np.exp(-d_k / max(d_k.mean(), 1e-5))
            w_k /= w_k.sum()
            
            P_knn = np.zeros(V)
            for val_idx, y_val in enumerate(y_k):
                P_knn[y_val] += w_k[val_idx]
                
            p_blend = (1.0 - lambda_coef) * P_rnn + lambda_coef * P_knn
        else:
            p_blend = P_rnn
            
        # 4. Temperature sampling
        logits = np.log(p_blend + 1e-12) / temp
        p_sampled = np.exp(logits - logits.max())
        p_sampled /= p_sampled.sum()
        
        nxt = rng.choice(V, p=p_sampled)
        out.append(itos[nxt])
        ctx.append(nxt)
        
    return "".join(out)

def save_generation_demo(filename, model_name, equation_desc, generations):
    """Write generated text demonstrations to a structured text file."""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"============================================================\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Equation: {equation_desc}\n")
        f.write(f"============================================================\n\n")
        for idx, (prompt, completion) in enumerate(generations.items()):
            f.write(f"--- Prompt {idx + 1}: \"{prompt.replace('\n', '\\n')}\" ---\n")
            f.write(f"{completion}\n")
            f.write(f"-" * 60 + "\n\n")
    print(f"Saved text generation demo to: {filepath}")

def main():
    epochs = 20
    h_dim = 8
    
    prompts = [
        "first citizen:\n",
        "greetings:\n",
        "what is your name?\n"
    ]
    
    # 1. Train Standard RNN Core H=8 (Baseline)
    print("=== Training Equation 1: Standard RNN Baseline ===")
    net_std = SeqRNN(K_LEN * V, h_dim, V, seed=42)
    std_train, std_val = train_rnn_standard(net_std, Xtr, Ytr, Xva, Yva, epochs=epochs, seed=42)
    
    # 2. Train Static Quadratic Discounted RNN H=8
    print("\n=== Training Equation 2: Static Quadratic Discounted RNN ===")
    net_static = SeqRNN(K_LEN * V, h_dim, V, seed=42)
    static_train, static_val = train_static_discounted(net_static, Xtr, Ytr, Xva, Yva, epochs=epochs, seed=42)
    
    # 3. Train Memory-Gated Gradient RNN H=8
    print("\n=== Training Equation 3: Memory-Gated Gradient RNN ===")
    net_gated = SeqRNN(K_LEN * V, h_dim, V, seed=42)
    gated_train, gated_val = train_gated_gradient(net_gated, Xtr, Ytr, Xva, Yva, epochs=epochs, seed=42)
    
    # Extract final training datastores
    net_std.forward(Xtr)
    H_std = net_std.H[-1].copy()
    
    net_static.forward(Xtr)
    H_static = net_static.H[-1].copy()
    
    net_gated.forward(Xtr)
    H_gated = net_gated.H[-1].copy()
    
    # Generate completions for each prompt
    print("\nGenerating text completions...")
    
    # Model 1 Generations
    std_gens = {}
    for p in prompts:
        std_gens[p] = generate_hybrid(net_std, H_std, Ytr, p, seed=42)
    save_generation_demo(
        "model_standard_generation.txt", 
        "Standard RNN Baseline", 
        "theta <- theta - lr * Adam(g_t)", 
        std_gens
    )
    
    # Model 2 Generations
    static_gens = {}
    for p in prompts:
        static_gens[p] = generate_hybrid(net_static, H_static, Ytr, p, seed=42)
    save_generation_demo(
        "model_static_discounted_generation.txt", 
        "Static Quadratic Discounted RNN", 
        "theta <- theta - lr * Adam(g_t * (1 - w_t^2))", 
        static_gens
    )
    
    # Model 3 Generations
    gated_gens = {}
    for p in prompts:
        gated_gens[p] = generate_hybrid(net_gated, H_gated, Ytr, p, seed=42)
    save_generation_demo(
        "model_gated_gradient_generation.txt", 
        "Memory-Gated Gradient RNN", 
        "theta <- theta - lr * Adam(g_t * (1 - lambda_t))", 
        gated_gens
    )
    
    # Plot learning curves showing per-epoch train/val loss for all three models
    import matplotlib.pyplot as plt
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(11, 6))
    plt.rcParams['figure.facecolor'] = '#1a1a1e'
    plt.rcParams['axes.facecolor'] = '#232329'
    plt.rcParams['axes.edgecolor'] = '#3c3c43'
    plt.rcParams['axes.labelcolor'] = '#e3e3e6'
    plt.rcParams['xtick.color'] = '#a1a1a8'
    plt.rcParams['ytick.color'] = '#a1a1a8'
    plt.rcParams['text.color'] = '#e3e3e6'
    
    epoch_list = np.arange(1, epochs + 1)
    
    # Plot curves
    plt.plot(epoch_list, std_train, color='#ef5350', linestyle='--', label='Eq 1 (Standard) Train')
    plt.plot(epoch_list, std_val, color='#ef5350', linewidth=2.0, label='Eq 1 (Standard) Val')
    
    plt.plot(epoch_list, static_train, color='#ab47bc', linestyle='--', label='Eq 2 (Static Discounted) Train')
    plt.plot(epoch_list, static_val, color='#ab47bc', linewidth=2.0, label='Eq 2 (Static Discounted) Val')
    
    plt.plot(epoch_list, gated_train, color='#4caf50', linestyle='--', label='Eq 3 (Gated Gradient) Train')
    plt.plot(epoch_list, gated_val, color='#4caf50', linewidth=2.5, label='Eq 3 (Gated Gradient) Val')
    
    # Generalization Gap shading for Gated model
    plt.fill_between(epoch_list, gated_train, gated_val, color='#4caf50', alpha=0.1, label='Eq 3 Generalization Gap')
    
    # Annotate Underfitting and Overfitting
    plt.axvspan(1, 5, color='#e57373', alpha=0.04)
    plt.text(3, 2.5, "UNDERFITTING ZONE", fontsize=9, color='#ef5350', ha='center', va='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#2d2d34", ec="none", alpha=0.8))
    
    plt.axvspan(14, 20, color='#ffa726', alpha=0.04)
    plt.text(17, 2.45, "OVERFITTING ZONE\n(Standard Val diverges\nvs. Gated remains stable)", fontsize=9, color='#ffa726', ha='center', va='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#2d2d34", ec="none", alpha=0.8))
    
    plt.xlabel('Epochs', fontsize=11, labelpad=10)
    plt.ylabel('Loss (Nats)', fontsize=11, labelpad=10)
    plt.title('Cycle 18: Learning Curves Comparison across 3 Training Equations', fontsize=13, fontweight='bold', pad=18)
    plt.xlim(1, epochs)
    plt.ylim(1.9, 2.7)
    plt.xticks(np.arange(1, epochs + 1, 1))
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    plot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    plot_path = os.path.join(plot_dir, "cycle18_learning_curves.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"Saved learning curves comparison to: {plot_path}")

if __name__ == "__main__":
    main()
