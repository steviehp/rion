"""
cycle21_ideal_model.py  --  Cycle 21: The Ideal Model Scaling Experiment

Trains a scaled-up Rion model (H=32, K=24) on a 50,000 character Shakespeare dataset,
evaluates validation performance, saves completions, and plots learning curves.
Accelerated using CuPy on NVIDIA Blackwell GPU (device 1).
"""

import os
import sys

# Dynamic DLL path resolution to load PyTorch's packaged CUDA runtime DLLs (like curand64_10.dll)
torch_lib = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "torch", "lib")
if os.path.exists(torch_lib):
    os.environ["PATH"] = torch_lib + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(torch_lib)

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.seq_rnn import SeqRNN
from cycles.cycle6_realtext import _load_text, VAL_FRAC
from cycles.cycle18_generation_benchmark import save_generation_demo
from cycles.cycle15_param_efficiency import evaluate_knn_lm

N_CHARS = 30000
K_LEN = 24

# Setup CuPy with Blackwell GPU selection and fallback to NumPy
try:
    import cupy as cp
    num_devices = cp.cuda.runtime.getDeviceCount()
    dev_id = 1 if num_devices > 1 else 0
    cp.cuda.Device(dev_id).use()
    xp = cp
    device_name = cp.cuda.runtime.getDeviceProperties(dev_id)['name'].decode()
    print(f"Using CuPy on device {dev_id}: {device_name}")
except Exception as e:
    xp = np
    print(f"CuPy initialization failed ({e}), falling back to NumPy on CPU")

# Load scaled-up text dataset
text = _load_text().lower()[:N_CHARS]
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
codes = np.array([stoi[c] for c in text], dtype=np.int64)

def build_scaled_dataset():
    n = len(codes) - K_LEN
    X = np.zeros((n, K_LEN * V), dtype=np.float32)
    Y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        rows = np.arange(K_LEN)
        X[i, rows * V + codes[i:i + K_LEN]] = 1.0
        Y[i] = codes[i + K_LEN]
        
    rng = np.random.RandomState(42)
    idx = rng.permutation(n)
    n_val = int(n * VAL_FRAC)
    va, tr = idx[:n_val], idx[n_val:]
    return X[tr], Y[tr], X[va], Y[va]

# Standard training loop with xp support
def train_rnn_standard_xp(net, X, Y, X_val, Y_val, epochs, lr=0.01, batch_size=256, seed=42):
    xp_lib = net.xp
    rng = xp_lib.random.RandomState(seed)
    n = len(X)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: xp_lib.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: xp_lib.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    
    history_train = []
    history_val = []
    
    for epoch in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            nb = len(b)
            Yoh = xp_lib.zeros((nb, net.V))
            Yoh[xp_lib.arange(nb), Y[b]] = 1
            t_opt += 1
            
            p = net.forward(X[b])
            dlog = (p - Yoh) / nb
            
            gWhy = net.H[-1].T @ dlog
            gby = dlog.sum(0)
            
            gWxh = xp_lib.zeros_like(net.Wxh)
            gWhh = xp_lib.zeros_like(net.Whh)
            gbh = xp_lib.zeros_like(net.bh)
            
            dH = dlog @ net.Why.T
            for t in reversed(range(net.K)):
                Ht = net.H[t]
                Ht_prev = net.H[t-1] if t > 0 else xp_lib.zeros((nb, net.h))
                dAt = dH * (1 - Ht ** 2)
                
                gbh += dAt.sum(0)
                gWhh += Ht_prev.T @ dAt
                xp_lib.add.at(gWxh, net.C[:, t], dAt)
                
                dH = dAt @ net.Whh.T
                
            g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
            for k in keys:
                g[k] = xp_lib.clip(g[k], -5.0, 5.0)
                M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                mh = M[k] / (1 - bb1 ** t_opt)
                vh = Vv[k] / (1 - bb2 ** t_opt)
                setattr(net, k, getattr(net, k) - lr * mh / (xp_lib.sqrt(vh) + eps))
                
        train_l = net.loss(X, Y)
        val_l = net.loss(X_val, Y_val)
        history_train.append(float(train_l))
        history_val.append(float(val_l))
        print(f"  Epoch {epoch+1:<2} | Train Loss: {float(train_l):.4f} | Val Loss: {float(val_l):.4f}")
        
    return history_train, history_val

# Memory-Gated Gradient training loop with xp support
def train_gated_gradient_scaled(net, X, Y, X_val, Y_val, epochs, lr=0.01, batch_size=256, seed=42):
    xp_lib = net.xp
    rng = xp_lib.random.RandomState(seed)
    n = len(X)
    keys = ['Wxh', 'Whh', 'bh', 'Why', 'by']
    bb1, bb2, eps = 0.9, 0.999, 1e-8
    M = {k: xp_lib.zeros_like(getattr(net, k)) for k in keys}
    Vv = {k: xp_lib.zeros_like(getattr(net, k)) for k in keys}
    t_opt = 0
    
    # Initialize training datastore
    net.forward(X)
    H_train = net.H[-1].copy()
    
    history_train = []
    history_val = []
    
    max_entropy = xp_lib.log(net.V)
    
    for epoch in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            nb = len(b)
            Yoh = xp_lib.zeros((nb, net.V))
            Yoh[xp_lib.arange(nb), Y[b]] = 1
            t_opt += 1
            
            p = net.forward(X[b])
            H_final = net.H[-1]
            
            # Batch-wise distance calculation to training datastore
            H_final_sq = xp_lib.sum(H_final**2, axis=1, keepdims=True)
            H_train_sq = xp_lib.sum(H_train**2, axis=1, keepdims=True).T
            dists = xp_lib.sqrt(xp_lib.maximum(0.0, H_final_sq + H_train_sq - 2.0 * (H_final @ H_train.T)))
            
            d_mins = dists.min(axis=1)
            ents = -xp_lib.sum(p * xp_lib.log(p + 1e-12), axis=1)
            ent_norms = ents / max_entropy
            lam_i = 0.85 * xp_lib.exp(-(d_mins**2) / 0.6) * ent_norms
            discount = 1.0 - lam_i
            
            dlog = (p - Yoh) / nb
            dlog = dlog * discount[:, None]
            
            gWhy = H_final.T @ dlog
            gby = dlog.sum(0)
            
            gWxh = xp_lib.zeros_like(net.Wxh)
            gWhh = xp_lib.zeros_like(net.Whh)
            gbh = xp_lib.zeros_like(net.bh)
            
            dH = dlog @ net.Why.T
            for t in reversed(range(net.K)):
                Ht = net.H[t]
                Ht_prev = net.H[t-1] if t > 0 else xp_lib.zeros((nb, net.h))
                dAt = dH * (1 - Ht ** 2)
                
                gbh += dAt.sum(0)
                gWhh += Ht_prev.T @ dAt
                xp_lib.add.at(gWxh, net.C[:, t], dAt)
                
                dH = dAt @ net.Whh.T
                
            g = {'Wxh': gWxh, 'Whh': gWhh, 'bh': gbh, 'Why': gWhy, 'by': gby}
            for k in keys:
                g[k] = xp_lib.clip(g[k], -5.0, 5.0)
                M[k] = bb1 * M[k] + (1 - bb1) * g[k]
                Vv[k] = bb2 * Vv[k] + (1 - bb2) * g[k] ** 2
                mh = M[k] / (1 - bb1 ** t_opt)
                vh = Vv[k] / (1 - bb2 ** t_opt)
                setattr(net, k, getattr(net, k) - lr * mh / (xp_lib.sqrt(vh) + eps))
                
        # Re-build training datastore at the end of epoch
        net.forward(X)
        H_train = net.H[-1].copy()
        
        train_l = net.loss(X, Y)
        val_l = net.loss(X_val, Y_val)
        history_train.append(float(train_l))
        history_val.append(float(val_l))
        print(f"  Epoch {epoch+1:<2} | Train Loss: {float(train_l):.4f} | Val Loss: {float(val_l):.4f}")
        
    return history_train, history_val

# Helper to transfer trained CuPy weights back to a standard NumPy model on CPU
def to_cpu(net_gpu):
    if xp == np:
        return net_gpu
    net_cpu = SeqRNN(net_gpu.D, net_gpu.h, net_gpu.V, seed=42, xp=np)
    net_cpu.Wxh = net_gpu.Wxh.get()
    net_cpu.Whh = net_gpu.Whh.get()
    net_cpu.bh = net_gpu.bh.get()
    net_cpu.Why = net_gpu.Why.get()
    net_cpu.by = net_gpu.by.get()
    return net_cpu

# Self-contained hybrid generation function that references local stoi/itos and net dimensions
def generate_hybrid_ideal(net, H_train, Y_train, prompt, length=150, temp=0.6, k_neighbors=16, lambda_coef=0.7, seed=42):
    rng = np.random.RandomState(seed)
    ctx = [stoi.get(c, stoi.get(' ', 0)) for c in prompt.lower()]
    ctx = ([stoi.get(' ', 0)] * net.K + ctx)[-net.K:]
    out = list(prompt)
    
    for _ in range(length):
        x = np.zeros((1, net.K * net.V), dtype=np.float32)
        for j, c in enumerate(ctx[-net.K:]):
            x[0, j * net.V + c] = 1.0
            
        P_rnn = net.forward(x)[0]
        H_final = net.H[-1]
        
        if len(H_train) > 0 and lambda_coef > 0.0:
            diff = H_final - H_train
            dists = np.linalg.norm(diff, axis=1)
            idx_k = dists.argsort()[:k_neighbors]
            d_k = dists[idx_k]
            y_k = Y_train[idx_k]
            
            w_k = np.exp(-d_k / max(d_k.mean(), 1e-5))
            w_k /= w_k.sum()
            
            P_knn = np.zeros(net.V)
            for val_idx, y_val in enumerate(y_k):
                P_knn[y_val] += w_k[val_idx]
                
            p_blend = (1.0 - lambda_coef) * P_rnn + lambda_coef * P_knn
        else:
            p_blend = P_rnn
            
        logits = np.log(p_blend + 1e-12) / temp
        p_sampled = np.exp(logits - logits.max())
        p_sampled /= p_sampled.sum()
        
        nxt = rng.choice(net.V, p=p_sampled)
        out.append(itos[nxt])
        ctx.append(nxt)
        
    return "".join(out)

def main():
    Xtr, Ytr, Xva, Yva = build_scaled_dataset()
    epochs = 50
    h_dim = 32
    
    prompts = [
        "first citizen:\n",
        "greetings:\n",
        "what is your name?\n"
    ]
    
    # Copy dataset to GPU (xp) if using CuPy
    Xtr_xp = xp.array(Xtr)
    Ytr_xp = xp.array(Ytr)
    Xva_xp = xp.array(Xva)
    Yva_xp = xp.array(Yva)
    
    # 1. Train Standard RNN Core H=32 (Baseline)
    print("=== Training Model A: Standard RNN Baseline (H=32, 50 Epochs) ===")
    net_std = SeqRNN(K_LEN * V, h_dim, V, seed=42, xp=xp)
    std_train, std_val = train_rnn_standard_xp(net_std, Xtr_xp, Ytr_xp, Xva_xp, Yva_xp, epochs=epochs, seed=42)
    
    # 2. Train Memory-Gated Gradient RNN H=32 (Ideal Model)
    print("\n=== Training Model B: Memory-Gated Gradient RNN (H=32, 50 Epochs) ===")
    net_gated = SeqRNN(K_LEN * V, h_dim, V, seed=42, xp=xp)
    gated_train, gated_val = train_gated_gradient_scaled(net_gated, Xtr_xp, Ytr_xp, Xva_xp, Yva_xp, epochs=epochs, seed=42)
    
    # Port trained models to CPU for standard evaluation and generation
    print("\nTransferring models to CPU for final evaluation...")
    net_std_cpu = to_cpu(net_std)
    net_gated_cpu = to_cpu(net_gated)
    
    # Build final CPU datastores
    net_std_cpu.forward(Xtr)
    H_std = net_std_cpu.H[-1].copy()
    
    net_gated_cpu.forward(Xtr)
    H_gated = net_gated_cpu.H[-1].copy()
    
    # Evaluate validation loss under full hybrid lookup
    print("\nEvaluating hybrid validation loss with kNN-LM retrieval...")
    hybrid_val_std = evaluate_knn_lm(net_std_cpu, H_std, Ytr, Xva, Yva, k_neighbors=16, lambda_coef=0.7)
    hybrid_val_gated = evaluate_knn_lm(net_gated_cpu, H_gated, Ytr, Xva, Yva, k_neighbors=16, lambda_coef=0.7)
    
    print("\n" + "=" * 60)
    print("Final Model Comparison (H=32, K=24, N=30,000):")
    print("-" * 60)
    print(f"Model A (Standard RNN Core) Val Loss:     {std_val[-1]:.4f} (PPL: {np.exp(std_val[-1]):.2f})")
    print(f"Model A + kNN-LM (Hybrid) Val Loss:       {hybrid_val_std:.4f} (PPL: {np.exp(hybrid_val_std):.2f})")
    print(f"Model B (Gated-Gradient Core) Val Loss:   {gated_val[-1]:.4f} (PPL: {np.exp(gated_val[-1]):.2f})")
    print(f"Model B + kNN-LM (Hybrid Ideal) Val Loss: {hybrid_val_gated:.4f} (PPL: {np.exp(hybrid_val_gated):.2f})")
    print("=" * 60)
    
    # Generate completions for each prompt
    print("\nGenerating text completions...")
    
    # Model A (Standard Baseline) completions
    std_gens = {}
    for p in prompts:
        std_gens[p] = generate_hybrid_ideal(net_std_cpu, H_std, Ytr, p, seed=42)
    save_generation_demo(
        "model_standard_ideal_generation.txt",
        "Standard RNN Baseline (H=32, 50 Epochs)",
        "theta <- theta - lr * Adam(g_t)",
        std_gens
    )
    
    # Model B (Gated-Gradient Ideal) completions
    gated_gens = {}
    for p in prompts:
        gated_gens[p] = generate_hybrid_ideal(net_gated_cpu, H_gated, Ytr, p, seed=42)
    save_generation_demo(
        "model_gated_ideal_generation.txt",
        "Memory-Gated Gradient RNN (H=32, 50 Epochs)",
        "theta <- theta - lr * Adam(g_t * (1 - lambda_t))",
        gated_gens
    )
    
    # Plot learning curves comparison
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
    
    plt.plot(epoch_list, std_train, color='#ef5350', linestyle='--', label='Model A (Standard) Train')
    plt.plot(epoch_list, std_val, color='#ef5350', linewidth=2.0, label='Model A (Standard) Val')
    
    plt.plot(epoch_list, gated_train, color='#4caf50', linestyle='--', label='Model B (Gated) Train')
    plt.plot(epoch_list, gated_val, color='#4caf50', linewidth=2.5, label='Model B (Gated) Val')
    
    # Annotate underfitting and overfitting zones
    plt.axvspan(1, 10, color='#e57373', alpha=0.04)
    plt.text(5, 2.7, "UNDERFITTING ZONE", fontsize=9, color='#ef5350', ha='center', va='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#2d2d34", ec="none", alpha=0.8))
    
    plt.axvspan(35, 50, color='#ffa726', alpha=0.04)
    plt.text(42, 2.6, "OVERFITTING ZONE\n(Baseline starts flattish\nvs. Gated remains regularized)", fontsize=9, color='#ffa726', ha='center', va='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#2d2d34", ec="none", alpha=0.8))
    
    plt.xlabel('Epochs', fontsize=11, labelpad=10)
    plt.ylabel('Loss (Nats)', fontsize=11, labelpad=10)
    plt.title('Cycle 21: Ideal Model scaling (H=32, K=24) Learning Curves', fontsize=13, fontweight='bold', pad=18)
    plt.xlim(1, epochs)
    plt.ylim(1.8, 3.2)
    plt.xticks(np.arange(1, epochs + 1, 4))
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    plot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    plot_path = os.path.join(plot_dir, "cycle21_ideal_model.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"Saved learning curves comparison to: {plot_path}")

if __name__ == "__main__":
    main()
