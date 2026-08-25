"""
cycle19_long_term.py  --  Cycle 19: Long-Term Scaling Sweep (50 Epochs)

Trains the 3 models for 50 epochs and evaluates their long-term stability.
Saves text generation demos and plots per-epoch loss curves.
"""

import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import build_dataset, V, K_LEN, stoi, itos
from cycles.cycle17_gated_gradients import train_rnn_standard, train_gated_gradient
from cycles.cycle18_generation_benchmark import train_static_discounted, generate_hybrid, save_generation_demo

Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)

def main():
    epochs = 50
    h_dim = 8
    
    prompts = [
        "first citizen:\n",
        "greetings:\n",
        "what is your name?\n"
    ]
    
    # 1. Train Standard RNN Core H=8 (Baseline)
    print("=== Training Equation 1: Standard RNN Baseline (50 Epochs) ===")
    net_std = SeqRNN(K_LEN * V, h_dim, V, seed=42)
    std_train, std_val = train_rnn_standard(net_std, Xtr, Ytr, Xva, Yva, epochs=epochs, seed=42)
    
    # 2. Train Static Quadratic Discounted RNN H=8
    print("\n=== Training Equation 2: Static Quadratic Discounted RNN (50 Epochs) ===")
    net_static = SeqRNN(K_LEN * V, h_dim, V, seed=42)
    static_train, static_val = train_static_discounted(net_static, Xtr, Ytr, Xva, Yva, epochs=epochs, seed=42)
    
    # 3. Train Memory-Gated Gradient RNN H=8
    print("\n=== Training Equation 3: Memory-Gated Gradient RNN (50 Epochs) ===")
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
        "model_standard_generation_50ep.txt", 
        "Standard RNN Baseline (50 Epochs)", 
        "theta <- theta - lr * Adam(g_t)", 
        std_gens
    )
    
    # Model 2 Generations
    static_gens = {}
    for p in prompts:
        static_gens[p] = generate_hybrid(net_static, H_static, Ytr, p, seed=42)
    save_generation_demo(
        "model_static_discounted_generation_50ep.txt", 
        "Static Quadratic Discounted RNN (50 Epochs)", 
        "theta <- theta - lr * Adam(g_t * (1 - w_t^2))", 
        static_gens
    )
    
    # Model 3 Generations
    gated_gens = {}
    for p in prompts:
        gated_gens[p] = generate_hybrid(net_gated, H_gated, Ytr, p, seed=42)
    save_generation_demo(
        "model_gated_gradient_generation_50ep.txt", 
        "Memory-Gated Gradient RNN (50 Epochs)", 
        "theta <- theta - lr * Adam(g_t * (1 - lambda_t))", 
        gated_gens
    )
    
    # Plot learning curves comparison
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
    
    # Curves
    plt.plot(epoch_list, std_train, color='#ef5350', linestyle='--', label='Eq 1 (Standard) Train')
    plt.plot(epoch_list, std_val, color='#ef5350', linewidth=2.0, label='Eq 1 (Standard) Val')
    
    plt.plot(epoch_list, static_train, color='#ab47bc', linestyle='--', label='Eq 2 (Static Discounted) Train')
    plt.plot(epoch_list, static_val, color='#ab47bc', linewidth=2.0, label='Eq 2 (Static Discounted) Val')
    
    plt.plot(epoch_list, gated_train, color='#4caf50', linestyle='--', label='Eq 3 (Gated Gradient) Train')
    plt.plot(epoch_list, gated_val, color='#4caf50', linewidth=2.5, label='Eq 3 (Gated Gradient) Val')
    
    # Shaded Generalization Gap for Gated model
    plt.fill_between(epoch_list, gated_train, gated_val, color='#4caf50', alpha=0.1, label='Eq 3 Generalization Gap')
    
    # Annotate Underfitting and Overfitting
    plt.axvspan(1, 10, color='#e57373', alpha=0.04)
    plt.text(5, 2.55, "UNDERFITTING ZONE", fontsize=9, color='#ef5350', ha='center', va='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#2d2d34", ec="none", alpha=0.8))
    
    plt.axvspan(35, 50, color='#ffa726', alpha=0.04)
    plt.text(42, 2.45, "OVERFITTING ZONE\n(Standard Val diverges\nvs. Gated remains stable)", fontsize=9, color='#ffa726', ha='center', va='center', fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#2d2d34", ec="none", alpha=0.8))
    
    plt.xlabel('Epochs', fontsize=11, labelpad=10)
    plt.ylabel('Loss (Nats)', fontsize=11, labelpad=10)
    plt.title('Cycle 19: Long-Term Scaling Sweep (50 Epochs) Learning Curves', fontsize=13, fontweight='bold', pad=18)
    plt.xlim(1, epochs)
    plt.ylim(1.9, 2.7)
    plt.xticks(np.arange(1, epochs + 1, 4))
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    plot_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    plot_path = os.path.join(plot_dir, "cycle19_learning_curves.png")
    plt.savefig(plot_path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"Saved learning curves comparison to: {plot_path}")

if __name__ == "__main__":
    main()
