"""
plot_generator.py  --  Visualizer for Rion Training Metrics

Generates and saves three high-quality matplotlib charts:
1. context_sweep.png: Validation loss vs context window (MLP vs RNN).
2. pruning_degradation.png: Loss vs pruned neurons (Magnitude vs Ablation vs Random).
3. concept_store.png: Validation loss learning curves over epochs.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Resolve paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_rnn import SeqRNN
from cycles.cycle10_concept_store import SeqRNNWithStore, build_dataset, count_rnn_params, count_store_params, V, K_LEN

# Generate plots directory
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_premium_style():
    """Sets a sleek modern design style for matplotlib plots."""
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
    plt.rcParams['figure.facecolor'] = '#1a1a1e'
    plt.rcParams['axes.facecolor'] = '#232329'
    plt.rcParams['axes.edgecolor'] = '#3c3c43'
    plt.rcParams['axes.labelcolor'] = '#e3e3e6'
    plt.rcParams['xtick.color'] = '#a1a1a8'
    plt.rcParams['ytick.color'] = '#a1a1a8'
    plt.rcParams['grid.color'] = '#3c3c43'
    plt.rcParams['text.color'] = '#e3e3e6'


def generate_context_sweep_plot():
    print("Generating Context Sweep Plot...")
    plt.figure(figsize=(8, 5))
    
    # MLP data from PROJECT.md
    k_mlp = [8, 16, 24]
    loss_mlp = [np.log(7.66), np.log(9.11), np.log(9.94)]
    
    # RNN data from cycle8_rnn.py results
    k_rnn = [8, 12, 16, 24]
    loss_rnn = [2.030, 1.990, 1.981, 1.973]
    
    plt.plot(k_mlp, loss_mlp, marker='o', linewidth=2.5, color='#ff7043', label='Windowed MLP (No parameter sharing)')
    plt.plot(k_rnn, loss_rnn, marker='s', linewidth=2.5, color='#42a5f5', label='Recurrent RNN (Parameter sharing)')
    
    plt.title('Cycle 8: Context Length Sweep (Validation Loss vs Context Window K)', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Context Window Size (K)', fontsize=10, labelpad=10)
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.xticks([8, 12, 16, 24])
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    path = os.path.join(OUTPUT_DIR, "context_sweep.png")
    plt.savefig(path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"Saved: {path}")


def generate_pruning_plot():
    print("Generating Pruning Degradation Plot...")
    plt.figure(figsize=(8, 5))
    
    pruned = [0, 1, 2, 4, 8, 12, 16, 20]
    mag_loss = [2.3014, 2.3514, 2.4061, 2.5314, 2.7024, 2.9202, 3.0463, 3.3257]
    abl_loss = [2.3014, 2.3359, 2.3695, 2.4282, 2.6312, 2.8096, 3.0405, 3.2564]
    rand_loss = [2.3014, 2.3670, 2.4447, 2.5775, 2.8310, 3.0158, 3.2421, 3.4107]
    
    plt.plot(pruned, mag_loss, marker='x', linestyle='--', linewidth=2.0, color='#ffb74d', label='Magnitude-guided Pruning')
    plt.plot(pruned, abl_loss, marker='o', linewidth=2.5, color='#66bb6a', label='Ablation-guided Pruning (Delta L_i)')
    plt.plot(pruned, rand_loss, marker='.', linestyle=':', linewidth=1.5, color='#e0e0e0', label='Random Pruning')
    
    plt.title('Cycle 9: Pruning Degradation Curves', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Number of Pruned Neurons (out of 32)', fontsize=10, labelpad=10)
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    path = os.path.join(OUTPUT_DIR, "pruning_degradation.png")
    plt.savefig(path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"Saved: {path}")


def generate_concept_store_plot():
    print("Running training to generate Concept Store history curves...")
    # Load dataset
    Xtr, Ytr, Xva, Yva = build_dataset(K_LEN)
    epochs = 20
    lr = 0.01
    
    # Model A: Pure RNN H=8
    netA = SeqRNN(K_LEN * V, 8, V, seed=42)
    history_A = []
    for ep in range(epochs):
        netA.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
        history_A.append(netA.loss(Xva, Yva))
        
    # Model B: RNN H=8 + Store M=16
    netB = SeqRNNWithStore(K_LEN * V, 8, V, M_size=16, seed=42)
    history_B = netB.train(Xtr, Ytr, Xva, Yva, epochs=epochs, lr=lr, batch_size=256, seed=42)
    
    # Model C: Pure RNN H=16
    netC = SeqRNN(K_LEN * V, 16, V, seed=42)
    history_C = []
    for ep in range(epochs):
        netC.train(Xtr, Ytr, epochs=1, lr=lr, batch_size=256, seed=42 + ep)
        history_C.append(netC.loss(Xva, Yva))
        
    # Plot curves
    plt.figure(figsize=(8, 5))
    x_axis = np.arange(1, epochs + 1)
    
    plt.plot(x_axis, history_A, linewidth=2.0, color='#ef5350', label='Model A: Pure RNN H=8 (684 params)')
    plt.plot(x_axis, history_B, linewidth=2.5, color='#ab47bc', label='Model B: RNN H=8 + Store M=16 (1388 params)')
    plt.plot(x_axis, history_C, linewidth=2.0, color='#26a69a', label='Model C: Pure RNN H=16 (1460 params)')
    
    plt.title('Cycle 10: Concept Store Learning Curves', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=10, labelpad=10)
    plt.ylabel('Validation Loss (Nats)', fontsize=10, labelpad=10)
    plt.legend(frameon=True, facecolor='#2d2d34', edgecolor='none')
    plt.tight_layout()
    
    path = os.path.join(OUTPUT_DIR, "concept_store.png")
    plt.savefig(path, dpi=180, facecolor='#1a1a1e')
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    set_premium_style()
    generate_context_sweep_plot()
    generate_pruning_plot()
    generate_concept_store_plot()
    print("All plots generated successfully!")
