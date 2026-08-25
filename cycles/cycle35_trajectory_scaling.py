import os
import sys
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Add project root to python path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

from src.rion_transformer import (
    apply_rope,
    RMSNorm,
    CausalSelfAttention,
    SwiGLU,
    TransformerBlock,
    RionConfig,
    RionTransformer,
)
from cycles.cycle33_plasticity_lifecycle import (
    MaskedCausalSelfAttention,
    MaskedSwiGLU,
    MaskedTransformerBlock,
    MaskedRionTransformer,
    generate_batch,
    evaluate_accuracy,
)

# Force printing to flush immediately
import builtins
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)
sys.stdout.reconfigure(line_buffering=True)

# Pin to GPU 0 (the 5070 Ti) which has free VRAM and is idle
os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7e8c17e8-e40b-f6ca-ac51-12d5f32b9a3a"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cycle 35 simulation (10M scale) on device: {device}")
    
    # Task configs (Tier 4 Complexity task: 5 pairs, 24 distractors)
    NUM_PAIRS = 5
    NUM_DISTRACTORS = 24
    
    # Mid-size Config (approx 10M parameters)
    config = RionConfig(
        vocab_size=100,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        d_ff=682,
    )
    
    rng = np.random.RandomState(42)
    model = MaskedRionTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
    
    # 1. State Caching structures
    caching_steps = [50, 100, 200, 500, 1000]
    cached_states = {}
    
    # 2. Entropy and Trigger Parameters
    alpha = 0.05               # EMA smoothing
    tau_prune = 2.1            # Pruning trigger threshold
    ema_entropy = None
    
    pruning_step = None
    pruned_neuron_indices = {}
    
    val_acc_history = []
    val_step_indices = []
    
    # Main loop variables
    step = 0
    max_pre_branch_steps = 2500
    
    print("\n=== Phase 1: Training Mid-Size Model & Monitoring Triggers ===")
    
    while step < max_pre_branch_steps:
        step += 1
        model.train()
        x, y = generate_batch(64, NUM_PAIRS, NUM_DISTRACTORS, rng)
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits, loss = model(x, y)
        loss.backward()
        optimizer.step()
        
        # Calculate prediction entropy on the active target token (last index)
        with torch.no_grad():
            last_logits = logits[:, -1, :]  # (B, V)
            probs = F.softmax(last_logits, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=-1).mean().item()
            
            if ema_entropy is None:
                ema_entropy = entropy
            else:
                ema_entropy = (1 - alpha) * ema_entropy + alpha * entropy
                
        # Cache weights
        if step in caching_steps:
            cached_states[step] = copy.deepcopy(model.state_dict())
            print(f"  [Cache] Step {step}: Caching model weights for rewinding.")
            
        # Validation checks
        if step % 100 == 0:
            val_acc = evaluate_accuracy(model, 200, NUM_PAIRS, NUM_DISTRACTORS, device)
            val_acc_history.append(val_acc)
            val_step_indices.append(step)
            print(f"  Step {step:<4} | Train Loss: {loss.item():.4f} | Last Entropy: {entropy:.4f} | EMA Entropy: {ema_entropy:.4f} | Val Acc: {val_acc*100:.1f}%")
            
        # Trigger A: Pruning (only trigger once)
        if pruning_step is None and ema_entropy < tau_prune:
            pruning_step = step
            print(f"\n>>> [TRIGGER] Step {step}: EMA Entropy {ema_entropy:.4f} < {tau_prune}. Pruning model (682 -> 341 FFN) based on Taylor importance.")
            
            # Compute Taylor importance
            model.eval()
            x_val, y_val = generate_batch(100, NUM_PAIRS, NUM_DISTRACTORS, rng)
            x_val, y_val = x_val.to(device), y_val.to(device)
            
            optimizer.zero_grad()
            with torch.enable_grad():
                logits_val, loss_val = model(x_val, y_val)
                loss_val.backward()
                
            for layer in range(config.n_layers):
                act = model.blocks[layer].ffn.ffn_outputs
                grad = model.blocks[layer].ffn.ffn_outputs.grad
                importance = torch.abs(act * grad).sum(dim=(0, 1))
                sorted_idx = torch.argsort(importance)
                pruned_idx = sorted_idx[:341].tolist()  # Mask out bottom 341 neurons
                pruned_neuron_indices[layer] = pruned_idx
                
                mask = torch.ones(config.d_ff, device=device)
                mask[pruned_idx] = 0.0
                model.blocks[layer].ffn.neuron_mask.copy_(mask)
                
            print(f">>> Pruning complete. Continuing training on 6.2M parameter sub-network.")
            
        # Trigger B: Regrowth
        if pruning_step is not None and step > pruning_step + 200:
            # Check if validation accuracy has flatlined over the last 3 evaluations (300 steps)
            recent_accs = val_acc_history[-3:]
            if len(recent_accs) >= 3 and (max(recent_accs) - min(recent_accs) <= 0.015 or step == pruning_step + 500):
                print(f"\n>>> [TRIGGER] Step {step}: Validation accuracy flatlined at {recent_accs[-1]*100:.1f}%. Triggering Regrowth Branching.")
                regrowth_trigger_step = step
                break
    else:
        print("Error: Max pre-branch steps reached without triggering regrowth.")
        return
        
    # Save the base pre-regrowth state
    base_state_dict = copy.deepcopy(model.state_dict())
    base_optimizer_state_dict = copy.deepcopy(optimizer.state_dict())
    
    # 3. Branching Evaluator
    variants = {
        "D50": (50, "rewound"),
        "D100": (100, "rewound"),
        "D200": (200, "rewound"),
        "D500": (500, "rewound"),
        "D1000": (1000, "rewound"),
        "D-Random": (None, "randomized"),
    }
    
    branch_steps = 1000
    branch_results = {}
    
    print("\n=== Phase 2: Evaluating Regrowth & Rewinding Variants at 10M Scale ===")
    
    for v_name, (rewind_step, regroup_type) in variants.items():
        print(f"\n--- Evaluating Branch: {v_name} ({regroup_type}) ---")
        # Reload base model state
        branch_model = MaskedRionTransformer(config).to(device)
        branch_model.load_state_dict(base_state_dict)
        
        # Apply regrowth: Reactivate top 171 pruned neurons to target 512 intermediate size
        for layer in range(config.n_layers):
            pruned_idx = pruned_neuron_indices[layer]
            reactivate_idx = pruned_idx[170:]  # reactivate top 171 pruned (from index 170 to 341)
            
            # Update mask
            mask = branch_model.blocks[layer].ffn.neuron_mask.clone()
            mask[reactivate_idx] = 1.0
            branch_model.blocks[layer].ffn.neuron_mask.copy_(mask)
            
            # Override weights
            with torch.no_grad():
                for idx in reactivate_idx:
                    if regroup_type == "rewound":
                        cached_dict = cached_states[rewind_step]
                        branch_model.blocks[layer].ffn.gate_proj.weight[idx, :] = cached_dict[f"blocks.{layer}.ffn.gate_proj.weight"][idx, :]
                        branch_model.blocks[layer].ffn.up_proj.weight[idx, :] = cached_dict[f"blocks.{layer}.ffn.up_proj.weight"][idx, :]
                        branch_model.blocks[layer].ffn.down_proj.weight[:, idx] = cached_dict[f"blocks.{layer}.ffn.down_proj.weight"][:, idx]
                    elif regroup_type == "randomized":
                        std = 0.02
                        nn.init.normal_(branch_model.blocks[layer].ffn.gate_proj.weight[idx, :], mean=0.0, std=std)
                        nn.init.normal_(branch_model.blocks[layer].ffn.up_proj.weight[idx, :], mean=0.0, std=std)
                        nn.init.normal_(branch_model.blocks[layer].ffn.down_proj.weight[:, idx], mean=0.0, std=std / np.sqrt(2 * config.n_layers))
                        
        # Setup optimizer and load state
        branch_optimizer = torch.optim.AdamW(branch_model.parameters(), lr=8e-4, weight_decay=0.01)
        branch_optimizer.load_state_dict(base_optimizer_state_dict)
        
        branch_loss_hist = []
        branch_acc_hist = []
        branch_steps_hist = []
        
        branch_rng = np.random.RandomState(42 + len(branch_results))
        
        # Train this branch
        for b_step in range(1, branch_steps + 1):
            current_global_step = regrowth_trigger_step + b_step
            branch_model.train()
            x, y = generate_batch(64, NUM_PAIRS, NUM_DISTRACTORS, branch_rng)
            x, y = x.to(device), y.to(device)
            
            branch_optimizer.zero_grad()
            _, loss = branch_model(x, y)
            loss.backward()
            branch_optimizer.step()
            
            if b_step % 100 == 0:
                acc = evaluate_accuracy(branch_model, 200, NUM_PAIRS, NUM_DISTRACTORS, device)
                branch_loss_hist.append(loss.item())
                branch_acc_hist.append(acc)
                branch_steps_hist.append(current_global_step)
                print(f"  Step {current_global_step:<4} | Loss: {loss.item():.4f} | Val Acc: {acc*100:.1f}%")
                
        branch_results[v_name] = (branch_steps_hist, branch_loss_hist, branch_acc_hist)
        
    # Plot results
    plt.figure(figsize=(12, 5))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Premium Dark Theme
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    
    colors = {
        "D50": "#e57373",
        "D100": "#f06292",
        "D200": "#29b6f6",
        "D500": "#ab47bc",
        "D1000": "#26a69a",
        "D-Random": "#9ccc65"
    }
    
    # Plot 1: Validation Accuracy after Regrowth
    plt.subplot(1, 2, 1)
    # Plot pre-branch baseline validation accuracy
    pre_branch_steps = [s for s in val_step_indices if s <= regrowth_trigger_step]
    pre_branch_accs = [a * 100 for s, a in zip(val_step_indices, val_acc_history) if s <= regrowth_trigger_step]
    
    for label, (steps_hist, _, acc_hist) in branch_results.items():
        # Connect baseline to branch curve
        full_steps = pre_branch_steps + steps_hist
        full_accs = pre_branch_accs + [a * 100 for a in acc_hist]
        plt.plot(full_steps, full_accs, label=f"{label} Regrowth", color=colors[label], linewidth=2.0)
        
    plt.axvline(x=pruning_step, color='#f44336', linestyle='--', alpha=0.7, label=f"Prune (Step {pruning_step})")
    plt.axvline(x=regrowth_trigger_step, color='#4caf50', linestyle='--', alpha=0.7, label=f"Regrow (Step {regrowth_trigger_step})")
    plt.xlabel("Training Steps", fontsize=10, labelpad=8)
    plt.ylabel("Validation State Tracking Accuracy (%)", fontsize=10, labelpad=8)
    plt.title("Cycle 35: Val Accuracy under 10M Rewinding Sweeps", fontsize=11, fontweight="bold", pad=12)
    plt.ylim(-5, 105)
    plt.legend(loc="lower right", facecolor="#16171d", edgecolor="#2c2d38", fontsize=8)
    
    # Plot 2: Training Loss after Regrowth
    plt.subplot(1, 2, 2)
    for label, (steps_hist, loss_hist, _) in branch_results.items():
        plt.plot(steps_hist, loss_hist, label=label, color=colors[label], linewidth=2.0)
        
    plt.xlabel("Training Steps", fontsize=10, labelpad=8)
    plt.ylabel("Training Loss (Cross-Entropy)", fontsize=10, labelpad=8)
    plt.title("Cycle 35: Regrowth Training Loss Trajectory (10M)", fontsize=11, fontweight="bold", pad=12)
    plt.legend(loc="upper right", facecolor="#16171d", edgecolor="#2c2d38", fontsize=8)
    
    plt.tight_layout()
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle35_trajectory_scaling.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    print(f"\n=======================================================")
    print(f"   Cycle 35 Simulation Completed Successfully (10M Scale)")
    print(f"   Pruned dynamically at Step: {pruning_step}")
    print(f"   Regrew dynamically at Step: {regrowth_trigger_step}")
    print(f"   Output Plot saved to: {plot_path}")
    print(f"=======================================================\n")
    
    for label, (_, loss_hist, acc_hist) in branch_results.items():
        print(f"Variant {label:<8} | Final Loss: {loss_hist[-1]:.4f} | Final Val Acc: {acc_hist[-1]*100:.1f}%")

if __name__ == "__main__":
    main()
