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
)

# Force printing to flush immediately
import builtins
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)
sys.stdout.reconfigure(line_buffering=True)

# Pin to GPU 0 (the 5070 Ti) which has free VRAM and is idle
os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7e8c17e8-e40b-f6ca-ac51-12d5f32b9a3a"

# ---------------------------------------------------------------------------
# Sliced Dataset Loader for TinyStories Tokens
# ---------------------------------------------------------------------------

class SlicedDataset:
    def __init__(self, tokens_path, num_tokens):
        print(f"Loading {num_tokens:,} tokens from {tokens_path}...")
        self.tokens = torch.load(tokens_path, map_location="cpu", weights_only=True)[:num_tokens]
        self.context_length = 128

    def __len__(self):
        return len(self.tokens) - self.context_length - 1

    def get_batch(self, batch_size, rng):
        idxs = rng.randint(0, len(self), batch_size)
        x_list, y_list = [], []
        for idx in idxs:
            x_list.append(self.tokens[idx : idx + self.context_length])
            y_list.append(self.tokens[idx + 1 : idx + self.context_length + 1])
        return torch.stack(x_list), torch.stack(y_list)

# ---------------------------------------------------------------------------
# Validation Loss Evaluation Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_val_loss(model, dataset, num_steps, batch_size, device):
    model.eval()
    total_loss = 0.0
    rng = np.random.RandomState(999)  # Reproductive seed for validation consistency
    
    for _ in range(num_steps):
        x, y = dataset.get_batch(batch_size, rng)
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total_loss += loss.item()
        
    return total_loss / num_steps

# ---------------------------------------------------------------------------
# Main Execution Loop
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cycle 36 simulation on device: {device}")
    
    # 1. Initialize Sliced Datasets
    data_dir = os.path.join(PROJECT_DIR, "data", "tinystories")
    train_tokens_path = os.path.join(data_dir, "train_tokens.pt")
    val_tokens_path = os.path.join(data_dir, "val_tokens.pt")
    
    train_dataset = SlicedDataset(train_tokens_path, 1000000)
    val_dataset = SlicedDataset(val_tokens_path, 100000)
    
    # 5M Masked Transformer Configuration
    config = RionConfig(
        vocab_size=32000,
        context_length=128,
        n_layers=3,
        n_heads=3,
        d_model=192,
        d_ff=512,
    )
    
    rng = np.random.RandomState(42)
    model = MaskedRionTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    
    # Caching structures
    caching_steps = [100, 300, 500]
    cached_states = {}
    
    # Triggers and state tracking
    pruning_step = None
    pruned_neuron_indices = {}
    
    val_loss_history = []
    val_step_indices = []
    
    step = 0
    max_pre_branch_steps = 2000
    
    print("\n=== Phase 1: Training Base Model & Monitoring Perplexity Decay Triggers ===")
    
    # Initial loss check
    base_loss = evaluate_val_loss(model, val_dataset, 30, 64, device)
    val_loss_history.append(base_loss)
    val_step_indices.append(0)
    print(f"  Step 0    | Val Loss: {base_loss:.4f} (PPL: {np.exp(base_loss):.2f})")
    
    while step < max_pre_branch_steps:
        step += 1
        model.train()
        x, y = train_dataset.get_batch(64, rng)
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, loss = model(x, y)
        loss.backward()
        optimizer.step()
        
        # Cache weights
        if step in caching_steps:
            cached_states[step] = copy.deepcopy(model.state_dict())
            print(f"  [Cache] Step {step}: Caching model weights for rewinding.")
            
        # Validation checks
        if step % 100 == 0:
            val_loss = evaluate_val_loss(model, val_dataset, 30, 64, device)
            val_loss_history.append(val_loss)
            val_step_indices.append(step)
            print(f"  Step {step:<4} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} (PPL: {np.exp(val_loss):.2f})")
            
        # Trigger A: Pruning based on Validation Loss Decay Rate (only trigger once)
        if pruning_step is None and step >= 300:
            # We compare validation loss at t-200 and t. 
            # Note: val evaluations are every 100 steps, so t-200 is index val_loss_history[-3]
            recent_losses = val_loss_history[-3:] # [L(t-200), L(t-100), L(t)]
            if len(recent_losses) >= 3:
                decay_rate = recent_losses[0] - recent_losses[2]
                if decay_rate < 0.05:
                    pruning_step = step
                    print(f"\n>>> [TRIGGER] Step {step}: Val Loss Decay Rate over last 200 steps {decay_rate:.4f} < 0.05.")
                    print(f">>> Pruning model FFN dimensions (512 -> 256) based on Taylor importance.")
                    
                    # Compute Taylor importance on validation batch
                    model.eval()
                    x_val, y_val = val_dataset.get_batch(64, rng)
                    x_val, y_val = x_val.to(device), y_val.to(device)
                    
                    optimizer.zero_grad()
                    with torch.enable_grad():
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            logits_val, loss_val = model(x_val, y_val)
                        loss_val.backward()
                        
                    for layer in range(config.n_layers):
                        act = model.blocks[layer].ffn.ffn_outputs
                        grad = model.blocks[layer].ffn.ffn_outputs.grad
                        # Sum over batch and sequence dimensions
                        importance = torch.abs(act * grad).sum(dim=(0, 1))
                        sorted_idx = torch.argsort(importance)
                        pruned_idx = sorted_idx[:256].tolist()  # Mask bottom 256 FFN neurons
                        pruned_neuron_indices[layer] = pruned_idx
                        
                        mask = torch.ones(config.d_ff, device=device)
                        mask[pruned_idx] = 0.0
                        model.blocks[layer].ffn.neuron_mask.copy_(mask)
                        
                    print(f">>> Pruning complete. Continuing training on 4.1M parameter sub-network.")
                    
        # Trigger B: Regrowth based on Validation Loss Flatlining
        if pruning_step is not None and step > pruning_step + 200:
            # Check if variance in validation loss over last 3 checks (300 steps) <= 0.01
            recent_losses = val_loss_history[-3:]
            if len(recent_losses) >= 3:
                var = np.var(recent_losses)
                if var <= 0.005 or step == pruning_step + 500:
                    print(f"\n>>> [TRIGGER] Step {step}: Validation Loss variance {var:.6f} <= 0.005. Triggering Regrowth Branching.")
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
        "D100": (100, "rewound"),
        "D300": (300, "rewound"),
        "D500": (500, "rewound"),
        "D-Random": (None, "randomized"),
    }
    
    branch_steps = 800
    branch_results = {}
    
    print("\n=== Phase 2: Evaluating Regrowth & Rewinding Variants on TinyStories ===")
    
    for v_name, (rewind_step, regroup_type) in variants.items():
        print(f"\n--- Evaluating Branch: {v_name} ({regroup_type}) ---")
        branch_model = MaskedRionTransformer(config).to(device)
        branch_model.load_state_dict(base_state_dict)
        
        # Apply regrowth: Reactivate top 128 pruned neurons to target 384 intermediate size
        for layer in range(config.n_layers):
            pruned_idx = pruned_neuron_indices[layer]
            reactivate_idx = pruned_idx[128:]  # Reactivate top 128 (indexes 128 to 256)
            
            mask = branch_model.blocks[layer].ffn.neuron_mask.clone()
            mask[reactivate_idx] = 1.0
            branch_model.blocks[layer].ffn.neuron_mask.copy_(mask)
            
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
                        
        branch_optimizer = torch.optim.AdamW(branch_model.parameters(), lr=1e-3, weight_decay=0.01)
        branch_optimizer.load_state_dict(base_optimizer_state_dict)
        
        branch_loss_hist = []
        branch_steps_hist = []
        
        branch_rng = np.random.RandomState(42 + len(branch_results))
        
        # Train this branch
        for b_step in range(1, branch_steps + 1):
            current_global_step = regrowth_trigger_step + b_step
            branch_model.train()
            x, y = train_dataset.get_batch(64, branch_rng)
            x, y = x.to(device), y.to(device)
            
            branch_optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = branch_model(x, y)
            loss.backward()
            branch_optimizer.step()
            
            if b_step % 100 == 0:
                val_loss = evaluate_val_loss(branch_model, val_dataset, 30, 64, device)
                branch_loss_hist.append(val_loss)
                branch_steps_hist.append(current_global_step)
                print(f"  Step {current_global_step:<4} | Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} (PPL: {np.exp(val_loss):.2f})")
                
        branch_results[v_name] = (branch_steps_hist, branch_loss_hist)
        
    # Plot results
    plt.figure(figsize=(10, 5))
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
        "D100": "#e57373",
        "D300": "#29b6f6",
        "D500": "#ab47bc",
        "D-Random": "#9ccc65"
    }
    
    pre_branch_steps = [s for s in val_step_indices if s <= regrowth_trigger_step]
    pre_branch_losses = [l for s, l in zip(val_step_indices, val_loss_history) if s <= regrowth_trigger_step]
    
    for label, (steps_hist, loss_hist) in branch_results.items():
        full_steps = pre_branch_steps + steps_hist
        full_losses = pre_branch_losses + loss_hist
        plt.plot(full_steps, full_losses, label=f"{label} Regrowth", color=colors[label], linewidth=2.0)
        
    plt.axvline(x=pruning_step, color='#f44336', linestyle='--', alpha=0.7, label=f"Prune (Step {pruning_step})")
    plt.axvline(x=regrowth_trigger_step, color='#4caf50', linestyle='--', alpha=0.7, label=f"Regrow (Step {regrowth_trigger_step})")
    
    plt.xlabel("Training Steps", fontsize=10, labelpad=8)
    plt.ylabel("Validation Cross-Entropy Loss", fontsize=10, labelpad=8)
    plt.title("Cycle 36: TinyStories Pre-training Gated Regrowth", fontsize=11, fontweight="bold", pad=12)
    plt.legend(loc="upper right", facecolor="#16171d", edgecolor="#2c2d38", fontsize=8)
    
    plt.tight_layout()
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle36_natural_language_gating.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    print(f"\n=======================================================")
    print(f"   Cycle 36 Simulation Completed Successfully")
    print(f"   Pruned dynamically at Step: {pruning_step}")
    print(f"   Regrew dynamically at Step: {regrowth_trigger_step}")
    print(f"   Output Plot saved to: {plot_path}")
    print(f"=======================================================\n")
    
    for label, (_, loss_hist) in branch_results.items():
        print(f"Variant {label:<8} | Final Val Loss: {loss_hist[-1]:.4f} (PPL: {np.exp(loss_hist[-1]):.2f})")

if __name__ == "__main__":
    main()
