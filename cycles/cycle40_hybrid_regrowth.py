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

# GPU UUIDs
GPU_UUIDS = {
    0: "GPU-7e8c17e8-e40b-f6ca-ac51-12d5f32b9a3a",  # 5070 Ti
    1: "GPU-262c6aed-5924-6adf-c50a-e626aefc4848",  # Blackwell
}
# Pin to GPU 0 (RTX 5070 Ti) to avoid Blackwell contention
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUIDS[0]

# ---------------------------------------------------------------------------
# Sliced Dataset Loader for TinyStories Tokens
# ---------------------------------------------------------------------------
class SlicedDataset:
    def __init__(self, tokens_path, num_tokens, device):
        print(f"Loading {num_tokens:,} tokens from {tokens_path}...")
        self.tokens = torch.load(tokens_path, map_location="cpu", weights_only=True)[:num_tokens].to(device)
        self.context_length = 128
        self.device = device

    def __len__(self):
        return len(self.tokens) - self.context_length - 1

    def get_batch(self, batch_size, rng):
        idxs = rng.randint(0, len(self), batch_size)
        idxs_tensor = torch.tensor(idxs, dtype=torch.long, device=self.device)
        grid_x = idxs_tensor[:, None] + torch.arange(self.context_length, device=self.device)
        grid_y = idxs_tensor[:, None] + torch.arange(1, self.context_length + 1, device=self.device)
        return self.tokens[grid_x], self.tokens[grid_y]

# ---------------------------------------------------------------------------
# Validation Loss Evaluation Helper
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_val_loss(model, dataset, num_steps, batch_size, device):
    model.eval()
    total_loss = 0.0
    rng = np.random.RandomState(999)  # Validation consistency seed
    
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
    print(f"Running Cycle 40 hybrid regrowth simulation on: {torch.cuda.get_device_name(0)}")
    
    # 1. Initialize Sliced Datasets (loaded directly to GPU)
    data_dir = os.path.join(PROJECT_DIR, "data", "tinystories")
    train_tokens_path = os.path.join(data_dir, "train_tokens.pt")
    val_tokens_path = os.path.join(data_dir, "val_tokens.pt")
    
    train_dataset = SlicedDataset(train_tokens_path, 1000000, device)
    val_dataset = SlicedDataset(val_tokens_path, 100000, device)
    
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
    
    # Caching steps
    caching_step = 200
    cached_state = None
    
    # Triggers and state tracking
    pruning_step = 800
    regrowth_step = 1000
    pruned_neuron_indices = {}
    
    val_loss_history = []
    val_step_indices = []
    
    print("\n=== Phase 1: Training Base Model & Monitoring Checkpoints ===")
    
    # Initial loss check
    base_loss = evaluate_val_loss(model, val_dataset, 30, 64, device)
    val_loss_history.append(base_loss)
    val_step_indices.append(0)
    print(f"  Step 0    | Val Loss: {base_loss:.4f} (PPL: {np.exp(base_loss):.2f})")
    
    for step in range(1, regrowth_step + 1):
        model.train()
        x, y = train_dataset.get_batch(64, rng)
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, loss = model(x, y)
        loss.backward()
        optimizer.step()
        
        # Cache weights at step 200
        if step == caching_step:
            cached_state = copy.deepcopy(model.state_dict())
            print(f"  [Cache] Step {step}: Saved model weights for rewinding.")
            
        # Validation checks
        if step % 100 == 0:
            val_loss = evaluate_val_loss(model, val_dataset, 30, 64, device)
            val_loss_history.append(val_loss)
            val_step_indices.append(step)
            print(f"  Step {step:<4} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} (PPL: {np.exp(val_loss):.2f})")
            
        # Execute pruning dynamically at step 800
        if step == pruning_step:
            print(f"\n>>> [PRUNE] Step {step}: Pruning model FFN dimensions (512 -> 256) based on Taylor importance.")
            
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
            
    # Save the base pre-regrowth state dict and optimizer state dict
    base_state_dict = copy.deepcopy(model.state_dict())
    base_optimizer_state_dict = copy.deepcopy(optimizer.state_dict())
    
    # 3. Branching Evaluator
    variants = {
        "D-Random": (None, "randomized"),
        "D200": (0.0, "rewound"),
        "D200-Noise-0.01": (0.01, "hybrid"),
        "D200-Noise-0.05": (0.05, "hybrid"),
        "D200-Noise-0.1": (0.10, "hybrid"),
        "D200-Noise-0.2": (0.20, "hybrid"),
    }
    
    branch_steps = 600
    branch_results = {}
    
    print("\n=== Phase 2: Evaluating Regrowth & Rewinding Variants on TinyStories ===")
    
    for v_name, (alpha, regroup_type) in variants.items():
        print(f"\n--- Evaluating Branch: {v_name} ({regroup_type}, alpha={alpha}) ---")
        branch_model = MaskedRionTransformer(config).to(device)
        branch_model.load_state_dict(base_state_dict)
        
        # Apply regrowth: Reactivate top 128 pruned neurons to target 384 intermediate size
        for layer in range(config.n_layers):
            pruned_idx = pruned_neuron_indices[layer]
            reactivate_idx = pruned_idx[128:]  # Reactivate indexes 128 to 256
            
            mask = branch_model.blocks[layer].ffn.neuron_mask.clone()
            mask[reactivate_idx] = 1.0
            branch_model.blocks[layer].ffn.neuron_mask.copy_(mask)
            
            with torch.no_grad():
                # Capture standard deviations of the entire cached layer weights to add proportional noise
                w_gate_full = cached_state[f"blocks.{layer}.ffn.gate_proj.weight"]
                w_up_full = cached_state[f"blocks.{layer}.ffn.up_proj.weight"]
                w_down_full = cached_state[f"blocks.{layer}.ffn.down_proj.weight"]
                
                gate_std = w_gate_full.std().item()
                up_std = w_up_full.std().item()
                down_std = w_down_full.std().item()
                
                for idx in reactivate_idx:
                    if regroup_type == "rewound":
                        # Pure rewinding without noise
                        branch_model.blocks[layer].ffn.gate_proj.weight[idx, :] = w_gate_full[idx, :]
                        branch_model.blocks[layer].ffn.up_proj.weight[idx, :] = w_up_full[idx, :]
                        branch_model.blocks[layer].ffn.down_proj.weight[:, idx] = w_down_full[:, idx]
                        
                    elif regroup_type == "hybrid":
                        # Hybrid rewinding with alpha-scaled Gaussian noise
                        w_gate = w_gate_full[idx, :]
                        w_up = w_up_full[idx, :]
                        w_down = w_down_full[:, idx]
                        
                        branch_model.blocks[layer].ffn.gate_proj.weight[idx, :] = w_gate + alpha * gate_std * torch.randn_like(w_gate)
                        branch_model.blocks[layer].ffn.up_proj.weight[idx, :] = w_up + alpha * up_std * torch.randn_like(w_up)
                        branch_model.blocks[layer].ffn.down_proj.weight[:, idx] = w_down + alpha * down_std * torch.randn_like(w_down)
                        
                    elif regroup_type == "randomized":
                        # Pure randomized initialization
                        std = 0.02
                        nn.init.normal_(branch_model.blocks[layer].ffn.gate_proj.weight[idx, :], mean=0.0, std=std)
                        nn.init.normal_(branch_model.blocks[layer].ffn.up_proj.weight[idx, :], mean=0.0, std=std)
                        nn.init.normal_(branch_model.blocks[layer].ffn.down_proj.weight[:, idx], mean=0.0, std=std / np.sqrt(2 * config.n_layers))
                        
        branch_optimizer = torch.optim.AdamW(branch_model.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
        branch_optimizer.load_state_dict(base_optimizer_state_dict)
        
        branch_loss_hist = []
        branch_steps_hist = []
        branch_rng = np.random.RandomState(42 + len(branch_results))
        
        # Train this branch
        for b_step in range(1, branch_steps + 1):
            current_global_step = regrowth_step + b_step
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
    plt.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    
    # Premium Dark Theme
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    
    colors = {
        "D-Random": "#9ccc65",        # Light Green
        "D200": "#e57373",            # Light Red
        "D200-Noise-0.01": "#29b6f6",  # Light Blue
        "D200-Noise-0.05": "#ab47bc",  # Purple
        "D200-Noise-0.1": "#ffa726",   # Orange
        "D200-Noise-0.2": "#26a69a"    # Teal
    }
    
    pre_branch_steps = [s for s in val_step_indices if s <= regrowth_step]
    pre_branch_losses = [l for s, l in zip(val_step_indices, val_loss_history) if s <= regrowth_step]
    
    for label, (steps_hist, loss_hist) in branch_results.items():
        full_steps = pre_branch_steps + steps_hist
        full_losses = pre_branch_losses + loss_hist
        plt.plot(full_steps, full_losses, label=label, color=colors[label], linewidth=2.0)
        
    plt.axvline(x=pruning_step, color='#f44336', linestyle='--', alpha=0.7, label=f"Prune (Step {pruning_step})")
    plt.axvline(x=regrowth_step, color='#4caf50', linestyle='--', alpha=0.7, label=f"Regrow (Step {regrowth_step})")
    
    plt.xlabel("Training Steps", fontsize=10, labelpad=8)
    plt.ylabel("Validation Cross-Entropy Loss", fontsize=10, labelpad=8)
    plt.title("Cycle 40: Hybrid Regrowth & Trajectory Noise Regularization", fontsize=11, fontweight="bold", pad=12)
    plt.legend(loc="upper right", facecolor="#16171d", edgecolor="#2c2d38", fontsize=8)
    
    plt.tight_layout()
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle40_hybrid_regrowth_loss.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    print(f"\n=======================================================")
    print(f"   Cycle 40 Simulation Completed Successfully")
    print(f"   Pruned at Step: {pruning_step}")
    print(f"   Regrew at Step: {regrowth_step}")
    print(f"   Output Plot saved to: {plot_path}")
    print(f"=======================================================\n")
    
    for label, (_, loss_hist) in branch_results.items():
        print(f"Variant {label:<16} | Final Val Loss: {loss_hist[-1]:.4f} (PPL: {np.exp(loss_hist[-1]):.2f})")

if __name__ == "__main__":
    main()
