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

# ---------------------------------------------------------------------------
# Masked attention and feed-forward modules
# ---------------------------------------------------------------------------

class MaskedCausalSelfAttention(CausalSelfAttention):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("head_mask", torch.ones(config.n_heads))
        self.attn_outputs = None

    def forward(self, x, rope_freqs, past_key_value=None, start_pos=0):
        B, T, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=-1)
        
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        q = apply_rope(q, rope_freqs, start_pos=start_pos)
        k = apply_rope(k, rope_freqs, start_pos=start_pos)
        
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_past = (k.detach(), v.detach())
        
        if self.training:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_dropout.p
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=0.0
            )
            
        # Apply head mask: shape (1, n_heads, 1, 1)
        y = y * self.head_mask.view(1, self.n_heads, 1, 1)
        
        if not self.training and y.requires_grad:
            y.retain_grad()
            self.attn_outputs = y
            
        y_flat = y.transpose(1, 2).contiguous().view(B, T, D)
        out = self.resid_dropout(self.out_proj(y_flat))
        return out, new_past


class MaskedSwiGLU(SwiGLU):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("neuron_mask", torch.ones(config.d_ff))
        self.ffn_outputs = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        
        activation = F.silu(gate) * up  # (B, T, d_ff)
        
        # Apply neuron mask
        activation = activation * self.neuron_mask.view(1, 1, -1)
        
        if not self.training and activation.requires_grad:
            activation.retain_grad()
            self.ffn_outputs = activation
            
        return self.dropout(self.down_proj(activation))


class MaskedTransformerBlock(TransformerBlock):
    def __init__(self, config):
        super().__init__(config)
        self.attn = MaskedCausalSelfAttention(config)
        self.ffn = MaskedSwiGLU(config)


class MaskedRionTransformer(RionTransformer):
    def __init__(self, config):
        super().__init__(config)
        self.blocks = nn.ModuleList([
            MaskedTransformerBlock(config) for _ in range(config.n_layers)
        ])
        self._init_weights()

# ---------------------------------------------------------------------------
# Synthetic Associative Retrieval Dataset Generator
# ---------------------------------------------------------------------------

PAD = 0
EQUALS = 1
QUERY = 2
DELIMITER = 3

def generate_sample(num_pairs, num_distractors, rng):
    # Choose unique keys and values from disjoint subsets
    keys = rng.choice(np.arange(10, 40), num_pairs, replace=False)
    values = rng.choice(np.arange(40, 70), num_pairs, replace=False)
    
    seq = []
    for i in range(num_pairs):
        seq.extend([keys[i], EQUALS, values[i]])
        if i < num_pairs - 1:
            seq.append(DELIMITER)
            
    # Add random distractor tokens
    distractors = list(rng.choice(np.arange(70, 100), num_distractors, replace=True))
    seq.extend(distractors)
    
    # Query one of the key-value pairs
    query_idx = rng.randint(0, num_pairs)
    query_key = keys[query_idx]
    expected_value = values[query_idx]
    
    seq.extend([QUERY, query_key])
    
    # Target matches query token's predicted next value
    input_seq = seq
    target_seq = [-1] * len(input_seq)
    target_seq[-1] = expected_value
    
    return input_seq, target_seq


def generate_batch(batch_size, num_pairs, num_distractors, rng):
    inputs, targets = [], []
    for _ in range(batch_size):
        inp, tgt = generate_sample(num_pairs, num_distractors, rng)
        inputs.append(inp)
        targets.append(tgt)
        
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

# ---------------------------------------------------------------------------
# Accuracy Evaluation Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_accuracy(model, num_samples, num_pairs, num_distractors, device):
    model.eval()
    rng = np.random.RandomState(999)  # Fixed seed for evaluation reproducibility
    correct = 0
    total = num_samples
    
    # Simple batching for validation
    batch_size = 50
    for _ in range(total // batch_size):
        x, y = generate_batch(batch_size, num_pairs, num_distractors, rng)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        
        # Last index predictions
        preds = logits[:, -1, :].argmax(dim=-1)
        labels = y[:, -1]
        
        correct += (preds == labels).sum().item()
        
    return correct / total

# ---------------------------------------------------------------------------
# Training Suite
# ---------------------------------------------------------------------------

def run_training_variant(variant_name, config, num_pairs, num_distractors, steps=2000, device="cpu", regroup_type="rewound"):
    print(f"\n--- Running Variant: {variant_name} ---")
    rng = np.random.RandomState(42)
    model = MaskedRionTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    
    # Initialize variables for the dynamic scheduling phases
    loss_history = []
    acc_history = []
    step_indices = []
    
    cached_state_dict = None
    pruned_neuron_indices = {}  # Store index list of pruned neurons per layer
    
    # Initialize masks based on variant configuration
    if variant_name in ["Frozen-Then-Grow", "Plastic Growth"]:
        # Start at 52k (d_ff = 64 active, 32 masked)
        for layer in range(config.n_layers):
            mask = torch.ones(config.d_ff, device=device)
            mask[64:] = 0.0
            model.blocks[layer].ffn.neuron_mask.copy_(mask)
    elif variant_name.startswith("Breathe-Cycle"):
        # Start at 104k (d_ff = 128 active)
        pass  # Default is all ones
        
    for step in range(1, steps + 1):
        model.train()
        x, y = generate_batch(64, num_pairs, num_distractors, rng)
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits, loss = model(x, y)
        loss.backward()
        
        # Apply Frozen constraint if Variant B is in Phase 2 (step > 1000)
        if variant_name == "Frozen-Then-Grow" and step > 1000:
            with torch.no_grad():
                for layer in range(config.n_layers):
                    # Zero out gradients for the first 64 columns/rows (frozen base)
                    model.blocks[layer].ffn.gate_proj.weight.grad[0:64, :] = 0.0
                    model.blocks[layer].ffn.up_proj.weight.grad[0:64, :] = 0.0
                    model.blocks[layer].ffn.down_proj.weight.grad[:, 0:64] = 0.0
                    
        optimizer.step()
        
        # 1. Cache model weights at Step 100 for rewinding
        if step == 100:
            cached_state_dict = copy.deepcopy(model.state_dict())
            print(f"[{variant_name}] Cached weights at step 100 for rewinding controls.")
            
        # 2. Variant B & C: Unmask/Grow at Step 1000
        if step == 1000 and variant_name in ["Frozen-Then-Grow", "Plastic Growth"]:
            print(f"[{variant_name}] Step 1000 reached. Unmasking remaining 32 SwiGLU neurons (growing 52k -> 78k).")
            for layer in range(config.n_layers):
                mask = torch.ones(config.d_ff, device=device)
                model.blocks[layer].ffn.neuron_mask.copy_(mask)
                
        # 3. Variant D (Breathe-Cycle) Phased Execution
        if variant_name.startswith("Breathe-Cycle"):
            # Step 800: Prune (104k -> 52k)
            if step == 800:
                print(f"[{variant_name}] Step 800 reached. Computing Taylor importance and pruning bottom 64 neurons (104k -> 52k).")
                model.eval()
                # Run a clean forward pass to compute validation gradients
                x_val, y_val = generate_batch(100, num_pairs, num_distractors, rng)
                x_val, y_val = x_val.to(device), y_val.to(device)
                
                # Zero existing grads
                optimizer.zero_grad()
                with torch.enable_grad():
                    logits_val, loss_val = model(x_val, y_val)
                    loss_val.backward()
                
                # Prune bottom 64 neurons per layer
                for layer in range(config.n_layers):
                    # Compute Taylor importance: abs(act * grad)
                    act = model.blocks[layer].ffn.ffn_outputs  # (B, T, d_ff)
                    grad = model.blocks[layer].ffn.ffn_outputs.grad
                    importance = torch.abs(act * grad).sum(dim=(0, 1))  # sum over batch & seq
                    
                    # Sort indices by importance
                    sorted_indices = torch.argsort(importance)
                    pruned_idx = sorted_indices[:64].tolist()
                    pruned_neuron_indices[layer] = pruned_idx
                    
                    # Create and set pruning mask
                    mask = torch.ones(config.d_ff, device=device)
                    mask[pruned_idx] = 0.0
                    model.blocks[layer].ffn.neuron_mask.copy_(mask)
                    
                print(f"[{variant_name}] Pruning completed successfully.")
                
            # Step 1200: Regrow (52k -> 78k)
            elif step == 1200:
                print(f"[{variant_name}] Step 1200 reached. Regrowing 32 neurons (52k -> 78k). Type: {regroup_type}")
                for layer in range(config.n_layers):
                    # Retrive pruned indices
                    pruned_idx = pruned_neuron_indices[layer]
                    
                    # Recompute Taylor importance on the pruned set (from step 800 scores)
                    # We will select the 32 highest-scoring pruned neurons to reactivate
                    # To keep it simple, we sort the pruned indices and select the top half, 
                    # or we can select 32 randomly from the pruned set. Let's select the 32 with
                    # the highest index positions as a deterministic subset of pruned features.
                    reactivate_idx = pruned_idx[32:]  # Reactivate top 32 pruned neurons
                    
                    # Construct regrowth mask
                    mask = model.blocks[layer].ffn.neuron_mask.clone()
                    mask[reactivate_idx] = 1.0
                    model.blocks[layer].ffn.neuron_mask.copy_(mask)
                    
                    # Apply rewinding or randomization weight override
                    with torch.no_grad():
                        for idx in reactivate_idx:
                            if regroup_type == "rewound" and cached_state_dict is not None:
                                # Overwrite weight values with cached step 100 values
                                model.blocks[layer].ffn.gate_proj.weight[idx, :] = cached_state_dict[f"blocks.{layer}.ffn.gate_proj.weight"][idx, :]
                                model.blocks[layer].ffn.up_proj.weight[idx, :] = cached_state_dict[f"blocks.{layer}.ffn.up_proj.weight"][idx, :]
                                model.blocks[layer].ffn.down_proj.weight[:, idx] = cached_state_dict[f"blocks.{layer}.ffn.down_proj.weight"][:, idx]
                            elif regroup_type == "randomized":
                                # Re-initialize with normal distribution
                                std = 0.02
                                nn.init.normal_(model.blocks[layer].ffn.gate_proj.weight[idx, :], mean=0.0, std=std)
                                nn.init.normal_(model.blocks[layer].ffn.up_proj.weight[idx, :], mean=0.0, std=std)
                                nn.init.normal_(model.blocks[layer].ffn.down_proj.weight[:, idx], mean=0.0, std=std / np.sqrt(2 * config.n_layers))
                                
                print(f"[{variant_name}] Regrowth completed successfully.")
                
        # Evaluate model accuracy at intervals
        if step % 100 == 0:
            acc = evaluate_accuracy(model, 200, num_pairs, num_distractors, device)
            loss_history.append(loss.item())
            acc_history.append(acc)
            step_indices.append(step)
            print(f"  Step {step:<4} | Train Loss: {loss.item():.4f} | Val Acc: {acc*100:.1f}%")
            
    return step_indices, loss_history, acc_history

# ---------------------------------------------------------------------------
# Main Execution Loop
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running simulation on device: {device}")
    
    # Task configs (Tiers 2-3 level task: 3 pairs, 12 distractors)
    NUM_PAIRS = 3
    NUM_DISTRACTORS = 12
    STEPS = 2000
    
    # Variant configurations
    # Base Config (78k parameters target size)
    # d_model=64, n_layers=2, n_heads=2, d_ff=96
    cfg_base = RionConfig(
        vocab_size=100,
        context_length=128,
        n_layers=2,
        n_heads=2,
        d_model=64,
        d_ff=96,
    )
    
    # Large Config for Variant D (104k parameters)
    # d_model=64, n_layers=2, n_heads=2, d_ff=128
    cfg_large = RionConfig(
        vocab_size=100,
        context_length=128,
        n_layers=2,
        n_heads=2,
        d_model=64,
        d_ff=128,
    )
    
    results = {}
    
    # Run the 5 comparisons
    # 1. Variant A: From Scratch (78k)
    steps, loss_a, acc_a = run_training_variant("From Scratch (78k)", cfg_base, NUM_PAIRS, NUM_DISTRACTORS, steps=STEPS, device=device)
    results["From Scratch (78k)"] = (loss_a, acc_a)
    
    # 2. Variant B: Frozen-Then-Grow (52k -> 78k)
    _, loss_b, acc_b = run_training_variant("Frozen-Then-Grow", cfg_base, NUM_PAIRS, NUM_DISTRACTORS, steps=STEPS, device=device)
    results["Frozen-Then-Grow (52k -> 78k)"] = (loss_b, acc_b)
    
    # 3. Variant C: Plastic Growth (52k -> 78k)
    _, loss_c, acc_c = run_training_variant("Plastic Growth", cfg_base, NUM_PAIRS, NUM_DISTRACTORS, steps=STEPS, device=device)
    results["Plastic Growth (52k -> 78k)"] = (loss_c, acc_c)
    
    # 4. Variant D: Breathe-Cycle (Rewound Regrowth) (104k -> 52k -> 78k)
    _, loss_d_rew, acc_d_rew = run_training_variant("Breathe-Cycle (Rewound)", cfg_large, NUM_PAIRS, NUM_DISTRACTORS, steps=STEPS, device=device, regroup_type="rewound")
    results["Breathe-Cycle (Rewound)"] = (loss_d_rew, acc_d_rew)
    
    # 5. Variant D: Breathe-Cycle (Randomized Regrowth) (104k -> 52k -> 78k)
    _, loss_d_rand, acc_d_rand = run_training_variant("Breathe-Cycle (Randomized)", cfg_large, NUM_PAIRS, NUM_DISTRACTORS, steps=STEPS, device=device, regroup_type="randomized")
    results["Breathe-Cycle (Randomized)"] = (loss_d_rand, acc_d_rand)
    
    # Plot results
    plt.figure(figsize=(12, 5))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Plot formatting for premium dark theme
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    
    # Plot 1: Validation Accuracy vs Steps
    plt.subplot(1, 2, 1)
    colors = {
        "From Scratch (78k)": "#ff7043",
        "Frozen-Then-Grow (52k -> 78k)": "#ab47bc",
        "Plastic Growth (52k -> 78k)": "#26a69a",
        "Breathe-Cycle (Rewound)": "#29b6f6",
        "Breathe-Cycle (Randomized)": "#9ccc65"
    }
    
    for label, (_, acc) in results.items():
        plt.plot(steps, [a * 100 for a in acc], label=label, color=colors[label], linewidth=2.0)
        
    plt.xlabel("Training Steps", fontsize=10, labelpad=8)
    plt.ylabel("Validation State Tracking Accuracy (%)", fontsize=10, labelpad=8)
    plt.title("Rion Trajectory Learning: Validation Accuracy", fontsize=11, fontweight="bold", pad=12)
    plt.ylim(-5, 105)
    plt.legend(loc="lower right", facecolor="#16171d", edgecolor="#2c2d38", fontsize=9)
    
    # Plot 2: Training Loss vs Steps
    plt.subplot(1, 2, 2)
    for label, (loss, _) in results.items():
        plt.plot(steps, loss, label=label, color=colors[label], linewidth=2.0)
        
    plt.xlabel("Training Steps", fontsize=10, labelpad=8)
    plt.ylabel("Training Loss (Cross-Entropy)", fontsize=10, labelpad=8)
    plt.title("Rion Trajectory Learning: Training Loss", fontsize=11, fontweight="bold", pad=12)
    plt.legend(loc="upper right", facecolor="#16171d", edgecolor="#2c2d38", fontsize=9)
    
    plt.tight_layout()
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle33_plasticity_lifecycle.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    print(f"\n=======================================================")
    print(f"   Cycle 33 Simulation Completed Successfully")
    print(f"   Output Plot saved to: {plot_path}")
    print(f"=======================================================\n")

if __name__ == "__main__":
    main()
