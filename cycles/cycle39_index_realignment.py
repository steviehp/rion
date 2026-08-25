import os
import sys
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Add project root to python path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

from src.rion_transformer import RionConfig, RionTransformer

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

# ---------------------------------------------------------------------------
# Synthetic Batch Generator (Shifted pattern)
# ---------------------------------------------------------------------------
def get_pattern_batch(batch_size, context_length, device, seed):
    rng = np.random.RandomState(seed)
    x = torch.tensor(rng.randint(0, 99, (batch_size, context_length)), dtype=torch.long, device=device)
    y = (x + 1) % 100
    return x, y

def get_last_hidden_states(model, x):
    # Pass through token embedding and dropout
    h = model.emb_dropout(model.tok_emb(x))
    
    # Pass through blocks (skipping final norm)
    rope_freqs = model.rope_freqs
    for block in model.blocks:
        h, _ = block(h, rope_freqs)
        
    # Return sequence mean over the sequence length as the key vector
    return h.mean(dim=1)

# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Run on RTX 5070 Ti (GPU 0) as it is idle and clean
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUIDS[0]
    
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    
    print(f"=======================================================")
    print(f"   Executing Cycle 39 Index Realignment Sweeps on:")
    print(f"   {torch.cuda.get_device_name(0)}")
    print(f"=======================================================\n")
    
    # Model config (1.3M parameters)
    model_config = RionConfig(
        vocab_size=100,
        context_length=128,
        n_layers=3,
        n_heads=3,
        d_model=192,
        d_ff=512,
    )
    
    # Generate identical initial model state on CPU
    torch.manual_seed(42)
    base_model = RionTransformer(model_config)
    initial_state_dict = copy.deepcopy(base_model.state_dict())
    
    # ---------------------------------------------------------------------------
    # Pre-generate Datastore and Anchor Sets on CPU, then move to GPU
    # ---------------------------------------------------------------------------
    print("Generating database and anchor sets...")
    db_size = 300
    anchor_size = 1000
    
    # Database sequences
    db_x, db_y = get_pattern_batch(db_size, 128, device="cpu", seed=1000)
    # Anchor sequences
    anchor_x, anchor_y = get_pattern_batch(anchor_size, 128, device="cpu", seed=2000)
    
    # Move models to GPU to get initial keys
    init_model = RionTransformer(model_config).to(device)
    init_model.load_state_dict(initial_state_dict)
    init_model.eval()
    
    with torch.no_grad():
        # Keys shape: (db_size, d_model)
        db_keys_step0 = get_last_hidden_states(init_model, db_x.to(device)).cpu()
        # Anchor keys shape: (anchor_size, d_model)
        anchor_keys_step0 = get_last_hidden_states(init_model, anchor_x.to(device)).cpu()
        
    del init_model
    torch.cuda.empty_cache()
    
    # ---------------------------------------------------------------------------
    # Training Loop Configurations
    # ---------------------------------------------------------------------------
    variants = ["Variant A (No Alignment)", "Variant B (Periodic Re-indexing)", "Variant C (Linear Projection)"]
    
    recall_curves = {v: [] for v in variants}
    sim_curves = {v: [] for v in variants}
    loss_curves = {v: [] for v in variants}
    
    total_steps = 120
    eval_interval = 10
    
    for variant in variants:
        print(f"\nTraining {variant}...")
        
        # Load fresh weights
        model = RionTransformer(model_config).to(device)
        model.load_state_dict(initial_state_dict)
        model.train()
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        
        # Copy original datastore keys
        db_keys = db_keys_step0.clone().to(device)
        db_keys_step0_gpu = db_keys_step0.clone().to(device)
        anchor_keys_target = anchor_keys_step0.clone().to(device)
        
        # For Variant C, instantiate a linear projection layer (no bias, initialized as identity)
        if variant == "Variant C (Linear Projection)":
            projection = nn.Linear(model_config.d_model, model_config.d_model, bias=False).to(device)
            with torch.no_grad():
                projection.weight.copy_(torch.eye(model_config.d_model, device=device))
            proj_optimizer = torch.optim.AdamW(projection.parameters(), lr=1e-2)
        else:
            projection = None
            
        for step in range(total_steps):
            optimizer.zero_grad(set_to_none=True)
            x, y = get_pattern_batch(16, 128, device, seed=step * 50)
            
            # --- Retrieval-Augmented Forward Pass ---
            # Extract live hidden states (queries)
            # Shape: (batch_size, d_model)
            q_live = get_last_hidden_states(model, x)
            
            if variant == "Variant C (Linear Projection)":
                # Align queries using projection layer
                q_aligned = projection(q_live)
            else:
                q_aligned = q_live
                
            # Perform exact kNN search against db_keys on GPU
            # Normalize vectors for cosine similarity
            q_norm = F.normalize(q_aligned, p=2, dim=1)
            keys_norm = F.normalize(db_keys, p=2, dim=1)
            # Cosine similarities matrix: (batch_size, db_size)
            cos_sims = torch.mm(q_norm, keys_norm.t())
            
            # Retrieve top-k (k=5) nearest neighbors
            # topk_values, topk_indices = torch.topk(cos_sims, k=5, dim=1)
            
            # Normal forward pass on target
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, loss = model(x, y)
                
            # Backpropagation
            loss.backward()
            optimizer.step()
            
            # --- Variant-Specific Alignment Updates ---
            if variant == "Variant B (Periodic Re-indexing)" and (step + 1) % 30 == 0:
                # Update datastore keys using current model
                model.eval()
                with torch.no_grad():
                    db_keys = get_last_hidden_states(model, db_x.to(device))
                model.train()
                print(f"  [Step {step+1}] Re-indexed database keys.")
                
            elif variant == "Variant C (Linear Projection)":
                # Train the projection layer using the anchor set
                # Freeze model parameters during projection update
                model.eval()
                for p in model.parameters():
                    p.requires_grad = False
                projection.train()
                
                # Perform 3 local optimization steps to realign projection
                with torch.no_grad():
                    h_anchor_live = get_last_hidden_states(model, anchor_x.to(device))
                for _ in range(3):
                    proj_optimizer.zero_grad()
                    h_anchor_projected = projection(h_anchor_live)
                    proj_loss = F.mse_loss(h_anchor_projected, anchor_keys_target)
                    proj_loss.backward()
                    proj_optimizer.step()
                    
                # Unfreeze model parameters
                for p in model.parameters():
                    p.requires_grad = True
                model.train()
                
            # --- Evaluation ---
            if step % eval_interval == 0 or step == total_steps - 1:
                model.eval()
                with torch.no_grad():
                    # We evaluate retrieval Recall@5 on the database sequences
                    h_db = get_last_hidden_states(model, db_x.to(device))
                    
                    if variant == "Variant C (Linear Projection)":
                        h_db_eval = projection(h_db)
                    else:
                        h_db_eval = h_db
                        
                    # 1. Cosine similarity of matching pairs compared to step 0 (measures representation drift)
                    h_db_norm = F.normalize(h_db_eval, p=2, dim=1)
                    target_norm = F.normalize(db_keys_step0_gpu, p=2, dim=1)
                    sims_drift = torch.mm(h_db_norm, target_norm.t())
                    avg_sim = torch.diagonal(sims_drift).mean().item()
                    
                    # 2. Recall@5 against the active database keys (db_keys)
                    active_keys_norm = F.normalize(db_keys, p=2, dim=1)
                    sims_retrieval = torch.mm(h_db_norm, active_keys_norm.t())
                    
                    top5_indices = torch.topk(sims_retrieval, k=5, dim=1).indices
                    correct_retrievals = 0
                    for i in range(db_size):
                        if i in top5_indices[i]:
                            correct_retrievals += 1
                    recall_5 = float(correct_retrievals) / db_size
                    
                    recall_curves[variant].append(recall_5)
                    sim_curves[variant].append(avg_sim)
                    loss_curves[variant].append(loss.item())
                    
                model.train()
                
        print(f"  Completed. Final Recall@5: {recall_curves[variant][-1]*100:.1f}%, CosSim: {sim_curves[variant][-1]:.4f}")
        
        # Clean up memory
        del model, optimizer, db_keys, db_keys_step0_gpu, anchor_keys_target
        if projection is not None:
            del projection, proj_optimizer
        torch.cuda.empty_cache()
        
    # ---------------------------------------------------------------------------
    # Generating Figures
    # ---------------------------------------------------------------------------
    print("\n--- Generating Plots ---")
    x_steps = np.arange(0, total_steps, eval_interval)
    if len(x_steps) < len(recall_curves[variants[0]]):
        x_steps = np.append(x_steps, total_steps - 1)
        
    # Plot 1: Retrieval Recall@5
    plt.figure(figsize=(9, 5))
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    plt.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    
    colors = {
        "Variant A (No Alignment)": "#e57373",        # Red
        "Variant B (Periodic Re-indexing)": "#29b6f6",  # Blue
        "Variant C (Linear Projection)": "#ab47bc"    # Purple
    }
    
    for variant in variants:
        plt.plot(x_steps, np.array(recall_curves[variant]) * 100.0, 
                 label=variant, color=colors[variant], linewidth=2.5, marker='o', markersize=4)
        
    plt.xlabel("Training Step", fontsize=10, labelpad=8)
    plt.ylabel("Retrieval Recall@5 (%)", fontsize=10, labelpad=8)
    plt.title("Cycle 39: kNN Retrieval Recall under Index Drift", fontsize=11, fontweight="bold", pad=12)
    plt.legend(frameon=True, facecolor='#16171d', edgecolor='#2c2d38')
    plt.ylim(-5, 105)
    plt.tight_layout()
    
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    recall_plot_path = os.path.join(plot_dir, "cycle39_index_drift_recall.png")
    plt.savefig(recall_plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    # Plot 2: Cosine Similarity & Loss
    plt.figure(figsize=(9, 5))
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    plt.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    
    for variant in variants:
        plt.plot(x_steps, sim_curves[variant], 
                 label=variant, color=colors[variant], linewidth=2.5, marker='s', markersize=4)
        
    plt.xlabel("Training Step", fontsize=10, labelpad=8)
    plt.ylabel("Query-to-Key Cosine Similarity", fontsize=10, labelpad=8)
    plt.title("Cycle 39: Representation Alignment Decay (Index Drift)", fontsize=11, fontweight="bold", pad=12)
    plt.legend(frameon=True, facecolor='#16171d', edgecolor='#2c2d38')
    plt.ylim(-0.05, 1.05)
    plt.tight_layout()
    
    sim_plot_path = os.path.join(plot_dir, "cycle39_index_drift_similarity.png")
    plt.savefig(sim_plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    print(f"\n=======================================================")
    print(f"   Cycle 39 Realignment Completed Successfully")
    print(f"   No Alignment Final Recall@5: {recall_curves[variants[0]][-1]*100:.1f}%")
    print(f"   Re-indexing Final Recall@5: {recall_curves[variants[1]][-1]*100:.1f}%")
    print(f"   Projection Final Recall@5: {recall_curves[variants[2]][-1]*100:.1f}%")
    print(f"   Recall Plot saved to: {recall_plot_path}")
    print(f"   Similarity Plot saved to: {sim_plot_path}")
    print(f"=======================================================\n")
