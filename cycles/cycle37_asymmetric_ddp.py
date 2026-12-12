import os
import sys
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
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
# Simple synthetic batch generator (associative task style)
# ---------------------------------------------------------------------------
def get_synthetic_batch(batch_size, context_length, device, seed):
    rng = np.random.RandomState(seed)
    x = torch.tensor(rng.randint(0, 100, (batch_size, context_length)), dtype=torch.long, device=device)
    y = torch.tensor(rng.randint(0, 100, (batch_size, context_length)), dtype=torch.long, device=device)
    return x, y

# ---------------------------------------------------------------------------
# Multiprocess Worker for Asymmetric DDP
# ---------------------------------------------------------------------------
def ddp_worker(rank, world_size, model_config, accum_ratio, steps, result_queue, val_batches=None, initial_state_dict=None):
    # Force Gloo to use the exact IPv4 address of the physical interface
    os.environ["GLOO_SOCKET_IFNAME"] = "Ethernet"
    os.environ["TP_SOCKET_IFNAME"] = "Ethernet"
    
    # Initialize process group using Gloo backend over physical Ethernet IP
    dist.init_process_group("gloo", init_method=f"tcp://{os.environ.get('RION_DDP_HOST', '127.0.0.1')}:29505", rank=rank, world_size=world_size)
    
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    
    # Instantiate model and copy parameters deterministically
    model = RionTransformer(model_config).to(device)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)
    
    # Sync initial weights from rank 0 (Gloo on Windows requires CPU tensors)
    with torch.no_grad():
        for p in model.parameters():
            p_cpu = p.cpu()
            dist.broadcast(p_cpu, src=0)
            p.copy_(p_cpu)
        
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    
    local_accum = accum_ratio[rank]
    total_accum = sum(accum_ratio)
    scale = float(local_accum) / float(total_accum)
    
    if val_batches is not None:
        # Correctness verification step: capture gradients at Step 1
        optimizer.zero_grad(set_to_none=True)
        
        # Unequal micro-step accumulation using pre-generated validation batches
        for x_cpu, y_cpu in val_batches:
            x_micro = x_cpu.to(device)
            y_micro = y_cpu.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x_micro, y_micro)
            loss = loss / local_accum  # local scaling
            loss.backward()
            
        # Apply custom proportional gradient scaling
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
                    
        # All-reduce SUM (Gloo on Windows requires CPU tensors)
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    grad_cpu = p.grad.cpu()
                    dist.all_reduce(grad_cpu, op=dist.ReduceOp.SUM)
                    p.grad.copy_(grad_cpu)
                    
        # Store synchronized gradients on rank 0 for verification
        if rank == 0:
            synced_grads = [p.grad.clone().cpu() for p in model.parameters() if p.grad is not None]
            result_queue.put(synced_grads)
        
    # Benchmark step latency
    torch.cuda.synchronize()
    t0 = time.time()
    for s in range(steps):
        optimizer.zero_grad(set_to_none=True)
        # Process micro-steps
        for micro in range(local_accum):
            x_micro, y_micro = get_synthetic_batch(8, 128, device, seed=s * 10 + rank * 5 + micro)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x_micro, y_micro)
            loss = loss / local_accum
            loss.backward()
            
        # Proportional scale
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
                    
        # All-reduce (Gloo on Windows requires CPU tensors)
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    grad_cpu = p.grad.cpu()
                    dist.all_reduce(grad_cpu, op=dist.ReduceOp.SUM)
                    p.grad.copy_(grad_cpu)
                    
        optimizer.step()
        
    torch.cuda.synchronize()
    t1 = time.time()
    
    avg_step_time = (t1 - t0) / steps
    result_queue.put((rank, avg_step_time))
    
    # Cleanup
    dist.destroy_process_group()

# ---------------------------------------------------------------------------
# Single Process Baseline for Correctness Validation
# ---------------------------------------------------------------------------
def run_single_process_baseline(model_config, initial_state_dict, val_batches):
    device = torch.device("cuda:0")
    
    model = RionTransformer(model_config).to(device)
    model.load_state_dict(initial_state_dict)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    
    optimizer.zero_grad(set_to_none=True)
    
    # Forward/backward over all 7 micro-steps (effective batch = 7)
    for x_cpu, y_cpu in val_batches:
        x_micro = x_cpu.to(device)
        y_micro = y_cpu.to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x_micro, y_micro)
        loss = loss / 7.0  # divided by global total batch size
        loss.backward()
        
    baseline_grads = [p.grad.clone().cpu() for p in model.parameters() if p.grad is not None]
    return baseline_grads

# ---------------------------------------------------------------------------
# Latency Benchmarks for Single-GPU and Homogeneous DDP Baselines
# ---------------------------------------------------------------------------
def run_benchmark_baselines(model_config, steps):
    latencies = {}
    
    # 1. Single GPU 5070 Ti (7 accum steps)
    print("\nBenchmarking Single GPU 5070 Ti (7 accumulation steps)...")
    device = torch.device("cuda:0")
    model = RionTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    
    torch.cuda.synchronize()
    t0 = time.time()
    for s in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(7):
            x, y = get_synthetic_batch(8, 128, device, seed=s + 10)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss = loss / 7
            loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    latencies["Single 5070 Ti"] = (time.time() - t0) / steps
    del model, optimizer
    torch.cuda.empty_cache()
    
    # 2. Single GPU Blackwell (7 accum steps)
    print("Benchmarking Single GPU Blackwell (7 accumulation steps)...")
    device = torch.device("cuda:1")
    model = RionTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    
    torch.cuda.synchronize()
    t0 = time.time()
    for s in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(7):
            x, y = get_synthetic_batch(8, 128, device, seed=s + 10)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss = loss / 7
            loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    latencies["Single Blackwell"] = (time.time() - t0) / steps
    del model, optimizer
    torch.cuda.empty_cache()
    
    return latencies

# ---------------------------------------------------------------------------
# Main coordinator
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Force CUDA to see both GPUs in the expected order
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_UUIDS[0]},{GPU_UUIDS[1]}"
    mp.set_start_method("spawn", force=True)
    
    # Use 5M parameter config for training test speed
    model_config = RionConfig(
        vocab_size=100,
        context_length=128,
        n_layers=3,
        n_heads=3,
        d_model=192,
        d_ff=512,
    )
    
    # Instantiate a dummy model to capture initial weights for correctness checks
    dummy_model = RionTransformer(model_config)
    initial_state_dict = copy.deepcopy(dummy_model.state_dict())
    del dummy_model
    
    print("=== Phase 1: Gradient Equivalence Verification ===")
    
    # Pre-generate 7 validation micro-batches on CPU
    val_batches = []
    for micro in range(7):
        x, y = get_synthetic_batch(4, 128, device="cpu", seed=100 + micro)
        val_batches.append((x, y))
        
    val_batches_rank0 = val_batches[0:5]
    val_batches_rank1 = val_batches[5:7]
    
    # Launch asymmetric DDP workers for correctness check
    result_queue = mp.Queue()
    world_size = 2
    steps = 15
    
    p0 = mp.Process(target=ddp_worker, args=(0, world_size, model_config, (5, 2), steps, result_queue, val_batches_rank0, initial_state_dict))
    p1 = mp.Process(target=ddp_worker, args=(1, world_size, model_config, (5, 2), steps, result_queue, val_batches_rank1, initial_state_dict))
    
    p0.start()
    p1.start()
    
    # Fetch synced gradients from Rank 0
    synced_grads = result_queue.get()
    
    p0.join()
    p1.join()
    
    # Run Single-Process baseline
    print("Running single-process baseline with batch size 7...")
    baseline_grads = run_single_process_baseline(model_config, initial_state_dict, val_batches)
    
    # Check absolute difference
    max_diff = 0.0
    for sg, bg in zip(synced_grads, baseline_grads):
        diff = torch.abs(sg - bg).max().item()
        if diff > max_diff:
            max_diff = diff
            
    print(f"\nGradient Correctness Check:")
    print(f"  Maximum Absolute Gradient Difference: {max_diff:.8e}")
    if max_diff < 1e-5:
        print("  [SUCCESS] Asymmetric DDP gradient scaling matches single-process math exactly!")
    else:
        print("  [WARNING] Gradient discrepancy found! Review scaling formulations.")
        
    print("\n=== Phase 2: Performance Latency Benchmarks ===")
    
    # Run Single-GPU baselines
    baselines = run_benchmark_baselines(model_config, steps)
    
    # Run Asymmetric DDP (5:2)
    print("Benchmarking Asymmetric DDP (5 micro-steps on 5070 Ti, 2 on Blackwell)...")
    p0 = mp.Process(target=ddp_worker, args=(0, world_size, model_config, (5, 2), steps, result_queue, None, None))
    p1 = mp.Process(target=ddp_worker, args=(1, world_size, model_config, (5, 2), steps, result_queue, None, None))
    p0.start()
    p1.start()
    
    # Retrieve step times
    times = {}
    for _ in range(2):
        rank, t = result_queue.get()
        times[rank] = t
    p0.join()
    p1.join()
    
    asym_ddp_time = max(times.values())
    print(f"Asymmetric DDP Time per global step: {asym_ddp_time:.4f}s")
    
    # Run Homogeneous DDP (4:4)
    print("Benchmarking Homogeneous DDP (4 micro-steps on both GPUs)...")
    p0 = mp.Process(target=ddp_worker, args=(0, world_size, model_config, (4, 4), steps, result_queue, None, None))
    p1 = mp.Process(target=ddp_worker, args=(1, world_size, model_config, (4, 4), steps, result_queue, None, None))
    p0.start()
    p1.start()
    
    times_hom = {}
    for _ in range(2):
        rank, t = result_queue.get()
        times_hom[rank] = t
    p0.join()
    p1.join()
    
    hom_ddp_time = max(times_hom.values())
    print(f"Homogeneous DDP Time per global step: {hom_ddp_time:.4f}s")
    
    # Save latency comparison results to plot
    labels = ["Single Blackwell", "Homogeneous DDP (4:4)", "Single 5070 Ti", "Asymmetric DDP (5:2)"]
    step_times = [baselines["Single Blackwell"], hom_ddp_time, baselines["Single 5070 Ti"], asym_ddp_time]
    
    plt.figure(figsize=(8, 5))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Premium Dark Theme
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    
    colors = ["#ab47bc", "#e57373", "#29b6f6", "#26a69a"]
    bars = plt.bar(labels, step_times, color=colors, width=0.5, edgecolor="#2c2d38")
    
    plt.ylabel("Time per Global Step (seconds)", fontsize=10, labelpad=8)
    plt.title("Cycle 37: Asymmetric Load Balancing Latency Comparison", fontsize=11, fontweight="bold", pad=12)
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}s", ha='center', va='bottom', fontsize=9, fontweight="bold")
        
    plt.ylim(0, max(step_times) * 1.2)
    plt.tight_layout()
    
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle37_asymmetric_ddp.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    print(f"\n=======================================================")
    print(f"   Cycle 37 Simulation Completed Successfully")
    print(f"   Throughput acceleration compared to Homogeneous: {hom_ddp_time / asym_ddp_time:.2f}x")
    print(f"   Output Plot saved to: {plot_path}")
    print(f"=======================================================\n")
