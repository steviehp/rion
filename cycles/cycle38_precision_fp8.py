import os
import sys
import time
import copy
import math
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
# Custom Autograd and Module for FP8 Linear Layer
# ---------------------------------------------------------------------------
class FP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias=None):
        # x: (M, K) - activation, bf16
        # w: (N, K) - weight, bf16
        
        # Calculate dynamic scaling factors entirely on GPU
        # For e4m3fn, Fmax is 448.0
        s_x = 448.0 / (x.abs().max() + 1e-5)
        s_w = 448.0 / (w.abs().max() + 1e-5)
        
        # Quantize inputs and weights
        x_f8 = (x * s_x).to(torch.float8_e4m3fn)
        w_f8 = (w * s_w).to(torch.float8_e4m3fn)
        
        # Prepare inverse scales as 1-element GPU tensors
        inv_s_x = (1.0 / s_x).view(1).to(torch.float32)
        inv_s_w = (1.0 / s_w).view(1).to(torch.float32)
        
        # Y = X * W^T
        y = torch._scaled_mm(x_f8, w_f8.t(), inv_s_x, inv_s_w, out_dtype=torch.bfloat16)
        
        if bias is not None:
            y = y + bias
            
        # Save for backward pass
        ctx.save_for_backward(x_f8, w_f8, inv_s_x, inv_s_w)
        ctx.has_bias = bias is not None
        
        return y

    @staticmethod
    def backward(ctx, dy):
        # dy: (M, N) - gradient of loss wrt Y, bf16
        x_f8, w_f8, inv_s_x, inv_s_w = ctx.saved_tensors
        
        # Quantize incoming gradients to float8_e4m3fn (Fmax is 448.0)
        s_dy = 448.0 / (dy.abs().max() + 1e-5)
        dy_f8 = (dy * s_dy).to(torch.float8_e4m3fn)
        inv_s_dy = (1.0 / s_dy).view(1).to(torch.float32)
        
        # dx = dy * W -> multiply (M, N) by (N, K) -> result (M, K)
        # cuBLASLt requires the second matrix to be transposed: W = (W^T)^T
        w_t_t = w_f8.t().contiguous().t()
        dx = torch._scaled_mm(dy_f8, w_t_t, inv_s_dy, inv_s_w, out_dtype=torch.bfloat16)
        
        # dw = dy^T * X -> result (N, K)
        # We compute dw^T = x^T * dy -> result (K, N), then transpose back to (N, K)
        # x^T is made contiguous (Row-Major); dy is represented as (dy^T)^T (transposed)
        x_t = x_f8.t().contiguous()
        dy_t_t = dy_f8.t().contiguous().t()
        dw = torch._scaled_mm(x_t, dy_t_t, inv_s_x, inv_s_dy, out_dtype=torch.bfloat16).t()
        
        dbias = None
        if ctx.has_bias:
            dbias = dy.sum(dim=0)
            
        return dx, dw, dbias

class FP8Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        orig_shape = x.shape
        if len(orig_shape) > 2:
            x_2d = x.reshape(-1, orig_shape[-1])
        else:
            x_2d = x
            
        y_2d = FP8LinearFunction.apply(x_2d, self.weight, self.bias)
        
        if len(orig_shape) > 2:
            return y_2d.reshape(*orig_shape[:-1], self.out_features)
        else:
            return y_2d

# Helper to recursively swap Linear layers with FP8Linear
def replace_linear_with_fp8(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            # Only swap if dimensions are multiples of 16 (required by torch._scaled_mm)
            if child.in_features % 16 == 0 and child.out_features % 16 == 0:
                has_bias = child.bias is not None
                fp8_lin = FP8Linear(child.in_features, child.out_features, bias=has_bias)
                fp8_lin.to(child.weight.device)
                with torch.no_grad():
                    fp8_lin.weight.copy_(child.weight)
                    if has_bias:
                        fp8_lin.bias.copy_(child.bias)
                setattr(module, name, fp8_lin)
        else:
            replace_linear_with_fp8(child)

# ---------------------------------------------------------------------------
# Synthetic Batch Generator
# ---------------------------------------------------------------------------
def get_pattern_batch(batch_size, context_length, device, seed):
    rng = np.random.RandomState(seed)
    x = torch.tensor(rng.randint(0, 99, (batch_size, context_length)), dtype=torch.long, device=device)
    # y is shifted by 1 (simple pattern to learn)
    y = (x + 1) % 100
    return x, y

# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # Default to GPU 0 (5070 Ti)
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUIDS[dev_idx]
    
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    
    print(f"=======================================================")
    print(f"   Executing Cycle 38 Precision Sweeps on:")
    print(f"   {torch.cuda.get_device_name(0)}")
    print(f"=======================================================\n")
    
    # 1.3M Parameter RionTransformer config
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
    
    precision_modes = ["fp32", "fp16", "bf16", "bf16_scaled", "fp8"]
    latencies = {}
    loss_curves = {}
    
    warmup_steps = 5
    benchmark_steps = 15
    convergence_steps = 100
    
    for mode in precision_modes:
        print(f"Evaluating precision mode: {mode}...")
        
        # Load fresh weights
        model = RionTransformer(model_config).to(device)
        model.load_state_dict(initial_state_dict)
        
        if mode == "fp8":
            # Swap Linear layers
            replace_linear_with_fp8(model)
            
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        scaler = torch.amp.GradScaler("cuda") if mode in ["fp16", "bf16_scaled"] else None
        
        # --- Speed Benchmark ---
        # Warmup
        for s in range(warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            x, y = get_pattern_batch(16, 128, device, seed=s)
            
            if mode == "fp8":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
            elif mode == "bf16":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
            elif mode == "bf16_scaled":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            elif mode == "fp16":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else: # fp32
                _, loss = model(x, y)
                loss.backward()
                optimizer.step()
                
        torch.cuda.synchronize()
        t0 = time.time()
        for s in range(benchmark_steps):
            optimizer.zero_grad(set_to_none=True)
            x, y = get_pattern_batch(16, 128, device, seed=warmup_steps + s)
            
            if mode == "fp8":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
            elif mode == "bf16":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
            elif mode == "bf16_scaled":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            elif mode == "fp16":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else: # fp32
                _, loss = model(x, y)
                loss.backward()
                optimizer.step()
                
        torch.cuda.synchronize()
        t1 = time.time()
        latencies[mode] = (t1 - t0) / benchmark_steps
        print(f"  Step Latency: {latencies[mode]*1000:.2f} ms")
        
        # --- Convergence Run ---
        # Reload fresh weights to measure starting from exact same point
        model.load_state_dict(initial_state_dict)
        if mode == "fp8":
            replace_linear_with_fp8(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        scaler = torch.amp.GradScaler("cuda") if mode in ["fp16", "bf16_scaled"] else None
        
        losses = []
        for s in range(convergence_steps):
            optimizer.zero_grad(set_to_none=True)
            x, y = get_pattern_batch(16, 128, device, seed=s * 100)
            
            if mode == "fp8":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
            elif mode == "bf16":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
            elif mode == "bf16_scaled":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            elif mode == "fp16":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else: # fp32
                _, loss = model(x, y)
                loss.backward()
                optimizer.step()
                
            losses.append(loss.item())
            
        loss_curves[mode] = losses
        print(f"  Loss after {convergence_steps} steps: {losses[-1]:.4f}")
        
        # Clean up memory
        del model, optimizer, scaler
        torch.cuda.empty_cache()
        
    print("\n--- Generating Benchmark Figures ---")
    
    # 1. Latency Plot
    labels = ["FP32", "FP16\n+Scaler", "BF16", "BF16\n+Scaler", "FP8\n(Custom)"]
    step_times = [latencies["fp32"] * 1000, latencies["fp16"] * 1000, latencies["bf16"] * 1000, latencies["bf16_scaled"] * 1000, latencies["fp8"] * 1000]
    
    plt.figure(figsize=(9, 5))
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    plt.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    
    colors = ["#e57373", "#ffb74d", "#29b6f6", "#26a69a", "#ab47bc"]
    bars = plt.bar(labels, step_times, color=colors, width=0.5, edgecolor="#2c2d38")
    
    plt.ylabel("Step Time (milliseconds)", fontsize=10, labelpad=8)
    plt.title(f"Cycle 38: Precision Latency Comparison ({torch.cuda.get_device_name(0)})", fontsize=11, fontweight="bold", pad=12)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval:.2f}ms", ha='center', va='bottom', fontsize=9, fontweight="bold")
        
    plt.ylim(0, max(step_times) * 1.2)
    plt.tight_layout()
    
    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    speed_plot_path = os.path.join(plot_dir, "cycle38_precision_fp8_speed.png")
    plt.savefig(speed_plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    # 2. Convergence Plot
    plt.figure(figsize=(9, 5))
    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'
    plt.grid(color='#2c2d38', linestyle='--', linewidth=0.5)
    
    modes_legend = {
        "fp32": ("FP32", "#e57373"),
        "fp16": ("FP16 + Scaler", "#ffb74d"),
        "bf16": ("BF16", "#29b6f6"),
        "bf16_scaled": ("BF16 + Scaler", "#26a69a"),
        "fp8": ("FP8 (Custom)", "#ab47bc")
    }
    
    for mode, (label, color) in modes_legend.items():
        # Apply running average smoothing for visualization clarity
        raw = loss_curves[mode]
        smoothed = []
        running_sum = 0
        for idx, val in enumerate(raw):
            running_sum += val
            smoothed.append(running_sum / (idx + 1))
        plt.plot(smoothed, label=label, color=color, linewidth=2)
        
    plt.xlabel("Step", fontsize=10, labelpad=8)
    plt.ylabel("Loss (Running Average)", fontsize=10, labelpad=8)
    plt.title("Cycle 38: Precision Convergence Comparison on Sequence Retrieval", fontsize=11, fontweight="bold", pad=12)
    plt.legend(frameon=True, facecolor='#16171d', edgecolor='#2c2d38')
    plt.tight_layout()
    
    conv_plot_path = os.path.join(plot_dir, "cycle38_precision_fp8_convergence.png")
    plt.savefig(conv_plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()
    
    # Calculate speedups
    fp8_speedup_vs_fp32 = latencies["fp32"] / latencies["fp8"]
    fp8_speedup_vs_bf16 = latencies["bf16"] / latencies["fp8"]
    bf16_scaler_overhead = (latencies["bf16_scaled"] - latencies["bf16"]) / latencies["bf16"] * 100
    
    print(f"\n=======================================================")
    print(f"   Cycle 38 Simulation Completed Successfully")
    print(f"   FP8 Speedup vs FP32: {fp8_speedup_vs_fp32:.2f}x")
    print(f"   FP8 Speedup vs BF16: {fp8_speedup_vs_bf16:.2f}x")
    print(f"   BF16 GradScaler Overhead: {bf16_scaler_overhead:+.2f}%")
    print(f"   Speed Plot saved to: {speed_plot_path}")
    print(f"   Convergence Plot saved to: {conv_plot_path}")
    print(f"=======================================================\n")
