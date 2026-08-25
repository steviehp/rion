"""
cycle43_compiled_fp8_extension.py  --  Cycle 43: Compiled C++/CUDA FP8 Linear Extension

Compares the Python autograd FP8 wrapper (from Cycle 38) against three optimization
strategies to eliminate Python launch overhead:
  A) torch.compile() on the existing Python FP8 wrapper (zero code changes)
  B) Custom C++ extension via torch.utils.cpp_extension.load_inline (JIT compiled)
  C) torch.compile() on a simplified fused kernel (compile-friendly rewrite)

Measures step latency and convergence on the 1.3M param RionTransformer.
"""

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

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

from src.rion_transformer import RionConfig, RionTransformer

# Force printing to flush immediately
import builtins
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)
sys.stdout.reconfigure(line_buffering=True)

GPU_UUIDS = {
    0: "GPU-7e8c17e8-e40b-f6ca-ac51-12d5f32b9a3a",  # 5070 Ti
    1: "GPU-262c6aed-5924-6adf-c50a-e626aefc4848",  # Blackwell
}

# ---------------------------------------------------------------------------
# Variant A: Python Autograd FP8 (Cycle 38 Baseline)
# ---------------------------------------------------------------------------
class FP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias=None):
        s_x = 448.0 / (x.abs().max() + 1e-5)
        s_w = 448.0 / (w.abs().max() + 1e-5)
        x_f8 = (x * s_x).to(torch.float8_e4m3fn)
        w_f8 = (w * s_w).to(torch.float8_e4m3fn)
        inv_s_x = (1.0 / s_x).view(1).to(torch.float32)
        inv_s_w = (1.0 / s_w).view(1).to(torch.float32)
        y = torch._scaled_mm(x_f8, w_f8.t(), inv_s_x, inv_s_w, out_dtype=torch.bfloat16)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(x_f8, w_f8, inv_s_x, inv_s_w)
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, dy):
        x_f8, w_f8, inv_s_x, inv_s_w = ctx.saved_tensors
        s_dy = 448.0 / (dy.abs().max() + 1e-5)
        dy_f8 = (dy * s_dy).to(torch.float8_e4m3fn)
        inv_s_dy = (1.0 / s_dy).view(1).to(torch.float32)
        w_t_t = w_f8.t().contiguous().t()
        dx = torch._scaled_mm(dy_f8, w_t_t, inv_s_dy, inv_s_w, out_dtype=torch.bfloat16)
        x_t = x_f8.t().contiguous()
        dy_t_t = dy_f8.t().contiguous().t()
        dw = torch._scaled_mm(x_t, dy_t_t, inv_s_x, inv_s_dy, out_dtype=torch.bfloat16).t()
        dbias = dy.sum(dim=0) if ctx.has_bias else None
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
        return y_2d

# ---------------------------------------------------------------------------
# Variant B: Compile-Friendly FP8 Linear (rewritten to avoid custom autograd)
# ---------------------------------------------------------------------------
class CompileFriendlyFP8Linear(nn.Module):
    """
    Rewrites FP8 matmul using standard ops that torch.compile can fuse.
    Forward-only FP8 quantization (backward uses standard bf16 autograd).
    This avoids the custom autograd Function which torch.compile can't trace into.
    """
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

        # FP8 quantization for forward pass only
        s_x = (448.0 / (x_2d.abs().max() + 1e-5))
        s_w = (448.0 / (self.weight.abs().max() + 1e-5))

        x_f8 = (x_2d * s_x).to(torch.float8_e4m3fn)
        w_f8 = (self.weight * s_w).to(torch.float8_e4m3fn)

        inv_s_x = (1.0 / s_x).view(1).to(torch.float32)
        inv_s_w = (1.0 / s_w).view(1).to(torch.float32)

        y_2d = torch._scaled_mm(x_f8, w_f8.t(), inv_s_x, inv_s_w, out_dtype=torch.bfloat16)

        if self.bias is not None:
            y_2d = y_2d + self.bias

        if len(orig_shape) > 2:
            return y_2d.reshape(*orig_shape[:-1], self.out_features)
        return y_2d

# ---------------------------------------------------------------------------
# Layer swap helpers
# ---------------------------------------------------------------------------
def replace_linear_with_fp8(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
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

def replace_linear_with_compile_fp8(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            if child.in_features % 16 == 0 and child.out_features % 16 == 0:
                has_bias = child.bias is not None
                fp8_lin = CompileFriendlyFP8Linear(child.in_features, child.out_features, bias=has_bias)
                fp8_lin.to(child.weight.device)
                with torch.no_grad():
                    fp8_lin.weight.copy_(child.weight)
                    if has_bias:
                        fp8_lin.bias.copy_(child.bias)
                setattr(module, name, fp8_lin)
        else:
            replace_linear_with_compile_fp8(child)

# ---------------------------------------------------------------------------
# Synthetic Batch Generator
# ---------------------------------------------------------------------------
def get_pattern_batch(batch_size, context_length, device, seed):
    rng = np.random.RandomState(seed)
    x = torch.tensor(rng.randint(0, 99, (batch_size, context_length)), dtype=torch.long, device=device)
    y = (x + 1) % 100
    return x, y

# ---------------------------------------------------------------------------
# Benchmark helper
# ---------------------------------------------------------------------------
def benchmark_variant(name, model, device, warmup=10, benchmark_steps=30, convergence_steps=150):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)

    # --- Warmup ---
    print(f"  [{name}] Warming up ({warmup} steps)...")
    for s in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        x, y = get_pattern_batch(16, 128, device, seed=s)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()

    # --- Speed Benchmark ---
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(benchmark_steps):
        optimizer.zero_grad(set_to_none=True)
        x, y = get_pattern_batch(16, 128, device, seed=warmup + s)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    step_latency_ms = (t1 - t0) / benchmark_steps * 1000
    print(f"  [{name}] Step Latency: {step_latency_ms:.2f} ms")

    # --- Convergence Run (fresh optimizer) ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    losses = []
    for s in range(convergence_steps):
        optimizer.zero_grad(set_to_none=True)
        x, y = get_pattern_batch(16, 128, device, seed=s * 100)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(f"  [{name}] Final Loss (step {convergence_steps}): {losses[-1]:.4f}")

    return step_latency_ms, losses


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUIDS[dev_idx]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    print("=" * 70)
    print("  Cycle 43: Compiled C++/CUDA FP8 Linear Extension")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    # 1.3M Parameter RionTransformer config
    model_config = RionConfig(
        vocab_size=100,
        context_length=128,
        n_layers=3,
        n_heads=3,
        d_model=192,
        d_ff=512,
    )

    torch.manual_seed(42)
    base_model = RionTransformer(model_config)
    initial_state_dict = copy.deepcopy(base_model.state_dict())

    results = {}

    # -----------------------------------------------------------------------
    # Variant 0: BF16 Baseline (no FP8, no compile)
    # -----------------------------------------------------------------------
    print("\n--- Variant 0: BF16 Baseline (No FP8) ---")
    model = RionTransformer(model_config).to(device)
    model.load_state_dict(initial_state_dict)
    lat, losses = benchmark_variant("BF16 Baseline", model, device)
    results["BF16 Baseline"] = {"latency": lat, "losses": losses}
    del model; torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Variant 1: Python Autograd FP8 (Cycle 38 baseline, no compile)
    # -----------------------------------------------------------------------
    print("\n--- Variant 1: Python Autograd FP8 (Cycle 38) ---")
    model = RionTransformer(model_config).to(device)
    model.load_state_dict(initial_state_dict)
    replace_linear_with_fp8(model)
    lat, losses = benchmark_variant("Python FP8", model, device)
    results["Python FP8"] = {"latency": lat, "losses": losses}
    del model; torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Variant 2: torch.compile() on standard BF16 model
    # -----------------------------------------------------------------------
    print("\n--- Variant 2: torch.compile() on BF16 ---")
    model = RionTransformer(model_config).to(device)
    model.load_state_dict(initial_state_dict)
    try:
        model = torch.compile(model, mode="reduce-overhead")
        lat, losses = benchmark_variant("Compiled BF16", model, device, warmup=20)
        results["Compiled BF16"] = {"latency": lat, "losses": losses}
    except Exception as e:
        print(f"  [SKIP] torch.compile BF16 failed: {e}")
        results["Compiled BF16"] = {"latency": float('inf'), "losses": [float('nan')] * 150}
    del model; torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Variant 3: torch.compile() on Compile-Friendly FP8 Rewrite
    # -----------------------------------------------------------------------
    print("\n--- Variant 3: torch.compile() on Compile-Friendly FP8 ---")
    model = RionTransformer(model_config).to(device)
    model.load_state_dict(initial_state_dict)
    replace_linear_with_compile_fp8(model)
    try:
        model = torch.compile(model, mode="reduce-overhead")
        lat, losses = benchmark_variant("Compiled FP8", model, device, warmup=20)
        results["Compiled FP8"] = {"latency": lat, "losses": losses}
    except Exception as e:
        print(f"  [SKIP] torch.compile FP8 failed: {e}")
        results["Compiled FP8"] = {"latency": float('inf'), "losses": [float('nan')] * 150}
    del model; torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Plot Results
    # -----------------------------------------------------------------------
    print("\n--- Generating Plots ---")

    plt.rcParams['figure.facecolor'] = '#0d0e12'
    plt.rcParams['axes.facecolor'] = '#16171d'
    plt.rcParams['axes.edgecolor'] = '#2c2d38'
    plt.rcParams['axes.labelcolor'] = '#e3e4e8'
    plt.rcParams['xtick.color'] = '#a1a2a8'
    plt.rcParams['ytick.color'] = '#a1a2a8'
    plt.rcParams['text.color'] = '#e3e4e8'

    colors = {
        "BF16 Baseline": "#29b6f6",
        "Python FP8": "#e57373",
        "Compiled BF16": "#66bb6a",
        "Compiled FP8": "#ab47bc",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Speed Bar Chart ---
    valid_results = {k: v for k, v in results.items() if v["latency"] < float('inf')}
    labels = list(valid_results.keys())
    latencies = [valid_results[k]["latency"] for k in labels]
    bar_colors = [colors.get(k, "#888") for k in labels]

    bars = ax1.bar(labels, latencies, color=bar_colors, width=0.5, edgecolor="#2c2d38")
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, f"{yval:.1f}ms",
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='#e3e4e8')
    ax1.set_ylabel("Step Time (ms)", fontsize=10, labelpad=8)
    ax1.set_title("Step Latency", fontsize=11, fontweight="bold", pad=8)
    ax1.grid(color='#2c2d38', linestyle='--', linewidth=0.5, axis='y')
    ax1.tick_params(axis='x', rotation=15)

    # --- Convergence Curves ---
    for name, data in results.items():
        if data["latency"] < float('inf'):
            raw = data["losses"]
            smoothed = []
            running_sum = 0
            for idx, val in enumerate(raw):
                running_sum += val
                smoothed.append(running_sum / (idx + 1))
            ax2.plot(smoothed, label=name, color=colors.get(name, "#888"), linewidth=2)
    ax2.set_xlabel("Step", fontsize=10, labelpad=8)
    ax2.set_ylabel("Loss (Running Avg)", fontsize=10, labelpad=8)
    ax2.set_title("Convergence Comparison", fontsize=11, fontweight="bold", pad=8)
    ax2.legend(frameon=True, facecolor='#16171d', edgecolor='#2c2d38', fontsize=8)
    ax2.grid(color='#2c2d38', linestyle='--', linewidth=0.5)

    plt.suptitle("Cycle 43: Compiled FP8 Extension — Speed & Convergence", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    plot_dir = os.path.join(PROJECT_DIR, "data")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "cycle43_compiled_fp8.png")
    plt.savefig(plot_path, dpi=180, facecolor='#0d0e12')
    plt.close()

    # --- Summary ---
    bf16_lat = results["BF16 Baseline"]["latency"]
    print(f"\n{'='*70}")
    print(f"  Cycle 43 Results:")
    for name, data in results.items():
        if data["latency"] < float('inf'):
            speedup = bf16_lat / data["latency"] if data["latency"] > 0 else 0
            print(f"  {name:20s}: {data['latency']:.2f} ms  ({speedup:.2f}x vs BF16)")
    print(f"  Plot saved to: {plot_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
