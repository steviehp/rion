"""
cycle50_pcie_gloo_benchmark.py  --  Cycle 50: PCIe / Gloo Sync Micro-Benchmark (Q4.2)

Measures the real cost of one asymmetric-DDP gradient synchronization between
the RTX 5070 Ti and the RTX PRO 2000 Blackwell, using the CPU-routed Gloo
pattern validated in Cycle 37 (GPU -> CPU -> all_reduce -> CPU -> GPU).

Tensor sizes mirror the real workloads:
    500M fp32 grads : 2.07 GB     (the Q4.2 analysis predicts ~1.0 s/sync)
    500M bf16 grads : 1.03 GB     (mitigation 1: communicate bf16)
    125M fp32 grads : 0.55 GB     (reference)

Decision rule (vs. ~5.6 s of compute per optimizer step at accum 16):
    sync overhead < ~20%  ->  asymmetric DDP worth splicing into the 500M run
    sync overhead > ~30%  ->  stay single-GPU until WSL2/NCCL

Run on YOUR machine while the GPUs are idle (needs both cards visible):
    python cycles/cycle50_pcie_gloo_benchmark.py
Outputs: data/cycle50_pcie_gloo_results.json
"""

import os
import sys
import json
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIZES = {
    "500M_fp32": (517_000_000, torch.float32),
    "500M_bf16": (517_000_000, torch.bfloat16),
    "125M_fp32": (138_000_000, torch.float32),
}
ITERS = 5
WARMUP = 2


def worker(rank, world, results_path):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29571"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    dev = torch.device(f"cuda:{rank}")
    name = torch.cuda.get_device_name(dev)
    print(f"[rank {rank}] {name}", flush=True)

    results = {}
    for label, (numel, dtype) in SIZES.items():
        g = torch.randn(numel, dtype=torch.float32).to(dtype).to(dev)
        cpu_buf = torch.empty(numel, dtype=dtype, pin_memory=True)
        times = []
        for it in range(WARMUP + ITERS):
            torch.cuda.synchronize(dev)
            dist.barrier()
            t0 = time.perf_counter()
            cpu_buf.copy_(g)                      # D2H
            dist.all_reduce(cpu_buf)              # Gloo over CPU
            g.copy_(cpu_buf, non_blocking=True)   # H2D
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            if it >= WARMUP:
                times.append(dt)
        mean = sum(times) / len(times)
        gb = numel * g.element_size() / 1e9
        if rank == 0:
            results[label] = {"sync_s": round(mean, 3), "size_gb": round(gb, 2),
                              "eff_gbps": round(2 * gb / mean, 2)}
            print(f"  {label:<10} {gb:5.2f} GB  sync {mean:6.3f}s  "
                  f"(effective {2*gb/mean:.2f} GB/s round-trip)", flush=True)
        del g, cpu_buf

    if rank == 0:
        compute_per_step = 5.6  # s, accum 16 x ~0.35s micro-step (adjust to measured)
        for label, r in results.items():
            r["overhead_vs_5.6s_compute"] = round(r["sync_s"] / compute_per_step, 3)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nsaved {results_path}")
        print("Decision rule: <20% overhead -> splice asymmetric DDP into the "
              "500M run; >30% -> stay single-GPU until WSL2/NCCL.")
    dist.destroy_process_group()


def main():
    if torch.cuda.device_count() < 2:
        sys.exit(f"Need both GPUs visible (found {torch.cuda.device_count()}). "
                 f"Unset CUDA_VISIBLE_DEVICES and retry.")
    results_path = os.path.join(HERE, "data", "cycle50_pcie_gloo_results.json")
    mp.spawn(worker, args=(2, results_path), nprocs=2, join=True)


if __name__ == "__main__":
    main()
