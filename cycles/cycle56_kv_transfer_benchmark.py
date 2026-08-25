"""
cycle56_kv_transfer_benchmark.py  --  Cycle 56: GPU<->GPU KV Blob Transfer (futureplans 8F)

Validates the load-bearing claim of the mini-Dynamo plan: direct CUDA copies
between the 5070 Ti and the Blackwell run at PCIe rates, NOT at the 0.43 GB/s
Gloo-TCP rate that killed asymmetric DDP (Cycle 50).

Measures, for KV-blob-sized tensors:
    32 MB  : one retrieved vault chunk's KV at 500M (section 7 KV-cache RAG)
   126 MB  : full 1024-token context KV at 500M (section 8F prefill->decode handoff)

Paths:
   d2d    : tensor.to(other_gpu)            (driver P2P or auto-staged)
   staged : explicit pinned-host bounce      (d2h + h2d, what NIXL-lite would do)
   h2d    : pinned host -> GPU               (reference: NVMe warm-tier load path)

SAFE TO RUN MID-PRETRAIN: allocates <300 MB per GPU, frees immediately.

Run:  python cycles/cycle56_kv_transfer_benchmark.py
Outputs: data/cycle56_kv_transfer_results.json
"""

import os
import json
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIZES_MB = [32, 126]
WARMUP, ITERS = 2, 8


def timed(fn, dev_sync):
    for _ in range(WARMUP):
        fn()
    for d in dev_sync:
        torch.cuda.synchronize(d)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        fn()
    for d in dev_sync:
        torch.cuda.synchronize(d)
    return (time.perf_counter() - t0) / ITERS


def main():
    n = torch.cuda.device_count()
    assert n >= 2, f"need both GPUs visible, found {n}"
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    print(f"GPU0: {names[0]}\nGPU1: {names[1]}", flush=True)
    p2p = torch.cuda.can_device_access_peer(0, 1)
    print(f"P2P access GPU0<->GPU1: {p2p}", flush=True)

    results = {"p2p_supported": p2p, "gpus": names}
    for mb in SIZES_MB:
        numel = mb * 1024 * 1024 // 2          # bf16 = 2 bytes
        a0 = torch.randn(numel, dtype=torch.float32).to(torch.bfloat16).to("cuda:0")
        host = torch.empty(numel, dtype=torch.bfloat16, pin_memory=True)
        dst1 = torch.empty(numel, dtype=torch.bfloat16, device="cuda:1")

        t_d2d = timed(lambda: dst1.copy_(a0, non_blocking=True), [0, 1])

        def staged():
            host.copy_(a0, non_blocking=True)
            torch.cuda.synchronize(0)
            dst1.copy_(host, non_blocking=True)
        t_staged = timed(staged, [0, 1])

        t_h2d = timed(lambda: dst1.copy_(host, non_blocking=True), [1])

        gb = mb / 1024
        r = {
            "d2d_ms": round(t_d2d * 1e3, 2), "d2d_gbps": round(gb / t_d2d, 2),
            "staged_ms": round(t_staged * 1e3, 2), "staged_gbps": round(gb / t_staged, 2),
            "h2d_ms": round(t_h2d * 1e3, 2), "h2d_gbps": round(gb / t_h2d, 2),
        }
        results[f"{mb}MB"] = r
        print(f"\n{mb} MB blob:", flush=True)
        print(f"  direct d2d : {r['d2d_ms']:8.2f} ms   {r['d2d_gbps']:6.2f} GB/s")
        print(f"  staged host: {r['staged_ms']:8.2f} ms   {r['staged_gbps']:6.2f} GB/s")
        print(f"  h2d only   : {r['h2d_ms']:8.2f} ms   {r['h2d_gbps']:6.2f} GB/s", flush=True)
        del a0, host, dst1
        torch.cuda.empty_cache()

    print(f"\nGloo TCP reference (Cycle 50): 0.43 GB/s", flush=True)
    out = os.path.join(HERE, "data", "cycle56_kv_transfer_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
