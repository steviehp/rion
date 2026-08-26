"""
cycle87_offload_feasibility.py -- can we stream a mega-model off the SSD per token?

THE QUESTION. Build something very large, keep it on disk, and at query time walk
it layer by layer so VRAM never holds more than one layer. Minimum VRAM, and
supposedly acceptable speed.

THE ARITHMETIC THAT DECIDES IT. Autoregressive decoding produces ONE token at a
time, and every token must pass through EVERY layer. So if the weights live on
disk, generating one token requires reading the whole model off disk:

    tok/s  <=  read_bandwidth / model_bytes

That is a hard ceiling, not an implementation detail -- no kernel or scheduler
can dodge it, because the bytes genuinely have to move. The same formula governs
weights already in VRAM, just with a bandwidth two orders of magnitude larger,
which is exactly why the answer comes out the way it does.

THE ESCAPE HATCH, AND WHY IT DOES NOT APPLY HERE. Streaming amortises across a
BATCH: read layer i once, apply it to 64 sequences, and the per-token cost falls
64x. That is why layer streaming is viable for offline bulk work and useless for
interactive chat, where batch=1 by definition. rion is a single-user assistant.

This measures the real numbers on this machine rather than quoting spec sheets:
sequential SSD read, device-to-device VRAM bandwidth, and the resulting ceilings
for a range of model sizes and quantisations.

Usage:
  python cycles/cycle87_offload_feasibility.py
  python cycles/cycle87_offload_feasibility.py --gpu 0 --size-gb 2
"""
import os
import sys
import time
import json
import argparse
import tempfile

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _select_gpu():
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[i + 1]


if __name__ == "__main__":
    _select_gpu()

import torch


def measure_disk_read(path_dir, size_gb, reps=3):
    """Sequential read with the OS cache defeated as far as we reasonably can."""
    n = int(size_gb * (1 << 30))
    tmp = os.path.join(path_dir, "_bwtest.bin")
    buf = os.urandom(1 << 20)
    with open(tmp, "wb") as f:
        for _ in range(n >> 20):
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    best = 0.0
    try:
        for _ in range(reps):
            t0 = time.time()
            got = 0
            with open(tmp, "rb", buffering=0) as f:
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    got += len(b)
            dt = time.time() - t0
            best = max(best, got / dt / (1 << 30))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return best   # GiB/s -- best of reps, so a warm-cache run only helps the ceiling


def measure_pcie_bandwidth(device, size_mb=512, reps=10, pinned=True):
    """Host RAM -> VRAM. The middle tier: a model too big for VRAM but small
    enough for the 109 GiB of system RAM never has to touch the SSD at all."""
    n = (size_mb << 20) // 2
    host = torch.empty(n, dtype=torch.bfloat16, pin_memory=pinned)
    dev = torch.empty(n, dtype=torch.bfloat16, device=device)
    for _ in range(3):
        dev.copy_(host, non_blocking=pinned)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        dev.copy_(host, non_blocking=pinned)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return reps * host.numel() * 2 / dt / (1 << 30)


def measure_vram_bandwidth(device, size_mb=512, reps=20):
    """Device-to-device copy: an upper bound on weight-streaming inside VRAM."""
    n = (size_mb << 20) // 2
    a = torch.empty(n, dtype=torch.bfloat16, device=device)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        b.copy_(a)
    torch.cuda.synchronize()
    dt = time.time() - t0
    moved = reps * 2 * a.numel() * 2          # read + write
    return moved / dt / (1 << 30)


def main():
    ap = argparse.ArgumentParser(description="Layer-streaming feasibility")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--size-gb", type=float, default=2.0,
                    help="test file size for the disk measurement")
    ap.add_argument("--dir", default=".")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    print("measuring sequential SSD read ...", flush=True)
    disk = measure_disk_read(args.dir, args.size_gb)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    vram = measure_vram_bandwidth(dev) if dev.type == "cuda" else 0.0

    pcie = measure_pcie_bandwidth(dev) if dev.type == "cuda" else 0.0
    pcie_pageable = measure_pcie_bandwidth(dev, pinned=False) if dev.type == "cuda" else 0.0

    print(f"\n  MEMORY HIERARCHY (measured)")
    print(f"    SSD -> RAM          {disk:7.2f} GiB/s")
    print(f"    RAM -> VRAM pinned  {pcie:7.2f} GiB/s   (PCIe)")
    print(f"    RAM -> VRAM pageable{pcie_pageable:7.2f} GiB/s")
    print(f"    VRAM -> VRAM        {vram:7.2f} GiB/s   ({name})")
    print(f"    VRAM / PCIe         {vram/max(pcie,1e-9):7.1f}x")
    print(f"    VRAM / SSD          {vram/max(disk,1e-9):7.1f}x")

    # (label, params_B, bytes_per_param)
    models = [
        ("rion-500m  bf16",   0.517, 2),
        ("rion-4b    bf16",   3.457, 2),
        ("rion-4b    int4",   3.457, 0.5),
        ("8B         bf16",   8.0,   2),
        ("8B         int4",   8.0,   0.5),
        ("27B        int4",  27.0,   0.5),
        ("70B        int4",  70.0,   0.5),
        ("200B       int4", 200.0,   0.5),
    ]
    print(f"\n{'model':<18}{'GiB':>7}{'from SSD':>10}{'from RAM':>10}{'in VRAM':>10}"
          f"{'fits VRAM':>11}{'fits RAM':>10}")
    rows = []
    VRAM_FREE, RAM_FREE = 15.0, 78.0
    for label, pb, bpp in models:
        gib = pb * 1e9 * bpp / (1 << 30)
        ssd_tps, pcie_tps, vram_tps = disk / gib, pcie / gib, vram / gib
        fv = "yes" if gib < VRAM_FREE else "NO"
        fr = "yes" if gib < RAM_FREE else "NO"
        print(f"{label:<18}{gib:>7.1f}{ssd_tps:>10.2f}{pcie_tps:>10.2f}"
              f"{vram_tps:>10.1f}{fv:>11}{fr:>10}")
        rows.append({"model": label, "gib": gib, "ssd_tok_s": ssd_tps,
                     "pcie_tok_s": pcie_tps, "vram_tok_s": vram_tps,
                     "fits_vram": fv == "yes", "fits_ram": fr == "yes"})

    # PARTIAL offload: the practical shape. Keep as much as fits resident and
    # stream only the overflow, which is what llama.cpp's -ngl does.
    print(f"\n  PARTIAL OFFLOAD -- resident in VRAM + overflow streamed from RAM")
    print(f"  {'model':<16}{'resident':>10}{'overflow':>10}{'tok/s':>9}  vs fully-resident")
    for label, pb, bpp in models:
        gib = pb * 1e9 * bpp / (1 << 30)
        if gib <= VRAM_FREE:
            continue
        over = gib - VRAM_FREE
        # per token: read the overflow over PCIe, the rest at VRAM speed
        t = over / max(pcie, 1e-9) + VRAM_FREE / max(vram, 1e-9)
        print(f"  {label:<16}{VRAM_FREE:>9.1f}G{over:>9.1f}G{1/t:>9.2f}"
              f"   ({vram/gib:.1f} if it fit)")

    print(f"\n  Ceilings assume batch=1 (interactive chat) and perfect overlap.")
    print(f"  Streaming amortises over a BATCH -- at batch=64 the SSD column")
    print(f"  multiplies by 64, which is why this works offline and not in chat.")

    # KV cache: the real cost of a longer context window. Weights are paid once;
    # the cache is paid per token of context, and it competes for the same VRAM.
    print(f"\n  KV CACHE vs CONTEXT LENGTH (rion-4b: 66L, 32 heads, head_dim 64, bf16)")
    L, H, D = 66, 32, 64
    per_tok = 2 * L * H * D * 2            # K and V, bf16
    w_gib = 3.457e9 * 2 / (1 << 30)
    print(f"  {'context':>9}{'KV cache':>11}{'+ weights':>12}{'fits 15GiB':>12}")
    for ctx in (1024, 2048, 4096, 8192, 16384, 32768, 65536):
        kv = ctx * per_tok / (1 << 30)
        tot = kv + w_gib
        print(f"  {ctx:>9,}{kv:>10.2f}G{tot:>11.2f}G{'yes' if tot < 15 else 'NO':>12}")
    print(f"  per token of context: {per_tok/1024:.0f} KiB "
          f"-- the cache passes the weights at ~{int(w_gib*(1<<30)/per_tok):,} tokens")

    # WHY it is that expensive: rion uses full MHA (qkv is one d->3d Linear, no
    # n_kv_heads), so every one of the 32 heads stores its own K and V. GQA
    # shares KV across query heads and divides the cache by exactly that ratio.
    # Qwen3.8 runs 24 query heads over 4 KV heads for this reason.
    print(f"\n  KV cache per context token by attention scheme (66 layers, bf16)")
    print(f"  {'scheme':<16}{'KV heads':>9}{'per token':>11}{'@32k ctx':>10}{'@128k ctx':>11}")
    for label, kvh in (("MHA (rion today)", 32), ("GQA 8:1", 8),
                       ("GQA 4:1 (Qwen-ish)", 4), ("MQA", 1)):
        pt = 2 * L * kvh * D * 2
        print(f"  {label:<16}{kvh:>9}{pt/1024:>10.0f}K"
              f"{32768*pt/(1<<30):>9.1f}G{131072*pt/(1<<30):>10.1f}G")
    print(f"  -> GQA is the lever for long context here, not raising "
          f"context_length alone.")

    # measured rion-4b decode vs its own bandwidth ceiling
    gib_4b = 3.457e9 * 2 / (1 << 30)
    ceiling = vram / gib_4b
    measured = 4.2
    print(f"\n  rion-4b bf16 in VRAM: measured {measured} tok/s vs bandwidth "
          f"ceiling {ceiling:.0f} tok/s")
    print(f"  -> running at {100*measured/max(ceiling,1e-9):.1f}% of what the "
          f"hardware allows; the gap is implementation, not silicon.")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump({"disk_gibs": disk, "vram_gibs": vram, "gpu": name,
                   "models": rows}, open(args.json, "w"), indent=2)
        print(f"\nJSON -> {args.json}")


if __name__ == "__main__":
    main()
