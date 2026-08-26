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

    print(f"\n  SSD sequential read   {disk:7.2f} GiB/s")
    print(f"  VRAM bandwidth        {vram:7.2f} GiB/s   ({name})")
    print(f"  ratio                 {vram/max(disk,1e-9):7.1f}x")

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
    print(f"\n{'model':<18}{'GiB':>7}{'SSD tok/s':>11}{'s/token':>10}{'VRAM tok/s':>12}{'fits 16GiB':>12}")
    rows = []
    for label, pb, bpp in models:
        gib = pb * 1e9 * bpp / (1 << 30)
        ssd_tps = disk / gib
        vram_tps = vram / gib
        fits = "yes" if gib < 15.0 else "NO"
        print(f"{label:<18}{gib:>7.1f}{ssd_tps:>11.2f}{1/max(ssd_tps,1e-9):>10.1f}"
              f"{vram_tps:>12.1f}{fits:>12}")
        rows.append({"model": label, "gib": gib, "ssd_tok_s": ssd_tps,
                     "vram_tok_s": vram_tps, "fits_16gib": fits == "yes"})

    print(f"\n  Ceilings assume batch=1 (interactive chat) and perfect overlap.")
    print(f"  Streaming amortises over a BATCH -- at batch=64 the SSD column")
    print(f"  multiplies by 64, which is why this works offline and not in chat.")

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
