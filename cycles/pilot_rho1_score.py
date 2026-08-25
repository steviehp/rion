"""
pilot_rho1_score.py -- Rho-1 pilot (futureplans 8D): reference-model token scoring.

Scores per-token CE over a random sample of the FineWeb v2 corpus using a COPY
of the live 500M run's best.pt as the reference model (same v2 tokenizer --
the 125M can't be used: it speaks the old TinyStories tokenizer).

Outputs: loss distribution stats, keep-rate analysis (what filtering the
high-loss tail would discard), and decoded excerpts of the worst/best windows
so the Cycle 54 "high-loss tail = unlearnable noise" prediction can be
eyeballed on real data.

Runs on the 5070 Ti; never touches the live checkpoint (copy first):
  Copy-Item checkpoints/rion-500m/best.pt scratch/rho1_ref.pt
  python cycles/pilot_rho1_score.py --gpu 5070
"""

import os
import sys
import json
import math
import time
import argparse

import builtins
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    builtins.print(*args, **kwargs)


# GPU pinning before `import torch` (train_1b.py pattern)
def _select_gpu():
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    sel = None
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            sel = a.split("=", 1)[1]
    if sel is None:
        sel = os.environ.get("RION_GPU", "5070")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True,
        )
    except Exception:
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2))
            for line in out.strip().splitlines() if line.strip()]
    if sel.isdigit():
        chosen = next(((u, n) for idx, u, n in gpus if idx == sel), None)
    else:
        chosen = next(((u, n) for idx, u, n in gpus
                       if sel.lower() in n.lower() or sel == u), None)
    if chosen is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
        print(f"[gpu-select] pinned to {chosen[1]}  ({chosen[0]})")


if __name__ == "__main__":
    _select_gpu()

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig


def main():
    parser = argparse.ArgumentParser(description="Rho-1 pilot: token scoring with 500M reference")
    parser.add_argument("--ckpt", default="scratch/rho1_ref.pt",
                        help="COPY of best.pt (never point at the live file)")
    parser.add_argument("--data", default="data/pretrain_v2")
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--windows", type=int, default=1024, help="ctx-length windows to score")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=54)
    parser.add_argument("--out", default="cycles/results/pilot_rho1_500m_ref.json")
    parser.add_argument("--gpu", type=str, default=None, help="(consumed pre-torch)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    train_mm = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")

    cfg = RionConfig.rion_500m(vocab_size=meta["vocab_size"],
                               use_gradient_checkpointing=False)
    model = RionTransformer(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ref_step = ckpt.get("step", "?")
    print(f"Reference: {args.ckpt} (step {ref_step}, "
          f"val {ckpt.get('val_loss', float('nan')):.4f})")
    model.eval()

    ctx = cfg.context_length
    rng = np.random.default_rng(args.seed)
    starts = rng.integers(0, len(train_mm) - ctx - 1, size=args.windows)

    all_losses = np.empty((args.windows, ctx), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for b0 in range(0, args.windows, args.batch_size):
            ix = starts[b0: b0 + args.batch_size]
            x = np.stack([np.asarray(train_mm[i: i + ctx], dtype=np.int64) for i in ix])
            y = np.stack([np.asarray(train_mm[i + 1: i + ctx + 1], dtype=np.int64) for i in ix])
            x = torch.from_numpy(x).to(device)
            y = torch.from_numpy(y).to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
            per_tok = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), y.view(-1),
                reduction="none", ignore_index=-1,
            ).view(x.size(0), ctx)
            all_losses[b0: b0 + x.size(0)] = per_tok.cpu().numpy()
            if (b0 // args.batch_size) % 16 == 0:
                done = b0 + x.size(0)
                print(f"  scored {done}/{args.windows} windows "
                      f"({done * ctx / (time.time() - t0):,.0f} tok/s)")

    flat = all_losses.ravel()
    n = flat.size
    pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9]
    pct_vals = np.percentile(flat, pcts)

    print(f"\n=== Token loss distribution ({n:,} tokens, ref step {ref_step}) ===")
    print(f"mean {flat.mean():.4f} | std {flat.std():.4f} | "
          f"ppl(mean) {math.exp(flat.mean()):.2f}")
    for p, v in zip(pcts, pct_vals):
        print(f"  p{p:<5} {v:.4f}")

    # Keep-rate analysis: mean loss if the top-(1-k) high-loss tail is dropped.
    print("\n=== Keep-rate analysis (drop highest-loss tail) ===")
    keep_stats = {}
    srt = np.sort(flat)
    for keep in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        kept = srt[: int(n * keep)]
        keep_stats[keep] = {"mean_kept": float(kept.mean()),
                            "cutoff": float(kept[-1])}
        print(f"  keep {keep:.0%}: mean kept-loss {kept.mean():.4f} "
              f"(cutoff {kept[-1]:.2f} nats)")

    # Qualitative: decode worst/best windows -- is the tail actually noise?
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    win_mean = all_losses.mean(axis=1)
    order = np.argsort(win_mean)

    def excerpt(w):
        ids = [int(t) for t in train_mm[starts[w]: starts[w] + 160]]
        txt = sp.Decode(ids).replace("\n", " ")
        return txt[:220]

    print("\n=== 3 WORST windows (highest mean loss) ===")
    for w in order[-3:][::-1]:
        print(f"  [loss {win_mean[w]:.3f}] {excerpt(w)!r}")
    print("\n=== 3 BEST windows (lowest mean loss) ===")
    for w in order[:3]:
        print(f"  [loss {win_mean[w]:.3f}] {excerpt(w)!r}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "ref_ckpt": args.ckpt, "ref_step": ref_step,
            "windows": args.windows, "ctx": ctx, "seed": args.seed,
            "mean": float(flat.mean()), "std": float(flat.std()),
            "percentiles": {str(p): float(v) for p, v in zip(pcts, pct_vals)},
            "keep_rates": {str(k): v for k, v in keep_stats.items()},
            "histogram": {
                "bin_edges": [float(e) for e in np.linspace(0, 15, 31)],
                "counts": [int(c) for c in
                           np.histogram(flat, bins=np.linspace(0, 15, 31))[0]],
                "overflow_gt15": int((flat > 15).sum()),
            },
        }, f, indent=2)
    print(f"\nResults -> {args.out}")


if __name__ == "__main__":
    main()
