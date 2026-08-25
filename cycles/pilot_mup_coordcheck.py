"""
pilot_mup_coordcheck.py -- muP pilot (futureplans 8C): coordinate check.

Question: does muP parametrization keep activation/logit scales width-stable
on the Rion architecture, where standard parametrization (SP) does not?
If yes, LR tuned at small width provably transfers to 500M/1B (no more
"6e-4 -> 2.5e-4 -> 2e-4 by feel").

Method (Yang et al. coordinate check): train a few steps at widths
256/512/1024 (head_dim fixed at 64, vary n_heads; depth fixed at 4),
record mean |activation| at probe points. PASS = muP curves flat across
width while SP grows.

muP mapping used here (NO changes to src/rion_transformer.py):
  - hidden matrices (qkv, out_proj, gate/up/down): init *= sqrt(d0/d),
    Adam lr *= d0/d
  - embedding (tied with lm_head): init/lr unchanged (O(1)); the output
    role is handled by a d0/d logit multiplier (forward hook on lm_head).
    NOTE: weight tying makes this the practical-workaround variant of muP;
    untying emb/head is the cleaner route for a v3 pretrain.
  - attention: head_dim constant across widths -> no change needed.

Run:  python cycles/pilot_mup_coordcheck.py --gpu 5070
"""

import os
import sys
import json
import math
import argparse

import builtins
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    builtins.print(*args, **kwargs)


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

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

HIDDEN_SUFFIXES = ("attn.qkv.weight", "attn.out_proj.weight",
                   "ffn.gate_proj.weight", "ffn.up_proj.weight",
                   "ffn.down_proj.weight")


def is_hidden(name):
    return any(name.endswith(s) for s in HIDDEN_SUFFIXES)


def build_model(width, n_layers, vocab, ctx, mode, d0, device):
    cfg = RionConfig(n_layers=n_layers, n_heads=width // 64, d_model=width,
                     context_length=ctx, vocab_size=vocab,
                     use_gradient_checkpointing=False)
    model = RionTransformer(cfg).to(device)
    if mode == "mup":
        ratio = d0 / width
        with torch.no_grad():
            for name, p in model.named_parameters():
                if is_hidden(name):
                    p.mul_(math.sqrt(ratio))   # preserves residual /sqrt(2L) pattern
        model.lm_head.register_forward_hook(lambda m, i, o: o * ratio)
    return model


def make_optimizer(model, mode, base_lr, d0, width):
    if mode == "sp":
        return torch.optim.AdamW(model.parameters(), lr=base_lr,
                                 betas=(0.9, 0.95), weight_decay=0.0)
    ratio = d0 / width
    hidden, rest = [], []
    for name, p in model.named_parameters():
        (hidden if is_hidden(name) else rest).append(p)
    return torch.optim.AdamW(
        [{"params": rest, "lr": base_lr},
         {"params": hidden, "lr": base_lr * ratio}],
        betas=(0.9, 0.95), weight_decay=0.0)


def run_one(mode, width, args, batches, device, d0):
    torch.manual_seed(args.seed)
    model = build_model(width, args.layers, args.vocab, args.ctx, mode, d0, device)
    opt = make_optimizer(model, mode, args.base_lr, d0, width)

    probes = {}  # name -> list over steps of mean |act|
    handles = []

    def probe(name):
        def hook(m, i, o):
            t = o[0] if isinstance(o, tuple) else o
            probes.setdefault(name, []).append(t.detach().abs().mean().item())
        return hook

    handles.append(model.tok_emb.register_forward_hook(probe("emb_out")))
    mid = len(model.blocks) // 2
    handles.append(model.blocks[mid].register_forward_hook(probe("block_mid_out")))
    handles.append(model.final_norm.register_forward_hook(probe("prehead")))
    handles.append(model.lm_head.register_forward_hook(probe("logits")))  # after mup mult (registered later)

    losses = []
    model.train()
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    for h in handles:
        h.remove()
    del model, opt
    torch.cuda.empty_cache()
    return {"losses": losses, "probes": {k: v for k, v in probes.items()}}


def main():
    parser = argparse.ArgumentParser(description="muP coordinate check on RionTransformer")
    parser.add_argument("--data", default="data/pretrain_v2")
    parser.add_argument("--widths", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--ctx", type=int, default=256)
    parser.add_argument("--vocab", type=int, default=32000)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-lr", type=float, default=6e-3)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--out", default="cycles/results/pilot_mup_coordcheck.json")
    parser.add_argument("--gpu", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | widths {args.widths} | {args.steps} steps | "
          f"base_lr {args.base_lr}")

    mm = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(args.seed)
    batches = []
    for _ in range(args.steps):
        ix = rng.integers(0, len(mm) - args.ctx - 1, size=args.batch_size)
        x = np.stack([np.asarray(mm[i: i + args.ctx], dtype=np.int64) for i in ix])
        y = np.stack([np.asarray(mm[i + 1: i + args.ctx + 1], dtype=np.int64) for i in ix])
        batches.append((torch.from_numpy(x), torch.from_numpy(y)))

    d0 = min(args.widths)
    results = {}
    for mode in ("sp", "mup"):
        for w in args.widths:
            print(f"\n--- {mode.upper()} width {w} ---")
            results[f"{mode}_{w}"] = run_one(mode, w, args, batches, device, d0)
            print(f"  loss: {results[f'{mode}_{w}']['losses'][0]:.3f} -> "
                  f"{results[f'{mode}_{w}']['losses'][-1]:.3f}")

    # Report: |act| at final step vs width, per probe, per mode.
    print(f"\n=== Coordinate check: mean |activation| at step {args.steps} ===")
    print("(PASS = mup row ~flat across width; SP typically grows)")
    verdict = {}
    for probe in ("emb_out", "block_mid_out", "prehead", "logits"):
        print(f"\n  {probe}:")
        for mode in ("sp", "mup"):
            vals = [results[f"{mode}_{w}"]["probes"][probe][-1] for w in args.widths]
            ratio = vals[-1] / vals[0] if vals[0] > 0 else float("inf")
            wr = args.widths[-1] / args.widths[0]
            print(f"    {mode:4s}: " +
                  "  ".join(f"{w}:{v:.4f}" for w, v in zip(args.widths, vals)) +
                  f"   (x{ratio:.2f} over x{wr:.0f} width)")
            verdict[f"{probe}_{mode}_ratio"] = ratio

    mup_ok = all(0.33 < verdict[f"{p}_mup_ratio"] < 3.0
                 for p in ("block_mid_out", "prehead", "logits"))
    print(f"\nVERDICT: muP coordinate check {'PASS' if mup_ok else 'FAIL'} "
          f"(stability band 0.33-3.0x across {args.widths[0]}->{args.widths[-1]})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "verdict": verdict, "pass": bool(mup_ok),
                   "results": results}, f, indent=2)
    print(f"Results -> {args.out}")


if __name__ == "__main__":
    main()
