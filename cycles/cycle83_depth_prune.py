"""
cycle83_depth_prune.py -- the SLIM half of the Breathe Cycle, along the depth axis.

grow_rion.py handles Grow (24L -> 66L with identity blocks). This is Prune: rank
transformer blocks by how much work they actually do, drop the idlest, and
measure what that costs. Together they test the project's C_learn >> C_store
thesis -- find the circuit in a big model, then house it in a small one.

IMPORTANCE METRIC. Per block, the angular distance between its input and its
output hidden state:

    importance(i) = mean over tokens of  1 - cos( x_in , x_out )

A block whose output points the same direction as its input barely moved the
residual stream, so removing it costs little. This is the ShortGPT/layer-collapse
criterion, and it is measured on real data rather than assumed from position.

WHY THIS IS SELF-VALIDATING HERE. On checkpoints/rion-4b/grown.pt the 42 inserted
blocks are EXACT identities -- grow_rion zeroes their attn.out_proj and
ffn.down_proj, so both residual branches emit exactly 0. Therefore:

  * their importance must measure ~0, far below the 24 original blocks, and
  * pruning exactly those 42 must be LOSSLESS -- it precisely reverses the
    deepen step.

If the metric cannot recover a partition we constructed by hand, it cannot be
trusted on a healed model either. That is the acceptance test, not a vibe check.

Usage:
  python cycles/cycle83_depth_prune.py --selftest
  python cycles/cycle83_depth_prune.py --model 4b --ckpt checkpoints/rion-4b/grown.pt \
      --dtype bf16 --prune-levels 0,6,12,24,42
"""
import os
import sys
import json
import argparse

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import torch
import torch.nn as nn

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)
from src.rion_transformer import RionTransformer, RionConfig, cast_params_


# ---------------------------------------------------------------------------
# importance
# ---------------------------------------------------------------------------

@torch.no_grad()
def block_importance(model, batches, device):
    """mean(1 - cos(x_in, x_out)) per block, accumulated over batches."""
    n = len(model.blocks)
    total = torch.zeros(n, dtype=torch.float64)
    seen = 0
    store = {}

    def mk_hook(i):
        def hook(_mod, inp, out):
            x_in = inp[0]
            x_out = out[0] if isinstance(out, tuple) else out
            cs = torch.nn.functional.cosine_similarity(
                x_in.float(), x_out.float(), dim=-1)      # (B, T)
            store[i] = (1.0 - cs).mean().item()
        return hook

    handles = [b.register_forward_hook(mk_hook(i)) for i, b in enumerate(model.blocks)]
    try:
        for x in batches:
            store.clear()
            model(x.to(device))
            for i in range(n):
                total[i] += store.get(i, 0.0)
            seen += 1
    finally:
        for h in handles:
            h.remove()
    return (total / max(seen, 1)).tolist()


def prune_to(model, keep_idx):
    """Rebuild blocks to `keep_idx` (forward iterates self.blocks, so this is all
    that is required). Returns the original ModuleList so the caller can restore."""
    original = model.blocks
    model.blocks = nn.ModuleList([original[i] for i in keep_idx])
    model.config.n_layers = len(keep_idx)
    return original


@torch.no_grad()
def eval_loss(model, batches, device):
    tot, n = 0.0, 0
    for x in batches:
        x = x.to(device)
        _, loss = model(x[:, :-1].contiguous(), x[:, 1:].contiguous())
        tot += float(loss)
        n += 1
    return tot / max(n, 1)


# ---------------------------------------------------------------------------
# selftest: can the metric recover a partition we built by hand?
# ---------------------------------------------------------------------------

def selftest():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = RionConfig(n_layers=8, n_heads=4, d_model=64, d_ff=256,
                     vocab_size=256, context_length=64)
    model = RionTransformer(cfg).to(dev)

    # Train briefly on a LEARNABLE pattern first. An untrained transformer emits
    # near-uniform logits (loss ~= log(vocab)), so no block affects the loss and
    # the negative control below cannot fail even when it should -- the metric
    # would look valid on a model where nothing matters.
    def make(n):
        s = torch.arange(n * 33).reshape(n, 33) % 256
        return s.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(80):
        s = make(8)
        opt.zero_grad(set_to_none=True)
        _, loss = model(s[:, :-1].contiguous(), s[:, 1:].contiguous())
        loss.backward()
        opt.step()
    model.eval()
    print(f"  trained tiny model to loss {loss.detach().item():.4f} "
          f"(from ~{np.log(256):.2f} uniform)")

    # Make blocks 1,3,5,7 exact identities, exactly as grow_rion does.
    identity = [1, 3, 5, 7]
    for i in identity:
        torch.nn.init.zeros_(model.blocks[i].attn.out_proj.weight)
        torch.nn.init.zeros_(model.blocks[i].ffn.down_proj.weight)

    batches = [make(2)[:, :32] for _ in range(4)]
    imp = block_importance(model, batches, dev)
    print("  importance:", " ".join(f"{v:.4f}" for v in imp))

    for i in identity:
        assert imp[i] < 1e-6, f"identity block {i} scored {imp[i]}, expected ~0"
    real = [imp[i] for i in range(8) if i not in identity]
    assert min(real) > 1e-4, f"a real block scored ~0: {real}"
    print(f"  [selftest] identity blocks {identity} all < 1e-6; "
          f"real blocks min {min(real):.4f}")

    ranked = sorted(range(8), key=lambda i: imp[i])
    assert set(ranked[:4]) == set(identity), f"ranking picked {ranked[:4]}"
    print("  [selftest] ranking recovers the hand-built partition")

    # pruning the identities must be lossless
    before = eval_loss(model, batches, dev)
    keep = [i for i in range(8) if i not in identity]
    orig = prune_to(model, keep)
    after = eval_loss(model, batches, dev)
    model.blocks, model.config.n_layers = orig, 8
    print(f"  [selftest] loss before {before:.6f} -> after pruning 4 identities {after:.6f} "
          f"(delta {abs(after-before):.2e})")
    assert abs(after - before) < 1e-4, f"identity prune changed loss by {after-before}"

    # and pruning the BUSIEST block must hurt -- proves the test can fail
    busiest = max(range(8), key=lambda i: imp[i])
    orig = prune_to(model, [i for i in range(8) if i != busiest])
    hurt = eval_loss(model, batches, dev)
    model.blocks, model.config.n_layers = orig, 8
    print(f"  [selftest] pruning the BUSIEST block instead: {hurt:.6f} "
          f"(delta {abs(hurt-before):.2e})")
    assert abs(hurt - before) > 1e-2, "pruning a real block was free -- metric is meaningless"
    print("  [selftest] ALL PASS")


# ---------------------------------------------------------------------------

def load_batches(path, n, seq, seed):
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(mm) - seq - 1, size=n)
    return [torch.from_numpy(np.stack([mm[i:i + seq].astype(np.int64)]))
            for i in ix]


def main():
    ap = argparse.ArgumentParser(description="Breathe Cycle: depth pruning")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="4b")
    ap.add_argument("--ckpt", default="checkpoints/rion-4b/grown.pt")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16"])
    ap.add_argument("--data", default="data/pretrain_v2/val.bin")
    ap.add_argument("--n-batches", type=int, default=12)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--prune-levels", default="0,6,12,24,42",
                    help="comma-separated counts of blocks to drop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}")

    cfg = getattr(RionConfig, f"rion_{args.model}")()
    model = RionTransformer(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    if args.dtype == "bf16":
        cast_params_(model, torch.bfloat16)
    model.eval().to(device)
    del ck

    batches = load_batches(args.data, args.n_batches, args.seq, args.seed)
    print(f"Measuring block importance over {len(batches)} x {args.seq}-token batches ...")
    imp = block_importance(model, batches, device)

    order = sorted(range(len(imp)), key=lambda i: imp[i])
    print(f"\n== per-block importance (1 - cos(in, out)) ==")
    for i, v in enumerate(imp):
        bar = "#" * min(40, int(v * 200))
        print(f"  block {i:>2}  {v:.5f}  {bar}")
    print(f"\n  idlest 10 blocks: {order[:10]}")
    print(f"  busiest 5 blocks: {order[-5:]}")
    near_zero = [i for i, v in enumerate(imp) if v < 1e-6]
    print(f"  blocks measuring ~0 (identity): {len(near_zero)}"
          + (f" -> {near_zero}" if near_zero else ""))

    levels = [int(x) for x in args.prune_levels.split(",") if x.strip()]
    rows = []
    print(f"\n== prune sweep ==")
    print(f"{'dropped':>8}{'layers':>8}{'params':>14}{'val loss':>11}{'ppl':>9}  delta")
    base = None
    for k in levels:
        keep = sorted(order[k:])
        orig = prune_to(model, keep)
        loss = eval_loss(model, batches, device)
        seen, n_par = set(), 0
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p)); n_par += p.numel()
        model.blocks, model.config.n_layers = orig, len(imp)
        if base is None:
            base = loss
        d = loss - base
        print(f"{k:>8}{len(keep):>8}{n_par/1e6:>12.1f}M{loss:>11.4f}"
              f"{min(np.exp(loss), 9e5):>9.2f}  {d:+.4f}")
        rows.append({"dropped": k, "layers": len(keep), "params": n_par,
                     "loss": loss, "delta": d, "kept": keep})

    out = args.out or f"results/cycle83_prune_{os.path.basename(os.path.dirname(args.ckpt))}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"ckpt": args.ckpt, "importance": imp, "order": order, "sweep": rows},
              open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
