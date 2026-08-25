"""
cycle55_early_exit_acceptance.py  --  Cycle 55: Early-Exit Acceptance Rates (futureplans 8A)

Go/no-go measurement for SELF-SPECULATIVE DECODING on Rion: can the model's
own early layers serve as a draft model, with full depth as the verifier?

Method (logit lens on the trained 125M):
  1. Forward val sequences once, collecting the hidden state after EVERY layer.
  2. Apply final_norm + lm_head (tied) to each intermediate state -> per-layer
     next-token predictions.
  3. Acceptance proxy per layer k: fraction of positions where layer k's top-1
     equals layer 12's top-1 (the verifier would accept the draft).
  4. Entropy gating check: acceptance conditioned on layer-k entropy quartiles.
     If low-entropy tokens are accepted far more often, an entropy threshold
     (Cycle 34 machinery) picks WHICH tokens to draft -- the core mechanism.
  5. Naive speedup estimate per (k, gamma=1): tokens/full-pass = 1 + accept,
     cost = 1 + k/12  ->  speedup = (1 + a) / (1 + k/12).

Runs on the 5070 Ti (the Blackwell is pretraining). ~1 minute.

Run:  python cycles/cycle55_early_exit_acceptance.py --gpu 5070
Outputs: data/cycle55_early_exit_results.json
"""

import os
import sys
import json
import argparse

# GPU selection before torch import (default: 5070 Ti -- Blackwell is busy)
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
    sel = sel or "5070"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True)
    except Exception:
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2))
            for line in out.strip().splitlines() if line.strip()]
    chosen = next(((u, n) for idx, u, n in gpus
                   if sel.lower() in n.lower() or sel == u or sel == idx), None)
    if chosen:
        os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
        print(f"[gpu-select] pinned to {chosen[1]}", flush=True)


if __name__ == "__main__":
    _select_gpu()

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)
from src.rion_transformer import RionTransformer, RionConfig


@torch.no_grad()
def layer_logits(model, x):
    """Forward once, return list of logits after each layer (logit lens)."""
    h = model.emb_dropout(model.tok_emb(x))
    outs = []
    for block in model.blocks:
        h, _ = block(h, model.rope_freqs, past_key_value=None, start_pos=0)
        outs.append(model.lm_head(model.final_norm(h)))
    return outs  # L tensors of (B, T, V)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/rion-125m/best.pt")
    parser.add_argument("--val-tokens", default="data/tinystories/val_tokens.pt")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--gpu", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'})",
          flush=True)

    cfg = RionConfig.rion_125m(vocab_size=32000)
    model = RionTransformer(cfg)
    ckpt = torch.load(os.path.join(HERE, args.ckpt), map_location="cpu",
                      weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval().to(device)
    L = cfg.n_layers
    print(f"Loaded 125M ({L} layers)", flush=True)

    tokens = torch.load(os.path.join(HERE, args.val_tokens), weights_only=True)
    g = torch.Generator().manual_seed(42)

    n_tok = 0
    agree = torch.zeros(L)
    ent_sum = torch.zeros(L)
    # entropy-quartile-conditioned agreement, per layer: 4 buckets
    q_agree = torch.zeros(L, 4)
    q_count = torch.zeros(L, 4)

    for b in range(args.batches):
        ix = torch.randint(0, len(tokens) - args.seq_len - 1,
                           (args.batch_size,), generator=g)
        x = torch.stack([tokens[i:i + args.seq_len] for i in ix]).long().to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) \
                if device.type == "cuda" else torch.no_grad():
            outs = layer_logits(model, x)
        final_top1 = outs[-1].float().argmax(-1)           # (B, T)
        for k in range(L):
            logits_k = outs[k].float()
            p = F.softmax(logits_k, dim=-1)
            ent = -(p * (p + 1e-12).log()).sum(-1)         # (B, T)
            top1_k = logits_k.argmax(-1)
            ok = (top1_k == final_top1).float()
            agree[k] += ok.sum().item()
            ent_sum[k] += ent.sum().item()
            # quartiles within this batch
            qs = torch.quantile(ent.flatten(), torch.tensor([0.25, 0.5, 0.75],
                                                            device=ent.device))
            bucket = torch.bucketize(ent.flatten(), qs)    # 0..3
            for q in range(4):
                m = bucket == q
                q_agree[k, q] += ok.flatten()[m].sum().item()
                q_count[k, q] += m.sum().item()
        n_tok += x.numel()
        print(f"batch {b + 1}/{args.batches} done", flush=True)

    agree /= n_tok
    ent_sum /= n_tok
    qa = (q_agree / q_count.clamp(min=1)).tolist()

    print(f"\n{'layer':>5} {'accept':>8} {'entropy':>8} {'spdup(g=1)':>10} "
          f"{'acc@lowH':>9} {'acc@highH':>9}")
    results = {}
    for k in range(L):
        a = agree[k].item()
        speed = (1 + a) / (1 + (k + 1) / L)
        print(f"{k + 1:>5} {a:>8.3f} {ent_sum[k].item():>8.3f} {speed:>10.2f} "
              f"{qa[k][0]:>9.3f} {qa[k][3]:>9.3f}", flush=True)
        results[f"layer_{k + 1}"] = {
            "accept": round(a, 4),
            "mean_entropy": round(ent_sum[k].item(), 4),
            "naive_speedup_g1": round(speed, 3),
            "accept_lowest_entropy_quartile": round(qa[k][0], 4),
            "accept_highest_entropy_quartile": round(qa[k][3], 4),
        }

    out = os.path.join(HERE, "data", "cycle55_early_exit_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out}", flush=True)


if __name__ == "__main__":
    main()
