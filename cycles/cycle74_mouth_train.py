"""
cycle74_mouth_train.py -- Mouth v2: deployable ~10-30M extractor on the REAL RionTransformer.

The capacity-scaled version of the cycle72 task (validated, audited): read a distractor-laden doc,
extract the value bound to each queried entity. cycle72/73 showed NanoRion (d48/L2) is CAPACITY-bound
on robust selective extraction. This trains the real RionTransformer at ~10-30M to test whether that
capacity makes robust extraction emerge -- the gate before moving to real-text (Wikipedia) data.

Same fixed-vocab synthetic task, scaled up (E=40 entities, V=40 values, up to D=8 distractors), trained
on MIXED distractor counts, evaluated per-D for the robustness curve. Loss is masked to the value
positions via the model's own ignore_index=-1 (no custom loss). Build-only here (torch/GPU); the data +
masking are sandbox-verified.

Run:  python cycles/cycle74_mouth_train.py --d-model 512 --layers 8 --heads 8 --steps 8000 --gpu blackwell
"""
import os
import sys
import math
import time
import json
import argparse
import numpy as np


# --- GPU pin before torch import (same scheme as pretrain_500m / finetune_rag) ---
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
    sel = sel or os.environ.get("RION_GPU", "blackwell")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
    except Exception:
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2)) for line in out.strip().splitlines() if line.strip()]
    chosen = (next(((u, n) for idx, u, n in gpus if idx == sel), None) if sel.isdigit()
              else next(((u, n) for idx, u, n in gpus if sel.lower() in n.lower() or sel == u), None))
    if chosen:
        os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
        print(f"[gpu-select] pinned to {chosen[1]} ({chosen[0]})")


# --- synthetic extraction task (cycle72, scaled). Pure numpy -> sandbox-testable. ---
E, Vv, NQ = 40, 40, 3
BOS, SEP, EOS, PAD = 0, 1, 2, 3
ENT0, VAL0 = 4, 4 + E
V = 4 + E + Vv                       # 84
DMAX = 8
MAXDOC = 2 * (NQ + DMAX)             # 22
SEQLEN = 1 + MAXDOC + 1 + 2 * NQ + 1
T = SEQLEN - 1                       # 30
QSTART = 1 + MAXDOC + 1
qpos = [QSTART + 2 * i for i in range(NQ)]   # idx positions whose target is a queried value


def gen_batch(B, D, rng, mix=False):
    """Returns (idx[B,T], targets[B,T], qvals[B,NQ]). targets = -1 except at value positions."""
    seq = np.full((B, SEQLEN), PAD, dtype=np.int64)
    seq[:, 0] = BOS
    qvals = np.zeros((B, NQ), dtype=np.int64)
    for b in range(B):
        Db = rng.integers(0, DMAX + 1) if mix else D
        nent = NQ + Db
        ents = rng.choice(E, nent, replace=False)
        vals = rng.integers(0, Vv, nent)
        pairs = [[ENT0 + ents[i], VAL0 + vals[i]] for i in range(nent)]
        qe = [ENT0 + ents[i] for i in range(NQ)]
        qv = [VAL0 + vals[i] for i in range(NQ)]
        rng.shuffle(pairs)
        doc = [t for pr in pairs for t in pr]
        doc += [PAD] * (MAXDOC - len(doc))
        seq[b, 1:1 + MAXDOC] = doc
        seq[b, 1 + MAXDOC] = SEP
        seq[b, QSTART:QSTART + 2 * NQ] = [t for i in range(NQ) for t in (qe[i], qv[i])]
        seq[b, QSTART + 2 * NQ] = EOS
        qvals[b] = qv
    idx = seq[:, :T]
    nxt = seq[:, 1:SEQLEN]                       # aligned targets (next-token)
    targets = np.full((B, T), -1, dtype=np.int64)
    for p in qpos:
        targets[:, p] = nxt[:, p]                # = the value; everything else stays -1 (ignored)
    return idx, targets, qvals


def self_check(rng, n=200):
    idx, targets, qvals = gen_batch(n, DMAX, rng)
    bad = 0
    for b in range(n):
        # exactly NQ loss positions, and they equal the queried values
        if int((targets[b] != -1).sum()) != NQ:
            bad += 1
        for i, p in enumerate(qpos):
            if targets[b, p] != qvals[b, i]:
                bad += 1
        # the doc must encode each binding (token after the query entity == its value)
        doc = idx[b, 1:1 + MAXDOC]
        for i in range(NQ):
            qe = idx[b, qpos[i]]
            locs = np.where(doc == qe)[0]
            if not (len(locs) == 1 and doc[locs[0] + 1] == qvals[b, i]):
                bad += 1
    return bad


def main():
    _select_gpu()
    import torch
    from src.rion_transformer import RionTransformer, RionConfig

    ap = argparse.ArgumentParser(description="Mouth v2 extraction trainer")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--out", default="checkpoints/mouth-v2")
    ap.add_argument("--gpu", default=None)
    args = ap.parse_args()

    assert self_check(np.random.default_rng(7)) == 0, "data self-check FAILED"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[audit] data self-check PASSED | device {device} | V={V} T={T} qpos={qpos}")

    cfg = RionConfig(vocab_size=V, context_length=T, n_layers=args.layers,
                     n_heads=args.heads, d_model=args.d_model, use_gradient_checkpointing=False)
    model = RionTransformer(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Mouth v2: {params/1e6:.1f}M params ({args.layers}L, {args.d_model}D, {args.heads}H)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 * args.lr + 0.5 * 0.9 * args.lr * (1 + math.cos(math.pi * p))

    @torch.no_grad()
    def evaluate(D):
        model.eval()
        idx, _, qvals = gen_batch(400, D, np.random.default_rng(99 + D))
        x = torch.tensor(idx, dtype=torch.long, device=device)
        logits, _ = model(x)
        preds = torch.stack([logits[:, p, :].argmax(-1) for p in qpos], 1).cpu().numpy()
        model.train()
        per = float((preds == qvals).mean())
        exact = float((preds == qvals).all(1).mean())
        return per, exact

    os.makedirs(args.out, exist_ok=True)
    tr = np.random.default_rng(1234)
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx, targets, _ = gen_batch(args.batch_size, DMAX, tr, mix=True)
        x = torch.tensor(idx, dtype=torch.long, device=device)
        y = torch.tensor(targets, dtype=torch.long, device=device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0:
            print(f"Step {step} | loss {loss.item():.4f} | {step/(time.time()-t0):.1f} it/s")
        if step % args.eval_interval == 0 or step == args.steps:
            row = {f"D{D}": evaluate(D) for D in (0, 2, 4, 8)}
            print("  [eval] " + " | ".join(f"D{D}: per {p:.3f} exact {e:.3f}" for D, (p, e) in
                                           ((int(k[1:]), v) for k, v in row.items())))
            torch.save({"model": model.state_dict(), "config": cfg, "step": step},
                       os.path.join(args.out, "last.pt"))
    print(f"Done. chance per-binding = {1.0/Vv:.3f}. Checkpoint -> {args.out}/last.pt")


if __name__ == "__main__":
    main()
