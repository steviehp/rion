"""
finetune_rag.py  --  Fine-tune Rion-125M into a RAG/chat assistant.

Loads the pretrained TinyStories checkpoint and fine-tunes on the SFT mix
built by cycles/prepare_rag_data.py (SQuAD + Dolly + TinyStories replay).
Loss is masked to assistant-answer tokens (mask value -1, matching the
model's internal ignore_index).

Features (matching train_1b.py conventions):
  - GPU pinning by name/UUID before torch import (--gpu, default 'blackwell')
  - BFloat16 autocast, gradient accumulation, warmup + cosine LR decay
  - Periodic eval on held-out SQuAD val, best/final checkpointing
  - Generation samples during training

Usage:
  python cycles/prepare_rag_data.py            # once, builds data/rag_sft/
  python cycles/finetune_rag.py                # fine-tune from best.pt
  python cycles/finetune_rag.py --steps 6000 --ckpt checkpoints/rion-125m/best.pt
"""

import os
import sys
import math
import time
import json
import argparse

# Make prints flush immediately (useful when piped through run.py)
import builtins
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    builtins.print(*args, **kwargs)


# ---------------------------------------------------------------------------
# GPU selection — must run before `import torch` (same scheme as train_1b.py)
# ---------------------------------------------------------------------------
def _select_gpu():
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    # Parse --gpu BEFORE consulting the environment: an explicit flag must win.
    # This used to return early whenever CUDA_VISIBLE_DEVICES was set, silently
    # ignoring --gpu and sending the run wherever the shell pointed. This
    # machine's profile exports CUDA_VISIBLE_DEVICES=1 -- the RTX PRO 2000 that
    # desktop apps hold at ~15.9/16.3 GiB -- so `--gpu 5070` was a no-op and a
    # run could crawl (or OOM) on the wrong card for days before anyone noticed.
    sel = None
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            sel = a.split("=", 1)[1]
    preset = os.environ.get("CUDA_VISIBLE_DEVICES")
    if preset and sel is None:
        print(f"[gpu-select] honoring preset CUDA_VISIBLE_DEVICES={preset}")
        return
    if preset:
        print(f"[gpu-select] --gpu {sel!r} overrides inherited "
              f"CUDA_VISIBLE_DEVICES={preset}")
        del os.environ["CUDA_VISIBLE_DEVICES"]
    if sel is None:
        sel = os.environ.get("RION_GPU", "blackwell")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True,
        )
    except Exception:
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2))
            for line in out.strip().splitlines() if line.strip()]
    chosen = None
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

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig
from src.rag_prompt import build_prompt

PAD_ID = 3
IGNORE = -1  # model's internal cross_entropy ignore_index


# ---------------------------------------------------------------------------
# Dataset over the packed format from prepare_rag_data.py
# ---------------------------------------------------------------------------

class PackedSFTDataset(Dataset):
    def __init__(self, path: str):
        d = torch.load(path, weights_only=True)
        self.tokens = d["tokens"]
        self.offsets = d["offsets"]
        self.label_start = d["label_start"]

    def __len__(self):
        return len(self.label_start)

    def __getitem__(self, i):
        ids = self.tokens[self.offsets[i]: self.offsets[i + 1]].long()
        return ids, int(self.label_start[i])


def collate(batch):
    """Pad to batch max; build (x, y) with loss masked to answer tokens.

    y is x shifted left by one; positions before label_start and padding
    are set to IGNORE.
    """
    max_len = max(len(ids) for ids, _ in batch)
    B = len(batch)
    x = torch.full((B, max_len), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, max_len), IGNORE, dtype=torch.long)
    for b, (ids, ls) in enumerate(batch):
        n = len(ids)
        x[b, :n] = ids
        tgt[b, :n] = ids
        tgt[b, :ls] = IGNORE  # no loss on system/context/user prompt
    # shift: predict token t+1 from positions <= t
    return x[:, :-1].contiguous(), tgt[:, 1:].contiguous()


def get_lr(step, warmup, max_steps, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / (max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, eval_steps, device, use_amp):
    model.eval()
    total, n = 0.0, 0
    it = iter(loader)
    for _ in range(eval_steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def sample_generation(model, sp, device, max_new=60):
    """Greedy sample on a fixed grounded prompt, printed during training."""
    context = ("Rion is a 500 million parameter transformer language model. "
               "It was pretrained on FineWeb-Edu with a TinyStories replay and "
               "runs locally on a single GPU.")
    prompt = build_prompt("How many parameters does Rion have?", context=context)
    ids = sp.Encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    out = []
    logits, _, past = model(x, return_cache=True)
    pos = x.shape[1]
    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for _ in range(max_new):
        out.append(nxt.item())
        if nxt.item() == 2:  # eos
            break
        logits, _, past = model(nxt, past_key_values=past, start_pos=pos, return_cache=True)
        pos += 1
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    model.train()
    return sp.Decode(out)


def main():
    parser = argparse.ArgumentParser(description="RAG fine-tune for Rion-125M")
    parser.add_argument("--data", default="data/rag_sft")
    parser.add_argument("--ckpt", default="checkpoints/rion-125m/best.pt",
                        help="Pretrained checkpoint to start from")
    parser.add_argument("--out", default="checkpoints/rion-125m-rag")
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--model", default="125m",
                        choices=["125m", "350m", "500m", "1b", "4b"],
                        help="RionConfig size preset (must match --ckpt)")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--max-lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=40)
    parser.add_argument("--ckpt-interval", type=int, default=1000)
    parser.add_argument("--gpu", type=str, default=None, help="(consumed pre-torch)")
    parser.add_argument("--optim", default="adamw", choices=["adamw", "soap"],
                        help="base optimizer (soap = second-order, arXiv:2409.11321)")
    parser.add_argument("--badam", action="store_true",
                        help="block-coordinate training: optimizer state for ONE "
                             "transformer block at a time (BAdam, arXiv:2404.02827)")
    parser.add_argument("--switch-block-every", type=int, default=None,
                        help="BAdam K; default n_train/(batch*accum*n_layers), min 50")
    parser.add_argument("--precond-freq", type=int, default=10,
                        help="SOAP preconditioner eigendecomposition interval")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}")

    # Data
    train_ds = PackedSFTDataset(os.path.join(args.data, "train.pt"))
    val_ds = PackedSFTDataset(os.path.join(args.data, "val.pt"))
    print(f"Train examples: {len(train_ds):,} | Val examples: {len(val_ds):,}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=True,
                            collate_fn=collate, num_workers=0, pin_memory=use_amp)

    # Tokenizer (for generation samples)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    # Model
    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    print(f"Loading pretrained weights: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model = model.to(device)
    if args.badam:
        # BAdam holds fp32 master copies of only the active block; the resident
        # model should be bf16 (3.46B fp32 alone is 13.8 GB).
        # cast_params_ (not model.to) -- see its docstring: .to() would wreck
        # the complex rope_freqs buffer and destroy positional encoding.
        from src.rion_transformer import cast_params_
        cast_params_(model, torch.bfloat16)
        print("[badam] parameters converted to bfloat16 (complex RoPE buffer preserved)")
    model.train()
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    if args.optim == "soap":
        from src.optim import SOAP
        base_opt = SOAP(model.parameters(), lr=args.max_lr, betas=(0.95, 0.95),
                        weight_decay=0.01, precondition_frequency=args.precond_freq)
    else:
        base_opt = torch.optim.AdamW(model.parameters(), lr=args.max_lr,
                                     betas=(0.9, 0.95), weight_decay=0.1)
    if args.badam:
        from src.optim import BlockOptimizer
        # rion params are named blocks.N.*; BAdam's auto-detection only knows
        # HF's layers.N.*, so the block list must be explicit.
        switch_every = args.switch_block_every
        if switch_every is None:
            switch_every = max(50, len(train_ds) // (args.batch_size * args.accum * cfg.n_layers))
        optimizer = BlockOptimizer(
            base_optimizer=base_opt,
            named_parameters_list=list(model.named_parameters()),
            block_prefix_list=[[f"blocks.{i}."] for i in range(cfg.n_layers)],
            switch_block_every=switch_every,
            switch_mode="random",
            active_modules=["final_norm."],
            verbose=1,
        )
        print(f"[badam] {cfg.n_layers} blocks | switch every {switch_every} steps "
              f"| base={args.optim} | embedding+lm_head frozen")
    else:
        optimizer = base_opt

    os.makedirs(args.out, exist_ok=True)
    log = {"steps": [], "train_loss": [], "val_loss": []}
    best_val = float("inf")
    print(f"Max steps: {args.steps:,}")

    step = 0
    t0 = time.time()
    tokens_seen = 0
    train_iter = iter(train_loader)

    while step < args.steps:
        lr = get_lr(step, args.warmup, args.steps, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x, y = x.to(device), y.to(device)
            tokens_seen += x.numel()
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            (loss / args.accum).backward()
            accum_loss += loss.item() / args.accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        if step % 10 == 0 or step == 1:
            dt = time.time() - t0
            tps = int(tokens_seen / dt) if dt > 0 else 0
            ppl = math.exp(min(accum_loss, 20))
            print(f"Step {step} | Loss: {accum_loss:.4f} | PPL: {ppl:.2f} | "
                  f"LR: {lr:.2e} | {tps:,} tok/s")

        if step % args.eval_interval == 0:
            val_loss = evaluate(model, val_loader, args.eval_steps, device, use_amp)
            print(f"[eval] step {step} | val_loss {val_loss:.4f} | "
                  f"val_ppl {math.exp(min(val_loss, 20)):.2f}")
            if use_amp:
                print(f"[mem] peak allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
            log["steps"].append(step)
            log["train_loss"].append(accum_loss)
            log["val_loss"].append(val_loss)
            with open(os.path.join(args.out, "training_log.json"), "w") as f:
                json.dump(log, f, indent=2)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model": model.state_dict(), "step": step,
                            "val_loss": val_loss, "config": cfg, "args": vars(args)},
                           os.path.join(args.out, "best.pt"))
                print(f"[ckpt] new best (val_loss {val_loss:.4f}) -> best.pt")
            print(f"[sample] {sample_generation(model, sp, device)!r}")

        if step % args.ckpt_interval == 0:
            torch.save({"model": model.state_dict(), "step": step},
                       os.path.join(args.out, f"step_{step}.pt"))

    torch.save({"model": model.state_dict(), "step": step},
               os.path.join(args.out, "final.pt"))
    print(f"\nDone. Best val_loss: {best_val:.4f}. Checkpoints in {args.out}/")


if __name__ == "__main__":
    main()
