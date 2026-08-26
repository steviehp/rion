"""
train_1b.py  --  Rion Transformer Training Script

Trains the RionTransformer on TinyStories in three phases:
  Phase 1: 125M params (~GPT-2 Small)
  Phase 2: 350M params
  Phase 3: 1B params

Features:
  - Mixed-precision training (BFloat16)
  - Gradient accumulation for effective large batch sizes
  - Learning rate warmup + cosine decay
  - Periodic checkpointing and validation
  - Text generation samples during training
  - TinyStories dataset via HuggingFace datasets

Usage:
  python cycles/train_1b.py --phase 1      # 125M model
  python cycles/train_1b.py --phase 2      # 350M model
  python cycles/train_1b.py --phase 3      # 1B model
"""

import os
import sys
import math
import time
import json
import argparse
from pathlib import Path

# Ensure stdout and stderr are line-buffered to output prints immediately to logs
import builtins
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# GPU selection — MUST run before `import torch` so CUDA sees only the GPU we
# want. Pins by UUID (indices are unreliable: PyTorch's default device order is
# FASTEST_FIRST, which need not match nvidia-smi's PCI order). The selected GPU
# becomes the only visible device (cuda:0), so nothing can stray onto another card.
# ---------------------------------------------------------------------------
def _select_gpu():
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    # parse --gpu from argv (name substring like 'blackwell', an index, or a UUID)
    # NOTE: parsed BEFORE consulting the environment, because an explicit --gpu
    # must override an inherited CUDA_VISIBLE_DEVICES. Returning early on the
    # preset silently ignored the flag and sent runs wherever the shell pointed
    # (this machine's profile exports CUDA_VISIBLE_DEVICES=1, the near-full
    # PRO 2000).
    sel = None
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            sel = a.split("=", 1)[1]
        # Support comma‑separated list of GPUs (e.g. "0,1" or "gpu0,gpu1")
        # Keep the raw string; we'll split later.
        # If multiple GPUs are requested, we'll set CUDA_VISIBLE_DEVICES to the list.
    preset = os.environ.get("CUDA_VISIBLE_DEVICES")
    if preset and sel is None:
        print(f"[gpu-select] honoring preset CUDA_VISIBLE_DEVICES={preset}")
        return
    if preset:
        print(f"[gpu-select] --gpu {sel!r} overrides inherited "
              f"CUDA_VISIBLE_DEVICES={preset}")
        del os.environ["CUDA_VISIBLE_DEVICES"]
    if sel is None:
        sel = os.environ.get("RION_GPU", "blackwell")  # default target: the Blackwell
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True,
        )
    except Exception as e:
        print(f"[gpu-select] nvidia-smi unavailable ({e}); using PyTorch default ordering")
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2))
            for line in out.strip().splitlines() if line.strip()]
    # sel may contain comma‑separated identifiers; split and filter empty strings
    sel_list = [s.strip() for s in sel.split(",") if s.strip()]
    chosen_uuids = []
    for single_sel in sel_list:
        chosen = None
        if single_sel.isdigit():
            chosen = next(((u, n) for idx, u, n in gpus if idx == single_sel), None)
        else:
            chosen = next(((u, n) for idx, u, n in gpus
                           if single_sel.lower() in n.lower() or single_sel == u), None)
        if chosen:
            chosen_uuids.append(chosen[0])
        else:
            print(f"[gpu-select] no GPU matched '{single_sel}'. Available:")
            for idx, u, n in gpus:
                print(f"    [{idx}] {n}  {u}")
    if not chosen_uuids:
        print("[gpu-select] no matching GPUs found; falling back to PyTorch default ordering")
        return
    # Set CUDA_VISIBLE_DEVICES to a comma‑separated list of UUIDs
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(chosen_uuids)
    print(f"[gpu-select] pinned to GPUs: {', '.join(chosen_uuids)}")


if __name__ == "__main__":
    _select_gpu()

# Helper for parallel tokenization in worker processes
def _tokenize_chunk(args_tuple):
    texts, tokenizer_path = args_tuple
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(tokenizer_path)
    chunk_ids = []
    for text in texts:
        chunk_ids.extend(sp.Encode(text))
    return chunk_ids

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

TRAIN_CONFIGS = {
    1: {
        "name": "Rion-125M",
        "model_fn": RionConfig.rion_125m,
        "batch_size": 8,
        "grad_accum_steps": 8,       # effective batch = 64
        "max_lr": 6e-4,
        "min_lr": 6e-5,
        "warmup_steps": 500,
        "max_steps": 50000,
        "eval_interval": 500,
        "eval_steps": 50,
        "checkpoint_interval": 2500,
        "gen_interval": 2500,
    },
    2: {
        "name": "Rion-350M",
        "model_fn": RionConfig.rion_350m,
        "batch_size": 4,
        "grad_accum_steps": 16,      # effective batch = 64
        "max_lr": 3e-4,
        "min_lr": 3e-5,
        "warmup_steps": 1000,
        "max_steps": 100000,
        "eval_interval": 500,
        "eval_steps": 50,
        "checkpoint_interval": 5000,
        "gen_interval": 5000,
    },
    3: {
        "name": "Rion-1B",
        "model_fn": RionConfig.rion_1b,
        "batch_size": 2,
        "grad_accum_steps": 32,      # effective batch = 64
        "max_lr": 2e-4,
        "min_lr": 2e-5,
        "warmup_steps": 2000,
        "max_steps": 200000,
        "eval_interval": 500,
        "eval_steps": 50,
        "checkpoint_interval": 5000,
        "gen_interval": 5000,
    },
}


# ---------------------------------------------------------------------------
# TinyStories tokenizer — simple BPE via sentencepiece
# ---------------------------------------------------------------------------

class Tokenizer:
    """Wrapper around sentencepiece for BPE tokenization."""

    def __init__(self, model_path: str):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)

    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()

    def encode(self, text: str) -> list[int]:
        return self.sp.Encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.sp.Decode(ids)

    @staticmethod
    def train_tokenizer(texts: list[str], model_prefix: str, vocab_size: int = 32000):
        """Train a sentencepiece BPE tokenizer on the given texts."""
        import sentencepiece as spm
        import tempfile

        # Write texts to a temp file
        tmp_path = model_prefix + "_train_corpus.txt"
        with open(tmp_path, "w", encoding="utf-8") as f:
            for text in texts:
                f.write(text.strip() + "\n")

        spm.SentencePieceTrainer.Train(
            input=tmp_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=3,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            num_threads=os.cpu_count(),
        )

        # Clean up temp corpus
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        print(f"Tokenizer trained: {model_prefix}.model (vocab_size={vocab_size})")
        return model_prefix + ".model"


# ---------------------------------------------------------------------------
# Token dataset — pre-tokenized sequences
# ---------------------------------------------------------------------------

class TokenDataset(Dataset):
    """Dataset of pre-tokenized sequences."""

    def __init__(self, tokens: torch.Tensor, context_length: int):
        self.tokens = tokens
        self.context_length = context_length

    def __len__(self):
        return max(0, len(self.tokens) - self.context_length - 1)

    def __getitem__(self, idx):
        x = self.tokens[idx: idx + self.context_length]
        y = self.tokens[idx + 1: idx + self.context_length + 1]
        return x, y


# ---------------------------------------------------------------------------
# Learning rate schedule — warmup + cosine decay
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Data preparation — download and tokenize TinyStories
# ---------------------------------------------------------------------------

def prepare_data(data_dir: str, tokenizer_path: str, context_length: int):
    """Download TinyStories, train tokenizer, and prepare token tensors."""

    train_tokens_path = os.path.join(data_dir, "train_tokens.pt")
    val_tokens_path = os.path.join(data_dir, "val_tokens.pt")

    # Check if already prepared
    if os.path.exists(train_tokens_path) and os.path.exists(val_tokens_path):
        print("Loading pre-tokenized data...")
        train_tokens = torch.load(train_tokens_path, weights_only=True)
        val_tokens = torch.load(val_tokens_path, weights_only=True)
        tokenizer = Tokenizer(tokenizer_path)
        return train_tokens, val_tokens, tokenizer

    print("Downloading TinyStories dataset...")
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train")
    ds_val = load_dataset("roneneldan/TinyStories", split="validation")

    print(f"Train stories: {len(ds):,}, Validation stories: {len(ds_val):,}")

    # Train tokenizer if needed
    if not os.path.exists(tokenizer_path):
        print("Training BPE tokenizer on TinyStories...")
        # Use a subset for tokenizer training (first 100K stories)
        subset = [ds[i]["text"] for i in range(min(100000, len(ds)))]
        Tokenizer.train_tokenizer(subset, tokenizer_path.replace(".model", ""), vocab_size=32000)

    tokenizer = Tokenizer(tokenizer_path)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # Tokenize training data
    print("Tokenizing training data (parallel)...")
    train_texts = ds["text"]
    num_workers = min(os.cpu_count() or 4, 16)
    chunk_size = math.ceil(len(train_texts) / num_workers)
    chunks = [
        (train_texts[j * chunk_size: min((j + 1) * chunk_size, len(train_texts))], tokenizer_path)
        for j in range(num_workers)
    ]

    import multiprocessing
    with multiprocessing.Pool(num_workers) as pool:
        results = pool.map(_tokenize_chunk, chunks)

    all_train_ids = []
    for r in results:
        all_train_ids.extend(r)
    train_tokens = torch.tensor(all_train_ids, dtype=torch.long)
    print(f"Total training tokens: {len(train_tokens):,}")

    # Tokenize validation data
    print("Tokenizing validation data...")
    all_val_ids = []
    for text in ds_val["text"]:
        all_val_ids.extend(tokenizer.encode(text))
    val_tokens = torch.tensor(all_val_ids, dtype=torch.long)
    print(f"Total validation tokens: {len(val_tokens):,}")

    # Save
    torch.save(train_tokens, train_tokens_path)
    torch.save(val_tokens, val_tokens_path)
    print(f"Saved tokenized data to {data_dir}")

    return train_tokens, val_tokens, tokenizer


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model, train_dataset, val_dataset, eval_steps, batch_size, device):
    """Estimate train and validation loss over eval_steps batches."""
    model.eval()
    losses = {}
    for name, dataset in [("train", train_dataset), ("val", val_dataset)]:
        total_loss = 0.0
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=True)
        loader_iter = iter(loader)
        for _ in range(eval_steps):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                x, y = next(loader_iter)
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            total_loss += loss.item()
        losses[name] = total_loss / eval_steps
    model.train()
    return losses


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(phase: int, device_id: int = 0, resume_from: str = None):
    """Main training entry point."""

    cfg = TRAIN_CONFIGS[phase]
    print(f"\n{'='*70}")
    print(f"  RION TRANSFORMER — Phase {phase}: {cfg['name']}")
    print(f"{'='*70}\n")

    # Setup device
    # Determine device handling. After CUDA_VISIBLE_DEVICES is set, torch sees only the requested GPUs.
    visible_gpu_count = torch.cuda.device_count()
    if visible_gpu_count == 0:
        device = torch.device("cpu")
        print("WARNING: No CUDA device found, training on CPU (will be very slow)")
    else:
        # Use the first visible GPU as the primary device.
        device = torch.device("cuda:0")
        print(f"Visible GPUs: {visible_gpu_count}")
        for i in range(visible_gpu_count):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)} | VRAM: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")

    # Directories
    project_dir = Path(__file__).parent.parent
    data_dir = project_dir / "data" / "tinystories"
    checkpoint_dir = project_dir / "checkpoints" / cfg["name"].lower().replace(" ", "_")
    data_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Prepare data
    tokenizer_model = str(data_dir / "tokenizer.model")
    context_length = 1024
    train_tokens, val_tokens, tokenizer = prepare_data(
        str(data_dir), tokenizer_model, context_length
    )

    # Create datasets
    train_dataset = TokenDataset(train_tokens, context_length)
    val_dataset = TokenDataset(val_tokens, context_length)
    print(f"Train sequences: {len(train_dataset):,}")
    print(f"Val sequences:   {len(val_dataset):,}")

    # Create model
    model_config = cfg["model_fn"](vocab_size=tokenizer.vocab_size)
    model = RionTransformer(model_config)
    # If multiple GPUs are visible, wrap model with DataParallel for simple multi‑GPU training.
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model = model.to(device)

    # Optimizer — AdamW with weight decay
    # Separate weight-decay and no-weight-decay parameter groups
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=cfg["max_lr"], betas=(0.9, 0.95), eps=1e-8, fused=True)

    # Gradient scaler for mixed precision
    scaler = torch.amp.GradScaler("cuda")

    # Training state
    start_step = 0
    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    # Resume from checkpoint
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        train_losses = ckpt.get("train_losses", [])
        val_losses = ckpt.get("val_losses", [])
        print(f"Resumed at step {start_step}, best val loss: {best_val_loss:.4f}")

    # Data loader
    train_loader = DataLoader(
        train_dataset, batch_size=cfg["batch_size"],
        shuffle=True, num_workers=0, pin_memory=True, drop_last=True,
    )

    # Training loop
    print(f"\nStarting training from step {start_step}...")
    print(f"  Batch size: {cfg['batch_size']} × {cfg['grad_accum_steps']} accum = "
          f"{cfg['batch_size'] * cfg['grad_accum_steps']} effective")
    print(f"  Max steps: {cfg['max_steps']:,}")
    print(f"  Max LR: {cfg['max_lr']}, Min LR: {cfg['min_lr']}")
    print(f"  Warmup: {cfg['warmup_steps']} steps")
    print()

    model.train()
    loader_iter = iter(train_loader)
    step = start_step
    t0 = time.time()
    running_loss = 0.0

    while step < cfg["max_steps"]:
        # Update learning rate
        lr = get_lr(step, cfg["warmup_steps"], cfg["max_steps"], cfg["max_lr"], cfg["min_lr"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(cfg["grad_accum_steps"]):
            # Get batch
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            # Forward with mixed precision
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / cfg["grad_accum_steps"]  # scale by accumulation

            # Backward
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # Optimizer step
        scaler.step(optimizer)
        scaler.update()

        running_loss += accum_loss
        step += 1

        # Logging
        if step % 50 == 0:
            dt = time.time() - t0
            tokens_per_sec = 50 * cfg["batch_size"] * cfg["grad_accum_steps"] * context_length / dt
            avg_loss = running_loss / 50
            ppl = math.exp(min(avg_loss, 20))  # cap for numerical stability
            print(f"Step {step:>6} | Loss: {avg_loss:.4f} | PPL: {ppl:.2f} | "
                  f"LR: {lr:.2e} | {tokens_per_sec:,.0f} tok/s | "
                  f"{dt:.1f}s/50steps")
            train_losses.append({"step": step, "loss": avg_loss})
            running_loss = 0.0
            t0 = time.time()

        # Evaluation
        if step % cfg["eval_interval"] == 0:
            losses = estimate_loss(
                model, train_dataset, val_dataset,
                cfg["eval_steps"], cfg["batch_size"], device
            )
            val_loss = losses["val"]
            val_ppl = math.exp(min(val_loss, 20))
            print(f"\n  >>> Eval @ Step {step}: "
                  f"Train Loss: {losses['train']:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

            val_losses.append({"step": step, "train_loss": losses["train"], "val_loss": val_loss})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = checkpoint_dir / "best.pt"
                torch.save({
                    "model": model.state_dict(),
                    "config": model_config,
                    "step": step,
                    "val_loss": val_loss,
                }, str(best_path))
                print(f"  >>> New best model saved! (val_loss={val_loss:.4f})")
            print()

        # Checkpoint
        if step % cfg["checkpoint_interval"] == 0:
            ckpt_path = checkpoint_dir / f"step_{step}.pt"
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": model_config,
                "step": step,
                "best_val_loss": best_val_loss,
                "train_losses": train_losses,
                "val_losses": val_losses,
            }, str(ckpt_path))
            print(f"Checkpoint saved: {ckpt_path}")

        # Generation samples
        if step % cfg["gen_interval"] == 0:
            model.eval()
            prompts = ["Once upon a time", "The little cat", "She looked at him and said"]
            print(f"\n--- Generation Samples @ Step {step} ---")
            for prompt in prompts:
                tokens = tokenizer.encode(prompt)
                idx = torch.tensor([tokens], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model.generate(idx, max_new_tokens=100, temperature=0.8, top_k=50)
                text = tokenizer.decode(output[0].tolist())
                print(f"  Prompt: {prompt!r}")
                print(f"  Output: {text[:300]}")
                print()
            model.train()

    # Final save
    final_path = checkpoint_dir / "final.pt"
    torch.save({
        "model": model.state_dict(),
        "config": model_config,
        "step": step,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }, str(final_path))

    # Save training log
    log_path = checkpoint_dir / "training_log.json"
    with open(str(log_path), "w") as f:
        json.dump({
            "phase": phase,
            "name": cfg["name"],
            "final_step": step,
            "best_val_loss": best_val_loss,
            "train_losses": train_losses,
            "val_losses": val_losses,
        }, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  Training complete!")
    print(f"  Best validation loss: {best_val_loss:.4f} (PPL: {math.exp(best_val_loss):.2f})")
    print(f"  Checkpoints saved to: {checkpoint_dir}")
    print(f"{'='*70}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Rion Transformer")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3],
                        help="Training phase: 1=125M, 2=350M, 3=1B")
    parser.add_argument("--gpu", type=str, default=None,
                        help="GPU to pin: name substring (e.g. 'blackwell'), nvidia-smi "
                             "index, or UUID. Default: the Blackwell. Applied before "
                             "torch init via CUDA_VISIBLE_DEVICES (see _select_gpu).")
    parser.add_argument("--device", type=int, default=0,
                        help="CUDA index AMONG VISIBLE devices. After --gpu masking the "
                             "chosen GPU is the only one visible, so leave this at 0.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    train(phase=args.phase, device_id=args.device, resume_from=args.resume)
