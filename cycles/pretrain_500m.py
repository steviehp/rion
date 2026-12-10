"""
pretrain_500m.py  --  Pretrain Rion-500M on the v2 memmap corpus.

Differences vs. train_1b.py (which is left untouched):
  - Data comes from numpy.memmap uint16 bins (zero RAM, futureplans s3)
    built by cycles/prepare_pretrain_data.py -- no DataLoader; batches are
    sampled with np.random.randint (no O(N) permutation over 7B positions).
  - v2 byte_fallback tokenizer (data/tokenizer_v2/tokenizer.model).
  - Optional --compile flag for torch.compile (WSL2/Triton; futureplans s1).

Defaults: 100k steps x eff. batch 64 x ctx 1024 ~= 6.6B tokens.

Usage:
  python cycles/prepare_pretrain_data.py                  # first
  python cycles/pretrain_500m.py                          # fresh run
  python cycles/pretrain_500m.py --resume checkpoints/rion-500m/step_20000.pt
  python cycles/pretrain_500m.py --gpu 5070               # pick GPU by name
  python cycles/pretrain_500m.py --gpu both               # run on both GPUs (Asymmetric DDP)
"""

import os
import sys
import math
import time
import json
import argparse

import builtins
def print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    builtins.print(*args, **kwargs)
    
    # If not running in GUI server environment (which redirects stdout),
    # log to the pretrain.log file so the GUI can poll and display it.
    if not os.environ.get("RION_GUI_RUNNING"):
        try:
            log_dir = "checkpoints/rion-500m"
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "pretrain.log")
            
            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            text = sep.join(map(str, args)) + end
            
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass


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
    # multi-week healing run could land on the wrong card.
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
            
    if sel == "both":
        uuid_5070 = next((u for idx, u, n in gpus if "5070" in n.lower() or "5070" in u), None)
        uuid_blackwell = next((u for idx, u, n in gpus if "blackwell" in n.lower() or "blackwell" in u or "pro 2000" in n.lower()), None)
        if uuid_5070 and uuid_blackwell:
            os.environ["CUDA_VISIBLE_DEVICES"] = f"{uuid_5070},{uuid_blackwell}"
            print(f"[gpu-select] pinned to both GPUs: 5070 Ti ({uuid_5070}) [Rank 0] and Blackwell ({uuid_blackwell}) [Rank 1]")
        else:
            uuids = [u for idx, u, n in gpus]
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
            print(f"[gpu-select] pinned to all visible GPUs: {os.environ['CUDA_VISIBLE_DEVICES']}")
        return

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

# Early-trajectory checkpoints for future Breathe Cycle / rewinding experiments.
EARLY_T0_CHECKPOINTS = (1000, 2000, 4000)


def get_lr(step, warmup, max_steps, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / (max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Muon optimizer (Keller Jordan, 2024) -- orthogonalize the Nesterov momentum of
# 2D weight MATRICES via Newton-Schulz; AdamW handles embeddings/norms/biases.
# Validated in pure-numpy on a gradient-checked mini-RION (cycles/lib/muon_numpy.py).
# This is the torch port for the real 500M run.  Enable with --optimizer muon.
# ---------------------------------------------------------------------------
def _newton_schulz5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    transpose = G.shape[0] > G.shape[1]
    if transpose:
        X = X.t()
    for _ in range(steps):
        A = X @ X.t()
        X = a * X + (b * A + c * (A @ A)) @ X
    if transpose:
        X = X.t()
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5, cautious=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))
        self.cautious = cautious

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, ns = group["lr"], group["momentum"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p.grad)
                buf = st["buf"]
                buf.mul_(mom).add_(p.grad)
                g = p.grad.add(buf, alpha=mom)              # Nesterov
                o = _newton_schulz5(g, ns)
                if self.cautious:                           # Gem #3: drop coords fighting the grad
                    from src.optim import cautious_
                    cautious_(o, p.grad)
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.add_(o, alpha=-lr * scale)


class Optims:
    """Thin wrapper so the train loop drives one (AdamW) or two (Muon+AdamW)
    optimizers identically. set_lr applies the cosine schedule: AdamW groups on the
    max_lr/min_lr track, Muon groups on the muon_lr track."""
    def __init__(self, opts, kinds):
        self.opts, self.kinds = opts, kinds

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def set_lr(self, step, args):
        disp = None
        for o, kind in zip(self.opts, self.kinds):
            if kind == "muon":
                lr = get_lr(step, args.warmup, args.max_steps, args.muon_lr, args.muon_lr * 0.1)
            else:
                lr = get_lr(step, args.warmup, args.max_steps, args.max_lr, args.min_lr)
                disp = lr
            for g in o.param_groups:
                g["lr"] = lr
        return disp if disp is not None else lr

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, sd):
        if isinstance(sd, dict) and len(self.opts) == 1:   # back-compat: old single-AdamW ckpt
            self.opts[0].load_state_dict(sd)
        else:
            for o, s in zip(self.opts, sd):
                o.load_state_dict(s)


def _build_fused_step(model, args, use_cuda_fused):
    """--fused-step (futureplans Gem #2, LOMO): one optimizer per parameter, stepped from a
    post-accumulate-grad hook so no full gradient buffer ever exists. For rion-4b that frees
    the 6.9 GB of bf16 grads that made all-layer APOLLO OOM on a 16 GB card."""
    if args.badam:
        sys.exit("--fused-step trains every layer each step; drop --badam.")
    if args.optimizer not in ("adamw", "apollo"):
        sys.exit(f"--fused-step supports --optimizer adamw or apollo, not {args.optimizer}.")
    if args.accum != 1:
        sys.exit("--fused-step updates inside every backward, so it cannot accumulate gradients: "
                 "use --accum 1 (raise --batch-size instead).")
    from src.optim.fused_step import FusedStepOptim
    names = {p: n for n, p in model.named_parameters()}
    if args.optimizer == "apollo":
        try:
            from apollo_torch import APOLLOAdamW as APOLLO
        except ModuleNotFoundError:
            sys.exit("[apollo] apollo-torch is not installed. Run:  pip install apollo-torch")
        lowrank = lambda p: p.ndim == 2 and "tok_emb" not in names[p] and "lm_head" not in names[p]
        def make(p):
            g = {"params": [p]}
            if lowrank(p):
                g.update(rank=1, proj="random", scale_type="tensor", scale=128.0,
                         update_proj_gap=200, proj_type="std")
            return APOLLO([g], lr=args.max_lr, weight_decay=0.01)
    elif args.cautious:
        from src.optim import CautiousAdamW
        make = lambda p: CautiousAdamW([p], lr=args.max_lr, betas=(0.9, 0.95), weight_decay=0.1)
    else:
        make = lambda p: torch.optim.AdamW([p], lr=args.max_lr, betas=(0.9, 0.95),
                                           weight_decay=0.1, fused=use_cuda_fused)
    opt = FusedStepOptim(model.parameters(), make, max_norm=1.0)
    print(f"[fused-step] {args.optimizer}{'+cautious' if args.cautious else ''} stepped inside "
          f"backward on {len(opt.params)} tensors (all layers, no grad buffer, per-tensor clip)")
    return opt


def build_optimizers(model, args):
    """--optimizer adamw  -> single AdamW (unchanged default, fused on CUDA).
    --optimizer soap   -> SOAP (second-order, arXiv:2409.11321).
    --optimizer muon   -> 2D hidden matrices to Muon; embedding/norms/biases to AdamW.
    --optimizer apollo -> APOLLO-Mini (rank-1 random-projection scaling, near-SGD VRAM
                          so all layers can train at once without --badam).
    --badam wraps the single base optimizer in BAdam's BlockOptimizer so only
    ONE transformer block holds gradients + optimizer state at a time."""
    if args.badam and args.optimizer in ("muon", "apollo"):
        sys.exit(f"--badam wraps a single base optimizer (adamw or soap); "
                 f"--optimizer {args.optimizer} trains all layers directly without --badam.")
    if args.cautious and args.optimizer in ("soap", "apollo"):
        sys.exit(f"--cautious is wired for --optimizer adamw and muon; {args.optimizer}'s update "
                 f"is computed inside its own library step.")

    use_cuda_fused = next(model.parameters()).is_cuda

    if args.fused_step:
        return _build_fused_step(model, args, use_cuda_fused)

    if args.optimizer == "apollo":
        try:
            from apollo_torch import APOLLOAdamW as APOLLO   # the package exports APOLLOAdamW, not APOLLO
        except ModuleNotFoundError:
            sys.exit("[apollo] apollo-torch is not installed. Run:  pip install apollo-torch")
        lowrank_params, regular_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
                lowrank_params.append(p)
            else:
                regular_params.append(p)
        param_groups = [
            {"params": regular_params},
            {
                "params": lowrank_params,
                "rank": 1,
                "proj": "random",
                "scale_type": "tensor",
                "scale": 128.0,
                "update_proj_gap": 200,
                "proj_type": "std",
            },
        ]
        opt = APOLLO(param_groups, lr=args.max_lr, weight_decay=0.01)
        print(f"[apollo] APOLLO-Mini rank=1 on {len(lowrank_params)} matrices + "
              f"{len(regular_params)} 1D/embed params (all layers active)")
        return Optims([opt], ["adamw"])

    if args.optimizer in ("adamw", "soap"):
        if args.optimizer == "soap":
            from src.optim import SOAP
            base = SOAP(model.parameters(), lr=args.max_lr, betas=(0.95, 0.95),
                        weight_decay=0.01, precondition_frequency=args.precond_freq)
        elif args.cautious:
            from src.optim import CautiousAdamW
            base = CautiousAdamW(model.parameters(), lr=args.max_lr,
                                 betas=(0.9, 0.95), weight_decay=0.1)
            print("[cautious] CautiousAdamW (sign-agreement mask on the Adam step)")
        else:
            base = torch.optim.AdamW(model.parameters(), lr=args.max_lr,
                                     betas=(0.9, 0.95), weight_decay=0.1,
                                     fused=use_cuda_fused)
        if args.badam:
            from src.optim import BlockOptimizer
            n_layers = model.config.n_layers
            # Explicit prefixes: BAdam's auto-detection only matches HF-style
            # `layers.N.`, while rion's parameters are `blocks.N.*`.
            base = BlockOptimizer(
                base_optimizer=base,
                named_parameters_list=list(model.named_parameters()),
                block_prefix_list=[[f"blocks.{i}."] for i in range(n_layers)],
                switch_block_every=args.switch_block_every,
                switch_mode="random", active_modules=["final_norm."], verbose=1)
            print(f"[badam] {n_layers} blocks | switch every "
                  f"{args.switch_block_every} steps | base={args.optimizer} "
                  f"| embedding+lm_head frozen")
        return Optims([base], ["adamw"])   # "adamw" = follow the max_lr/min_lr track
    muon_p, adam_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
            muon_p.append(p)
        else:
            adam_p.append(p)
    print(f"[muon] {len(muon_p)} matrices -> Muon(lr={args.muon_lr}) ; "
          f"{len(adam_p)} other -> AdamW(lr={args.max_lr})")
    muon = Muon(muon_p, lr=args.muon_lr, momentum=args.muon_momentum, cautious=args.cautious)
    if args.cautious:
        from src.optim import CautiousAdamW
        adam = CautiousAdamW(adam_p, lr=args.max_lr, betas=(0.9, 0.95), weight_decay=0.1)
        print("[cautious] Muon + CautiousAdamW")
    else:
        adam = torch.optim.AdamW(adam_p, lr=args.max_lr, betas=(0.9, 0.95),
                                 weight_decay=0.1, fused=use_cuda_fused)
    return Optims([muon, adam], ["muon", "adamw"])


def _prune_checkpoints(out_dir, keep_last):
    """Keep only the newest `keep_last` rolling step_*.pt files.

    A 4b checkpoint is ~6.9 GB. Unpruned, a full epoch at ckpt_interval=2500
    writes ~171 of them (~1.2 TB) and fills the disk mid-run. best.pt, final.pt
    and t0_* are never touched -- only the rolling step_N.pt series.
    """
    if not keep_last or keep_last <= 0:
        return
    import re as _re
    ckpts = []
    for fn in os.listdir(out_dir):
        m = _re.fullmatch(r"step_(\d+)\.pt", fn)
        if m:
            ckpts.append((int(m.group(1)), fn))
    for _, fn in sorted(ckpts, reverse=True)[keep_last:]:
        try:
            os.remove(os.path.join(out_dir, fn))
            print(f"[ckpt] pruned {fn}")
        except OSError as e:
            print(f"[ckpt] could not prune {fn}: {e}")


def get_batch(mm, batch_size, ctx, device):
    """Sample a random batch of (x, y) windows from a uint16 memmap."""
    ix = np.random.randint(0, len(mm) - ctx - 1, size=batch_size, dtype=np.int64)
    x = np.stack([np.asarray(mm[i: i + ctx], dtype=np.int64) for i in ix])
    y = np.stack([np.asarray(mm[i + 1: i + ctx + 1], dtype=np.int64) for i in ix])
    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def estimate_loss(model, train_mm, val_mm, eval_steps, batch_size, ctx, device, use_amp):
    model.eval()
    losses = {}
    for name, mm in [("train", train_mm), ("val", val_mm)]:
        total = 0.0
        if name == "val":
            # Same val windows at every eval (and in every run with the same flags), so val curves
            # compare paired instead of each point being a fresh random draw. Saves/restores the
            # global RNG so the training data stream is unaffected.
            rng_state = np.random.get_state()
            np.random.seed(1234)
        for _ in range(eval_steps):
            x, y = get_batch(mm, batch_size, ctx, device)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, return_logits=False)
            else:
                _, loss = model(x, y, return_logits=False)
            total += loss.item()
        losses[name] = total / eval_steps
        if name == "val":
            np.random.set_state(rng_state)
    model.train()
    return losses


@torch.no_grad()
def sample_text(model, sp, device, prompt="Once upon a time", max_new=60):
    ids = sp.Encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    out = model.generate(x, max_new_tokens=max_new, temperature=0.8, top_k=50)
    model.train()
    return sp.Decode(out[0].tolist())


def train_single(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}")
    if args.seed is not None:   # opt-in: a fixed seed on --resume would replay step-0 batches
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"[seed] {args.seed} (data order + init)")

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    train_mm = np.memmap(os.path.join(args.data, "train.bin"),
                         dtype=np.uint16, mode="r")
    val_mm = np.memmap(os.path.join(args.data, "val.bin"),
                       dtype=np.uint16, mode="r")
    print(f"Corpus: {len(train_mm):,} train / {len(val_mm):,} val tokens "
          f"(vocab {meta['vocab_size']})")

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    cfg = getattr(RionConfig, f"rion_{args.model}")(
        vocab_size=meta["vocab_size"],
        use_gradient_checkpointing=not args.no_checkpoint,
        checkpoint_every=args.ckpt_every,
    )
    if args.badam or (args.model == "4b" and (args.optimizer == "apollo" or args.fused_step)):
        # Build directly in bf16 ON the device. The 4b in fp32 is 12.9 GiB of
        # weights alone (plus grads + Adam states = ~51 GiB), so a full-parameter
        # fp32 run cannot fit a 16 GiB card at this size.
        # precompute_rope_frequencies calls .float() explicitly, so its complex64
        # buffer survives the default-dtype switch.
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                model = RionTransformer(cfg)
        finally:
            torch.set_default_dtype(old_dtype)
    else:
        model = RionTransformer(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Rion-{args.model} parameters: {params:,}")

    start_step = 0
    saved_opt_state = None
    if args.resume:
        print(f"Resuming from {args.resume}")
        # map_location="cpu": the grown 4b checkpoint is a 12.9 GiB fp32 state
        # dict; loading it straight onto the GPU would blow past the
        # already-resident bf16 model. load_state_dict casts on assignment.
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        saved_opt_state = ckpt.get("optimizer")
        start_step = ckpt.get("step", 0)
        del ckpt

    if args.fp8:
        try:
            from torchao.float8 import convert_to_float8_training
        except ImportError:
            sys.exit("[fp8] torchao is not installed. Run:  pip install torchao")
        def _fp8_filter(mod, fqn):
            if not isinstance(mod, torch.nn.Linear) or fqn == "lm_head":
                return False
            return mod.in_features % 16 == 0 and mod.out_features % 16 == 0
        convert_to_float8_training(model, module_filter_fn=_fp8_filter)
        print("[fp8] Enabled torchao Float8Linear training on transformer blocks (lm_head stays bf16/tied)")

    optimizer = build_optimizers(model, args)
    if saved_opt_state is not None:
        try:
            optimizer.load_state_dict(saved_opt_state)
        except Exception as e:
            print(f"[resume] optimizer state skipped ({e}); continuing from loaded weights")
        del saved_opt_state

    raw_model = model
    if args.compile:
        if args.badam or args.fused_step:
            # --fused-step: a whole-model compiled backward hands autograd every grad at once,
            # which would rebuild the full grad buffer it exists to avoid; per-block keeps them
            # arriving (and being freed) one block at a time.
            # Whole-model torch.compile under BAdam recompiles the entire 66-layer
            # graph on every block switch (66 distinct requires_grad masks) and blows
            # Dynamo's cache_size_limit=8 after 8 switches. Compiling per-block gives
            # each block only 2 states (frozen vs active) and preserves raw_model keys.
            # `import torch._dynamo` here would make `torch` a local name for all of
            # train_single and crash its first line (UnboundLocalError) on every run.
            import torch._dynamo as _dynamo
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 256)
            print("Compiling transformer blocks individually (first step will be slow) ...")
            for blk in model.blocks:
                blk.compile()
        else:
            print("Compiling model (first step will be slow) ...")
            model = torch.compile(model)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "training_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else \
        {"steps": [], "train_loss": [], "val_loss": []}
    
    # If resuming, truncate log lists to only keep entries up to start_step
    if args.resume and log.get("steps"):
        valid_indices = [i for i, step in enumerate(log["steps"]) if step <= start_step]
        log["steps"] = [log["steps"][i] for i in valid_indices]
        if "train_loss" in log:
            log["train_loss"] = [log["train_loss"][i] for i in valid_indices]
        if "val_loss" in log:
            log["val_loss"] = [log["val_loss"][i] for i in valid_indices]
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    best_val = min(log["val_loss"]) if log["val_loss"] else float("inf")

    ctx = cfg.context_length
    print(f"Max steps: {args.max_steps:,}")

    # Write initial pretrain_status.json
    status_path = os.path.join(args.out, "pretrain_status.json")
    status = {
        "pid": os.getpid(),
        "gpu_mode": args.gpu or "blackwell",
        "step": start_step,
        "status": "running",
        "timestamp": time.time(),
        "tok_s": 0,
        "loss": 0.0
    }
    with open(status_path, "w") as f:
        json.dump(status, f, indent=2)

    model.train()
    t0 = time.time()
    tokens_seen = 0

    end_step = min(args.max_steps, args.stop_at) if args.stop_at else args.max_steps
    for step in range(start_step, end_step):
        # Check for pause flag file
        pause_flag_file = os.path.join(args.out, "PAUSE")
        if os.path.exists(pause_flag_file):
            print(f"\n[pause] Pause flag detected. Saving checkpoint at step {step}...")
            torch.save({
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step
            }, os.path.join(args.out, "pause.pt"))
            print(f"[pause] Checkpoint saved -> pause.pt. Exiting.")
            try:
                os.remove(pause_flag_file)
            except Exception:
                pass
            status["status"] = "paused"
            status["step"] = step
            status["timestamp"] = time.time()
            with open(status_path, "w") as f:
                json.dump(status, f, indent=2)
            return

        lr = optimizer.set_lr(step, args)

        optimizer.zero_grad(set_to_none=True)
        accum_loss_t = None
        for _ in range(args.accum):
            x, y = get_batch(train_mm, args.batch_size, ctx, device)
            tokens_seen += x.numel()
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, return_logits=False)
            else:
                _, loss = model(x, y, return_logits=False)
            (loss / args.accum).backward()
            ld = loss.detach()
            accum_loss_t = ld if accum_loss_t is None else accum_loss_t + ld
        active_grads = [p for p in raw_model.parameters() if p.grad is not None]
        if active_grads:
            torch.nn.utils.clip_grad_norm_(active_grads, 1.0)
        optimizer.step()

        if (step + 1) % 10 == 0:
            accum_loss = (accum_loss_t / args.accum).item()
            dt = time.time() - t0
            tps = int(tokens_seen / dt) if dt > 0 else 0
            print(f"Step {step + 1} | Loss: {accum_loss:.4f} | "
                  f"PPL: {math.exp(min(accum_loss, 20)):.2f} | "
                  f"LR: {lr:.2e} | {tps:,} tok/s")
            
            # Update status JSON
            status["step"] = step + 1
            status["tok_s"] = tps
            status["loss"] = round(accum_loss, 4)
            status["timestamp"] = time.time()
            with open(status_path, "w") as f:
                json.dump(status, f, indent=2)

        if (step + 1) in EARLY_T0_CHECKPOINTS:
            torch.save({"model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step + 1},
                       os.path.join(args.out, f"t0_step_{step + 1}.pt"))
            print(f"[ckpt] early t0 coordinate saved (step {step + 1})")

        if (step + 1) % args.eval_interval == 0:
            losses = estimate_loss(model, train_mm, val_mm, args.eval_steps,
                                   args.batch_size, ctx, device, use_amp)
            print(f"[eval] step {step + 1} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | "
                  f"val_ppl {math.exp(min(losses['val'], 20)):.2f}")
            log["steps"].append(step + 1)
            log["train_loss"].append(losses["train"])
            log["val_loss"].append(losses["val"])
            with open(log_path, "w") as f:
                json.dump(log, f, indent=2)
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": raw_model.state_dict(), "step": step + 1,
                            "val_loss": losses["val"]},
                           os.path.join(args.out, "best.pt"))
                print(f"[ckpt] new best (val {losses['val']:.4f}) -> best.pt")

        if (step + 1) % args.ckpt_interval == 0:
            torch.save({"model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step + 1},
                       os.path.join(args.out, f"step_{step + 1}.pt"))
            _prune_checkpoints(args.out, args.keep_last)

        if (step + 1) % args.gen_interval == 0:
            print(f"[sample] {sample_text(model, sp, device)!r}")

    torch.save({"model": raw_model.state_dict(), "step": args.max_steps},
               os.path.join(args.out, "final.pt"))
    print(f"\nDone. Best val loss: {best_val:.4f}. Checkpoints in {args.out}/")
    status["status"] = "completed"
    status["step"] = args.max_steps
    status["timestamp"] = time.time()
    with open(status_path, "w") as f:
        json.dump(status, f, indent=2)


def train_ddp(rank, world_size, args):
    if os.environ.get("RION_GUI_RUNNING"):
        log_path = os.path.join(args.out, "pretrain.log")
        sys.stdout = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stderr = sys.stdout

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29571"
    os.environ["GLOO_SOCKET_IFNAME"] = "Loopback Pseudo-Interface 1"
    os.environ["TP_SOCKET_IFNAME"] = "Loopback Pseudo-Interface 1"
    
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29571", rank=rank, world_size=world_size)
    
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    use_amp = True
    
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    train_mm = np.memmap(os.path.join(args.data, "train.bin"),
                         dtype=np.uint16, mode="r")
    val_mm = np.memmap(os.path.join(args.data, "val.bin"),
                       dtype=np.uint16, mode="r")
    
    np.random.seed(42 + rank)
    
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)

    cfg = RionConfig.rion_500m(
        vocab_size=meta["vocab_size"],
        use_gradient_checkpointing=not args.no_checkpoint,
    )
    model = RionTransformer(cfg).to(device)
    
    with torch.no_grad():
        for p in model.parameters():
            p_cpu = p.cpu()
            dist.broadcast(p_cpu, src=0)
            p.copy_(p_cpu)
            
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr,
                                  betas=(0.9, 0.95), weight_decay=0.1)

    start_step = 0
    if args.resume:
        if rank == 0:
            print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt.get("step", 0)

    with torch.no_grad():
        for p in model.parameters():
            p_cpu = p.cpu()
            dist.broadcast(p_cpu, src=0)
            p.copy_(p_cpu)

    raw_model = model
    if args.compile:
        if rank == 0:
            print("Compiling model (first step will be slow) ...")
        model = torch.compile(model)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "training_log.json")
    
    if rank == 0:
        log = json.load(open(log_path)) if os.path.exists(log_path) else \
            {"steps": [], "train_loss": [], "val_loss": []}
        
        # If resuming, truncate log lists to only keep entries up to start_step
        if args.resume and log.get("steps"):
            valid_indices = [i for i, step in enumerate(log["steps"]) if step <= start_step]
            log["steps"] = [log["steps"][i] for i in valid_indices]
            if "train_loss" in log:
                log["train_loss"] = [log["train_loss"][i] for i in valid_indices]
            if "val_loss" in log:
                log["val_loss"] = [log["val_loss"][i] for i in valid_indices]
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log, f, indent=2)

        best_val = min(log["val_loss"]) if log["val_loss"] else float("inf")
    else:
        best_val = float("inf")

    ctx = cfg.context_length
    if rank == 0:
        print(f"Max steps: {args.max_steps:,}")
        
    status_path = os.path.join(args.out, "pretrain_status.json")

    total_accum = args.accum
    if rank == 0:
        local_accum = max(1, round(total_accum * 11 / 16))
    else:
        local_accum = max(1, total_accum - max(1, round(total_accum * 11 / 16)))

    model.train()
    t0 = time.time()
    tokens_seen = 0

    for step in range(start_step, args.max_steps):
        # Check for pause flag file on rank 0 and broadcast to all ranks to prevent deadlock
        pause_tensor = torch.tensor([0], dtype=torch.int, device="cpu")
        if rank == 0:
            pause_flag_file = os.path.join(args.out, "PAUSE")
            if os.path.exists(pause_flag_file):
                pause_tensor[0] = 1
        dist.broadcast(pause_tensor, src=0)

        if pause_tensor[0] == 1:
            if rank == 0:
                pause_flag_file = os.path.join(args.out, "PAUSE")
                print(f"\n[pause] Pause flag detected. Saving checkpoint at step {step}...")
                torch.save({
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step
                }, os.path.join(args.out, "pause.pt"))
                print(f"[pause] Checkpoint saved -> pause.pt. Exiting.")
                try:
                    os.remove(pause_flag_file)
                except Exception:
                    pass
                with open(status_path, "r") as f:
                    status = json.load(f)
                status["status"] = "paused"
                status["step"] = step
                status["timestamp"] = time.time()
                with open(status_path, "w") as f:
                    json.dump(status, f, indent=2)
            dist.barrier()
            dist.destroy_process_group()
            return

        lr = get_lr(step, args.warmup, args.max_steps, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss_t = None
        for _ in range(local_accum):
            x, y = get_batch(train_mm, args.batch_size, ctx, device)
            tokens_seen += x.numel()
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            (loss / total_accum).backward()
            ld = loss.detach()
            accum_loss_t = ld if accum_loss_t is None else accum_loss_t + ld

        # Synchronize gradients via CPU Gloo using a flat tensor (much faster)
        with torch.no_grad():
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if grads:
                # Concatenate all gradients into a single flat tensor on GPU
                flat_grad_gpu = torch.cat([g.flatten() for g in grads])
                # Copy to CPU (Gloo on Windows requires CPU tensors)
                flat_grad_cpu = flat_grad_gpu.cpu()
                # All-reduce SUM
                dist.all_reduce(flat_grad_cpu, op=dist.ReduceOp.SUM)
                # Copy back to GPU
                flat_grad_gpu.copy_(flat_grad_cpu, non_blocking=True)
                # Unpack flat tensor back into original gradients
                offset = 0
                for g in grads:
                    numel = g.numel()
                    g.copy_(flat_grad_gpu[offset:offset+numel].view_as(g), non_blocking=True)
                    offset += numel
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % 10 == 0:
            loss_cpu = torch.tensor([accum_loss_t.item()], device="cpu")
            dist.all_reduce(loss_cpu, op=dist.ReduceOp.SUM)
            accum_loss = loss_cpu.item() / total_accum
            
            tokens_cpu = torch.tensor([float(tokens_seen)], device="cpu")
            dist.all_reduce(tokens_cpu, op=dist.ReduceOp.SUM)
            global_tokens_seen = int(tokens_cpu.item())
            
            dt = time.time() - t0
            tps = int(global_tokens_seen / dt) if dt > 0 else 0
            
            if rank == 0:
                print(f"Step {step + 1} | Loss: {accum_loss:.4f} | "
                      f"PPL: {math.exp(min(accum_loss, 20)):.2f} | "
                      f"LR: {lr:.2e} | {tps:,} tok/s")
                
                with open(status_path, "r") as f:
                    status = json.load(f)
                status["step"] = step + 1
                status["tok_s"] = tps
                status["loss"] = round(accum_loss, 4)
                status["timestamp"] = time.time()
                with open(status_path, "w") as f:
                    json.dump(status, f, indent=2)

        if (step + 1) in EARLY_T0_CHECKPOINTS:
            if rank == 0:
                torch.save({"model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step + 1},
                           os.path.join(args.out, f"t0_step_{step + 1}.pt"))
                print(f"[ckpt] early t0 coordinate saved (step {step + 1})")

        if (step + 1) % args.eval_interval == 0:
            losses = estimate_loss(model, train_mm, val_mm, args.eval_steps,
                                   args.batch_size, ctx, device, use_amp)
            train_loss_t = torch.tensor([losses["train"]], device="cpu")
            val_loss_t = torch.tensor([losses["val"]], device="cpu")
            dist.all_reduce(train_loss_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_t, op=dist.ReduceOp.SUM)
            
            mean_train_loss = train_loss_t.item() / world_size
            mean_val_loss = val_loss_t.item() / world_size
            
            if rank == 0:
                print(f"[eval] step {step + 1} | train {mean_train_loss:.4f} | "
                      f"val {mean_val_loss:.4f} | "
                      f"val_ppl {math.exp(min(mean_val_loss, 20)):.2f}")
                log["steps"].append(step + 1)
                log["train_loss"].append(mean_train_loss)
                log["val_loss"].append(mean_val_loss)
                with open(log_path, "w") as f:
                    json.dump(log, f, indent=2)
                if mean_val_loss < best_val:
                    best_val = mean_val_loss
                    torch.save({"model": raw_model.state_dict(), "step": step + 1,
                                "val_loss": mean_val_loss},
                               os.path.join(args.out, "best.pt"))
                    print(f"[ckpt] new best (val {mean_val_loss:.4f}) -> best.pt")

        if (step + 1) % args.ckpt_interval == 0:
            if rank == 0:
                torch.save({"model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step + 1},
                           os.path.join(args.out, f"step_{step + 1}.pt"))

        if (step + 1) % args.gen_interval == 0:
            if rank == 0:
                print(f"[sample] {sample_text(model, sp, device)!r}")

    if rank == 0:
        torch.save({"model": raw_model.state_dict(), "step": args.max_steps},
                   os.path.join(args.out, "final.pt"))
        print(f"\nDone. Best val loss: {best_val:.4f}. Checkpoints in {args.out}/")
        
        with open(status_path, "r") as f:
            status = json.load(f)
        status["status"] = "completed"
        status["step"] = args.max_steps
        status["timestamp"] = time.time()
        with open(status_path, "w") as f:
            json.dump(status, f, indent=2)
            
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Pretrain Rion-500M (memmap corpus)")
    parser.add_argument("--data", default="data/pretrain_v2")
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--out", default="checkpoints/rion-500m")
    parser.add_argument("--model", default="500m",
                        choices=["125m", "350m", "500m", "1b", "4b"],
                        help="RionConfig size preset; use 4b for the grown "
                             "checkpoint's healing pretrain (must match --resume)")
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--max-lr", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=2.5e-5)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=40)
    parser.add_argument("--ckpt-interval", type=int, default=2500)
    parser.add_argument("--keep-last", type=int, default=3,
                        help="rolling step_*.pt checkpoints to retain (0 = keep all). "
                             "A 4b checkpoint is ~6.9 GB; unpruned a long run "
                             "fills the disk. best.pt/final.pt are never pruned")
    parser.add_argument("--gen-interval", type=int, default=2500)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile (native on Linux/CachyOS; triton-windows or WSL2 on Windows)")
    parser.add_argument("--fp8", action="store_true",
                        help="Blackwell FP8 linear training via torchao (requires torchao + --compile)")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="disable gradient checkpointing (~30 percent faster "
                             "if activations fit in VRAM)")
    parser.add_argument("--ckpt-every", type=int, default=1,
                        help="checkpoint every Nth block (1 = all blocks, 2 = half blocks "
                             "for ~15-20 percent faster backward if VRAM permits)")
    parser.add_argument("--gpu", type=str, default=None, help="(consumed pre-torch)")
    parser.add_argument("--optimizer", choices=["adamw", "muon", "soap", "apollo"], default="adamw",
                        help="adamw (default, fused), soap (second-order), muon "
                             "(2D matrices->Muon), or apollo (APOLLO-Mini rank-1 low-VRAM)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed data order + model init (single-GPU path). Off by default.")
    parser.add_argument("--cautious", action="store_true",
                        help="Cautious mask (arXiv:2411.16085): apply only update coords that agree "
                             "in sign with the gradient. adamw (incl. under --badam) and muon.")
    parser.add_argument("--badam", action="store_true",
                        help="block-coordinate training: optimizer state for ONE "
                             "transformer block at a time, model resident in bf16. "
                             "REQUIRED at --model 4b (full fp32 AdamW needs ~51 GiB)")
    parser.add_argument("--stop-at", type=int, default=None,
                        help="single-GPU: end the run at this step while the lr schedule still follows "
                             "--max-steps (short A/B probes at the real long-run lr)")
    parser.add_argument("--fused-step", action="store_true",
                        help="LOMO-style: step each tensor inside backward and free its grad at once, "
                             "so all layers train with no gradient buffer (needs --accum 1). "
                             "Use with --optimizer apollo at --model 4b.")
    parser.add_argument("--switch-block-every", type=int, default=100,
                        help="BAdam: optimizer steps between block switches")
    parser.add_argument("--precond-freq", type=int, default=10,
                        help="SOAP preconditioner eigendecomposition interval")
    parser.add_argument("--muon-lr", type=float, default=0.02,
                        help="Muon learning rate for weight matrices (sanity-check vs AdamW early loss)")
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    args = parser.parse_args()

    # Determine start step to write initial status accurately
    start_step = 0
    if args.resume:
        try:
            _hdr = torch.load(args.resume, map_location="cpu", weights_only=False)
            start_step = _hdr.get("step", 0)
            del _hdr
        except Exception:
            pass

    is_ddp = False
    sel = args.gpu
    if sel is None:
        sel = os.environ.get("RION_GPU", "blackwell")
    if sel == "both":
        is_ddp = True
        if args.optimizer == "muon":
            raise SystemExit("[muon] DDP/both-GPU path not wired yet -- "
                             "run single-GPU, e.g. --gpu blackwell or --gpu 5070")

    os.makedirs(args.out, exist_ok=True)
    status_path = os.path.join(args.out, "pretrain_status.json")

    # Clear the old log file on fresh runs (if not resuming) and not run under GUI redirection
    if not args.resume and not os.environ.get("RION_GUI_RUNNING"):
        log_path = os.path.join(args.out, "pretrain.log")
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except Exception:
                pass

    # Update state file prior to starting process
    status = {
        "pid": os.getpid(),
        "gpu_mode": "both" if is_ddp else sel,
        "step": start_step,
        "status": "running",
        "timestamp": time.time(),
        "tok_s": 0,
        "loss": 0.0
    }
    with open(status_path, "w") as f:
        json.dump(status, f, indent=2)

    if is_ddp:
        import torch.multiprocessing as mp
        print("Launching Asymmetric DDP pretraining on both GPUs...")
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        mp.spawn(train_ddp, args=(2, args), nprocs=2, join=True)
    else:
        train_single(args)


if __name__ == "__main__":
    main()
