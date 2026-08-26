"""
sweep_throughput.py -- measure real pretraining throughput for the grown model.

Why: the healing-pretrain estimate rests on a tok/s number, and the only figure
we had (~680) came from SFT on SHORT sequences (mean 291 tok). Pretraining runs
full 1024-token windows off the memmap, which is a different workload. This
sweeps the knobs that plausibly matter and reports measured tok/s + peak VRAM so
the "train a slice vs tune for speed vs shrink the model" decision is made on
data instead of extrapolation.

Knobs swept:
  batch/accum      -- same tokens per optimizer step, different microbatch size
  --optim          -- SOAP's eigendecomposition cost vs AdamW
  switch_block_every -- BAdam clears base-optimizer state on every switch, and
                      SOAP then burns a step re-initialising its preconditioner
  gradient checkpointing -- recompute vs memory
  torch.compile    -- compiled once, amortised over a long run

MEASUREMENT WARNING (2026-08-25, learned the hard way): at ~8 total steps per
config this rig has ~1.9x run-to-run noise. Proof: `--grid precond` interleaves
precondition_frequency 10 vs 50, but SOAP only eigendecomposes when
state['step'] % frequency == 0, and state['step'] never exceeds ~7 here -- so
all six runs did IDENTICAL work and still spanned 2,902-5,437 tok/s. Treat any
single-run difference under ~2x as noise. Only two findings survived repetition:
b1xa16 beats b2xa8 (reproduced across independent runs), and the overall
magnitude (~3-5k tok/s at b1xa16). Knob-level rankings need far more steps per
config, locked GPU clocks and an otherwise-idle card.

Usage:
  python cycles/sweep_throughput.py --model 4b --gpu 5070
  python cycles/sweep_throughput.py --model 4b --steps 4 --warmup 2 --json results/sweep.json
  python cycles/sweep_throughput.py --model 4b --grid precond   # noise demo
"""
import os
import sys
import json
import time
import argparse

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _select_gpu():
    """Pin by name BEFORE torch import (same scheme as the training scripts).

    NB: '--gpu blackwell' matches the RTX PRO 2000 Blackwell, not the 5070 Ti.
    """
    import subprocess
    sel = None
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            sel = a.split("=", 1)[1]
    if not sel:
        return
    # An EXPLICIT --gpu must override an ambient CUDA_VISIBLE_DEVICES. The
    # training scripts return early when that env var is already set, which
    # silently sends the run to whatever the shell happened to export -- this
    # machine's profile exports CUDA_VISIBLE_DEVICES=1 (the PRO 2000), so
    # `--gpu 5070` was being ignored and the sweep ran on the full card.
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if prev:
        print(f"[gpu-select] overriding inherited CUDA_VISIBLE_DEVICES={prev}")
        del os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
    except Exception:
        return
    for line in out.strip().splitlines():
        idx, uuid, name = (p.strip() for p in line.split(",", 2))
        if sel == idx or sel.lower() in name.lower() or sel == uuid:
            os.environ["CUDA_VISIBLE_DEVICES"] = idx
            print(f"[gpu-select] pinned to {name} ({idx})")
            return


if __name__ == "__main__":
    _select_gpu()

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig, cast_params_


def get_batch(mm, batch_size, ctx, device, rng):
    ix = rng.integers(0, len(mm) - ctx - 1, size=batch_size)
    x = torch.from_numpy(np.stack([mm[i:i + ctx].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([mm[i + 1:i + 1 + ctx].astype(np.int64) for i in ix]))
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def run_config(cfg_name, model_preset, mm, device, *, batch_size, accum, optim,
               badam, switch_every, grad_ckpt, compile_model, steps, warmup, seed,
               precond_freq=10, max_precond_dim=10000, empty_cache_every_step=None):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)

    cfg = getattr(RionConfig, f"rion_{model_preset}")()
    cfg.use_gradient_checkpointing = grad_ckpt

    # Construct ON the GPU and, for bf16 runs, directly IN bf16. Building on CPU
    # in fp32 first means ~14 GB of host-side init per config (minutes of pure
    # CPU) and a 14 GB transfer -- for a sweep that rebuilds 7 times, that is
    # the entire runtime. torch.polar in precompute_rope_frequencies calls
    # .float() explicitly, so the complex buffer survives the default-dtype
    # switch.
    print("  building model ...", flush=True)
    t_build = time.time()
    old_dtype = torch.get_default_dtype()
    if badam:
        torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            model = RionTransformer(cfg)
    finally:
        torch.set_default_dtype(old_dtype)
    model.train()
    print(f"  built in {time.time()-t_build:.0f}s", flush=True)

    if empty_cache_every_step is not None:
        import src.optim.block_optim as _bo
        _bo.EMPTY_CACHE_EVERY_STEP = empty_cache_every_step

    if optim == "soap":
        from src.optim import SOAP
        # max_precond_dim matters enormously: rion's FFN matrices are d_ff wide
        # (5632 at the 4b), and the 10000 default means SOAP builds and
        # eigendecomposes a 5632x5632 preconditioner. Capping below d_ff makes
        # SOAP skip that dimension entirely.
        base = SOAP(model.parameters(), lr=1e-5, betas=(0.95, 0.95),
                    weight_decay=0.01, precondition_frequency=precond_freq,
                    max_precond_dim=max_precond_dim)
    else:
        base = torch.optim.AdamW(model.parameters(), lr=1e-5,
                                 betas=(0.9, 0.95), weight_decay=0.1)
    if badam:
        from src.optim import BlockOptimizer
        opt = BlockOptimizer(
            base_optimizer=base, named_parameters_list=list(model.named_parameters()),
            block_prefix_list=[[f"blocks.{i}."] for i in range(cfg.n_layers)],
            switch_block_every=switch_every, switch_mode="random",
            active_modules=["final_norm."], verbose=0)
    else:
        opt = base

    net = torch.compile(model) if compile_model else model
    ctx_len = cfg.context_length
    tok_per_step = batch_size * accum * ctx_len

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = get_batch(mm, batch_size, ctx_len, device, rng)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = net(x, y)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    try:
        for i in range(warmup):          # includes compile time on step 1
            one_step()
            print(f"  warmup {i+1}/{warmup}", flush=True)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            one_step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        tps = steps * tok_per_step / dt
        peak = torch.cuda.max_memory_allocated() / 2**30
        result = {"config": cfg_name, "tok_s": round(tps), "peak_gib": round(peak, 2),
                  "s_per_step": round(dt / steps, 2), "tok_per_step": tok_per_step,
                  "batch_size": batch_size, "accum": accum, "optim": optim,
                  "badam": badam, "switch_every": switch_every,
                  "grad_ckpt": grad_ckpt, "compile": compile_model, "oom": False}
    except torch.cuda.OutOfMemoryError:
        result = {"config": cfg_name, "tok_s": 0, "peak_gib": None, "oom": True,
                  "batch_size": batch_size, "accum": accum, "optim": optim,
                  "badam": badam, "switch_every": switch_every,
                  "grad_ckpt": grad_ckpt, "compile": compile_model}
        print(f"  OOM")

    del model, net, opt, base
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser(description="Throughput sweep for pretraining")
    ap.add_argument("--model", default="4b")
    ap.add_argument("--data", default="data/pretrain_v2")
    ap.add_argument("--steps", type=int, default=4, help="timed optimizer steps")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=str, default=None, help="(consumed pre-torch)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--grid", default="full",
                    choices=["full", "confirm", "soap", "precond", "heal"],
                    help="confirm = fewer configs, more steps, baseline repeated last")
    ap.add_argument("--skip-compile", action="store_true",
                    help="torch.compile on a 66-layer model can take many minutes")
    args = ap.parse_args()

    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    mm = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    print(f"Corpus: {len(mm)/1e9:.2f}B tokens\n")

    # (name, batch, accum, optim, badam, switch, grad_ckpt, compile)
    if args.grid == "confirm":
        # Fewer configs, more steps each, and the baseline repeated LAST as an
        # ordering control: the first config absorbs one-time CUDA context and
        # kernel-selection cost, which the 4-step full sweep could not absorb.
        grid = [
            ("warmup throwaway",              1, 4, "soap",  True,  50, True, False),
            ("baseline soap b2xa8",           2, 8, "soap",  True,  50, True, False),
            ("b1xa16 soap",                   1, 16, "soap", True,  50, True, False),
            ("b1xa16 adamw",                  1, 16, "adamw", True, 50, True, False),
            ("adamw b2xa8",                   2, 8, "adamw", True,  50, True, False),
            ("baseline soap b2xa8 (REPEAT)",  2, 8, "soap",  True,  50, True, False),
        ]
    else:
        grid = [
            ("baseline soap+badam b2xa8",     2, 8, "soap",  True,   50, True,  False),
            ("bigger microbatch b4xa4",       4, 4, "soap",  True,   50, True,  False),
            ("small microbatch b1xa16",       1, 16, "soap", True,   50, True,  False),
            ("rare switching (400)",          2, 8, "soap",  True,  400, True,  False),
            ("adamw instead of soap",         2, 8, "adamw", True,   50, True,  False),
            ("no grad checkpointing",         2, 8, "soap",  True,   50, False, False),
        ]
        if not args.skip_compile:
            grid.append(("b4xa4 + torch.compile", 4, 4, "soap", True, 50, True, True))

    if args.grid == "heal":
        # The EXACT healing-run config, repeated so the ~1.9x single-run spread
        # averages out. Run this per-GPU to get a real days-to-completion figure
        # instead of scaling one card's number by a spec-sheet ratio.
        grid = [("warmup throwaway", 1, 4, "adamw", True, 100, True, False, {})]
        for i in range(4):
            grid.append((f"heal b1xa16 #{i+1}", 1, 16, "adamw", True, 100, True,
                         False, {}))
    elif args.grid == "precond":
        # precond_freq=50 measured ~1.9x faster than the default 10, but this
        # rig's run-to-run spread is +-20-30% (soap once measured FASTER than
        # adamw, which cannot be real). Interleave the two settings so drift
        # cancels instead of aliasing onto whichever ran first.
        grid = [("warmup throwaway", 1, 4, "soap", True, 50, True, False, {})]
        for i in range(3):
            grid.append((f"freq10 #{i+1}", 1, 16, "soap", True, 50, True, False,
                         {"precond_freq": 10}))
            grid.append((f"freq50 #{i+1}", 1, 16, "soap", True, 50, True, False,
                         {"precond_freq": 50}))
    elif args.grid == "soap":
        # Why is SOAP ~7s/optimizer-step? Isolate the two suspects: the
        # 5632x5632 FFN preconditioner, and how often it is eigendecomposed.
        # All at b1xa16 (the fastest shape found) with adamw as the ceiling.
        grid = [
            ("warmup throwaway",             1, 4,  "soap",  True, 50, True, False, {}),
            ("soap default (precond 10000)", 1, 16, "soap",  True, 50, True, False, {}),
            ("soap max_precond_dim=2048",    1, 16, "soap",  True, 50, True, False,
             {"max_precond_dim": 2048}),
            ("soap precond_freq=50",         1, 16, "soap",  True, 50, True, False,
             {"precond_freq": 50}),
            ("soap dim2048 + freq50",        1, 16, "soap",  True, 50, True, False,
             {"max_precond_dim": 2048, "precond_freq": 50}),
            ("soap dim2048 + empty_cache ON", 1, 16, "soap", True, 50, True, False,
             {"max_precond_dim": 2048, "empty_cache_every_step": True}),
            ("adamw ceiling",                1, 16, "adamw", True, 50, True, False, {}),
        ]

    results = []
    for entry in grid:
        name, bs, acc, optim, badam, switch, gc, comp = entry[:8]
        extra = entry[8] if len(entry) > 8 else {}
        print(f"--- {name} ---", flush=True)
        r = run_config(name, args.model, mm, device, batch_size=bs, accum=acc,
                       optim=optim, badam=badam, switch_every=switch, grad_ckpt=gc,
                       compile_model=comp, steps=args.steps, warmup=args.warmup,
                       seed=args.seed, **extra)
        results.append(r)
        if not r.get("oom"):
            print(f"  {r['tok_s']:,} tok/s | {r['peak_gib']} GiB | "
                  f"{r['s_per_step']}s/step\n", flush=True)

    ok = [r for r in results if not r.get("oom")]
    ok.sort(key=lambda r: -r["tok_s"])
    print("=" * 74)
    print(f"{'config':<32}{'tok/s':>10}{'peak GiB':>10}{'s/step':>9}{'7B tokens':>12}")
    print("=" * 74)
    for r in results:
        if r.get("oom"):
            print(f"{r['config']:<32}{'OOM':>10}")
            continue
        days = 7e9 / r["tok_s"] / 86400
        print(f"{r['config']:<32}{r['tok_s']:>10,}{r['peak_gib']:>10}"
              f"{r['s_per_step']:>9}{days:>11.1f}d")
    if ok:
        best, base = ok[0], next((r for r in results if "baseline" in r["config"]), None)
        print("=" * 74)
        print(f"fastest: {best['config']} at {best['tok_s']:,} tok/s")
        if base and base.get("tok_s"):
            print(f"speedup vs baseline: {best['tok_s']/base['tok_s']:.2f}x  "
                  f"({7e9/base['tok_s']/86400:.0f}d -> {7e9/best['tok_s']/86400:.0f}d "
                  f"for one epoch over 7B tokens)")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(results, open(args.json, "w"), indent=2)
        print(f"\nJSON -> {args.json}")


if __name__ == "__main__":
    main()
