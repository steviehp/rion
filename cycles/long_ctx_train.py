"""Run cycles/pretrain_500m.py with extras patched in at runtime, so the trainer and src/rion_transformer.py stay
untouched. Every argument after `--` goes to the trainer unchanged.

    --ctx N --rope-theta T  train at a different context length / RoPE base than the model preset
    --aligned               whole-document windows from a packed set (cycles/aligned_windows.py); --data must be packed
    --liger PARTS           Liger fused kernels (cycles/liger_patch.py): rmsnorm,swiglu,flce
    --fresh                 continue from --resume's weights but start at step 0 with no saved optimizer state,
                            so warmup and the cosine schedule run fresh over the new data

    python cycles/long_ctx_train.py --aligned --liger rmsnorm,swiglu,flce --fresh -- \\
        --model 4b --data data/stage1_mix_aligned --resume checkpoints/rion-4b-heal-c92/soup_last3.pt ...
"""
import argparse
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "cycles"))
import torch  # noqa: E402
from src.rion_transformer import RionConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=None)
ap.add_argument("--rope-theta", type=float, default=None, help="RoPE base; default keeps the preset's")
ap.add_argument("--aligned", action="store_true")
ap.add_argument("--liger", default="")
ap.add_argument("--fresh", action="store_true")
args, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]


def _flag(name):
    return rest[rest.index(name) + 1] if name in rest else None


if args.ctx or args.rope_theta:
    for name in ("rion_500m", "rion_4b"):
        base = getattr(RionConfig, name)

        def preset(_base=base, **overrides):
            if args.ctx:
                overrides.setdefault("context_length", args.ctx)
            if args.rope_theta:
                overrides.setdefault("rope_theta", args.rope_theta)
            return _base(**overrides)
        setattr(RionConfig, name, staticmethod(preset))

if args.liger:
    import liger_patch
    print(f"long_ctx_train: Liger kernels: {','.join(liger_patch.apply(args.liger))}", flush=True)

if args.fresh:
    resume = _flag("--resume")
    _load = torch.load

    def load(f, *a, **k):
        ck = _load(f, *a, **k)
        if isinstance(f, str) and resume and os.path.abspath(f) == os.path.abspath(resume) and isinstance(ck, dict):
            ck = {"model": ck["model"], "step": 0}             # weights only: fresh step count and optimizer
        return ck
    torch.load = load

path = os.path.join(ROOT, "cycles", "pretrain_500m.py")
spec = importlib.util.spec_from_file_location("pretrain_500m", path)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

if args.aligned:
    import aligned_windows
    data = _flag("--data") or "data/pretrain_v2"
    meta = json.load(open(os.path.join(data, "meta.json")))
    assert meta.get("packed_row"), f"--aligned needs a packed set; {data} is not (see cycles/aligned_windows.py)"
    train_bin = os.path.abspath(os.path.join(data, "train.bin"))
    _get_batch = trainer.get_batch

    def get_batch(mm, batch_size, ctx, device):
        if os.path.abspath(getattr(mm, "filename", "") or "") == train_bin:
            assert ctx + 1 == meta["packed_row"], f"rows are {meta['packed_row']} tokens, ctx is {ctx}"
            return aligned_windows.aligned_batch(mm, batch_size, ctx, device, pad=meta["pad"])
        return _get_batch(mm, batch_size, ctx, device)
    trainer.get_batch = get_batch

print(f"long_ctx_train: ctx={args.ctx or 'preset'} rope_theta={args.rope_theta or 'preset'} "
      f"aligned={args.aligned} liger={args.liger or 'off'} fresh={args.fresh}", flush=True)
sys.argv = [path, *rest]
trainer.main()
