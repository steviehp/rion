"""Standalone val loss for a Rion checkpoint, on the trainer's own fixed val windows.

Same protocol as cycles/pretrain_500m.py:estimate_loss (np seed 1234, random windows of ctx tokens
from data/pretrain_v2/val.bin, mean token CE), so numbers line up with the train.log [eval] lines when
--eval-steps matches. Used by cycles/post_heal_autopilot.sh to pick between the last checkpoint, the
3-checkpoint soup and best.pt. Paired: every checkpoint sees the exact same windows.

Memory-safe for rion-4b: built on the meta device, checkpoint mmap'd and assigned (no fp32 copy).

  python cycles/eval_ckpt_val.py --ckpt checkpoints/rion-4b-heal-c92/best.pt --model 4b --eval-steps 256
"""
import argparse
import datetime
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionConfig, RionTransformer, precompute_rope_frequencies, cast_params_  # noqa: E402


def load(ckpt, model, dtype, device):
    cfg = getattr(RionConfig, f"rion_{model}")(vocab_size=32000, use_gradient_checkpointing=False)
    with torch.device("meta"):
        m = RionTransformer(cfg)
    ck = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    m.load_state_dict(sd, assign=True)
    m.lm_head.weight = m.tok_emb.weight
    m.register_buffer("rope_freqs", precompute_rope_frequencies(
        cfg.d_model // cfg.n_heads, cfg.context_length, cfg.rope_theta), persistent=False)
    if next(m.parameters()).dtype != dtype:
        cast_params_(m, dtype)
    return m.eval().to(device), cfg


@torch.no_grad()
def val_loss(m, ctx, steps, device, data="data/pretrain_v2"):
    mm = np.memmap(os.path.join(data, "val.bin"), dtype=np.uint16, mode="r")
    np.random.seed(1234)
    total = 0.0
    for _ in range(steps):
        i = int(np.random.randint(0, len(mm) - ctx - 1, size=1, dtype=np.int64)[0])
        x = torch.from_numpy(np.asarray(mm[i:i + ctx], dtype=np.int64))[None].to(device)
        y = torch.from_numpy(np.asarray(mm[i + 1:i + ctx + 1], dtype=np.int64))[None].to(device)
        _, loss = m(x, y, return_logits=False)
        total += loss.item()
    return total / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="4b")
    ap.add_argument("--eval-steps", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--ctx", type=int, default=0, help="override context (0 = model's)")
    ap.add_argument("--json", default=None, help="append a JSON line here")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t0 = time.time()
    m, cfg = load(a.ckpt, a.model, torch.bfloat16 if a.dtype == "bf16" else torch.float32, dev)
    ctx = a.ctx or cfg.context_length
    vl = val_loss(m, ctx, a.eval_steps, dev)
    r = {"ckpt": a.ckpt, "val_loss": round(vl, 5), "val_ppl": round(math.exp(min(vl, 20)), 3),
         "windows": a.eval_steps, "ctx": ctx, "secs": round(time.time() - t0, 1),
         "time": datetime.datetime.now().isoformat(timespec="seconds")}
    print("RESULT_JSON:" + json.dumps(r), flush=True)
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
