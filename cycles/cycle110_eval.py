"""Cycle 110 eval: loss per held-out source, each document read whole (no window cuts).

For chat and notes sources the score is the loss on the LAST assistant reply only (the tokens after the last
"### Assistant:"), with everything before it in view: what the model would have to produce. For knowledge it's
the loss on every token of the document. Same documents for every model, picked with a fixed seed.

    python cycles/cycle110_eval.py --ckpt checkpoints/x/best.pt --model 4b --name stage1 --ctx 4096
Results append to data/cycle110/eval.jsonl.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rion_transformer import RionConfig, load_for_inference  # noqa: E402

EOS = 2
MARK = [39, 39, 39, 15808, 31957]          # "### Assistant:" in tokenizer_v2 (without its leading space piece)
SOURCES = ["rag_far_back", "rag", "ultrachat", "smoltalk", "oasst", "knowledge"]


def last_mark_end(doc):
    """Index just past the last "### Assistant:" in a token list, or -1."""
    n = len(MARK)
    for i in range(len(doc) - n, -1, -1):
        if doc[i:i + n] == MARK:
            return i + n
    return -1


@torch.inference_mode()
def answer_losses(model, x, y, start, chunk=1024):
    """Per-token loss from position `start` on, using little memory.

    model(x) keeps every layer's key/value copy (about 4.4 GB for the 4B at 8K) and the full logits. Here each
    layer's copy is dropped as soon as the layer is done, and the output head runs in chunks only over the
    scored tokens, so the 4B fits at 8K on 16 GB."""
    h = model.tok_emb(x)
    for block in model.blocks:
        h, _ = block(h, model.rope_freqs)
    h = model.final_norm(h[0, start:])
    out = []
    for s in range(0, h.size(0), chunk):
        logits = model.lm_head(h[s:s + chunk]).float()
        out.append(F.cross_entropy(logits, y[start + s:start + s + chunk], reduction="none"))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", choices=["500m", "4b"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/stage1_mix")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--per-source", type=int, default=300)
    ap.add_argument("--out", default="data/cycle110/eval.jsonl")
    args = ap.parse_args()
    os.chdir(ROOT)
    dev = torch.device("cuda")
    over = {"vocab_size": 32000, "context_length": args.ctx}
    if args.rope_theta:
        over["rope_theta"] = args.rope_theta
    cfg = getattr(RionConfig, f"rion_{args.model}")(**over)
    model = load_for_inference(cfg, args.ckpt, torch.bfloat16, dev).eval()
    row = {"name": args.name, "ckpt": args.ckpt, "model": args.model, "ctx": args.ctx,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for src in SOURCES:
        f = os.path.join(args.data, f"val_{src}.bin")
        if not os.path.exists(f):
            continue
        v = np.fromfile(f, dtype=np.uint16)
        docs = [d.tolist() for d in np.split(v, np.flatnonzero(v == EOS) + 1) if len(d) > 8]
        random.Random(0).shuffle(docs)
        tot, n_tok, used = 0.0, 0, 0
        for d in docs:
            d = d[-(args.ctx + 1):]                       # longer than the window: keep the end
            start = 0
            if src != "knowledge":
                start = last_mark_end(d)
                if start < 0 or start >= len(d) - 1:
                    continue
            x = torch.tensor(d[:-1], device=dev)[None]
            y = torch.tensor(d[1:], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = answer_losses(model, x, y, max(0, start - 1))
            tot += lo.sum().item()
            n_tok += lo.numel()
            used += 1
            if used >= args.per_source:
                break
        row[src] = round(tot / max(n_tok, 1), 4)
        row[f"{src}_docs"] = used
        print(f"{args.name} {src:13s} loss {row[src]:.4f} (ppl {math.exp(row[src]):.2f}) over {used} docs, "
              f"{n_tok:,} tokens", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
