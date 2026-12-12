"""
cycle105_mix_sweep.py  --  Which pretraining data mix makes the best Rion? (Cycle 105, RegMix-style)

Trains many small RionTransformers from scratch, each on a different mix of the domains built by
cycle105_build_domains.py, at two sizes (~25M and ~100M) with the SAME token budget per size, then
scores every model on the same held-out sets:

  - each domain's own val split (general skill per domain), and
  - "rag": Rion's real job, the rag_sft_v2_mt16 val set (answer from retrieved passages), loss on the
    answer tokens only. This set is never trained on, so it is the fair target.

The 25M runs are cheap enough to cover many mixes and fit a regression (cycle105_analyze.py). The
100M runs repeat the same mixes to check the ranking survives scaling.

Every run appends one JSON line to data/mix_domains/results.jsonl, so the sweep resumes where it
stopped. Runs only on the GPU it is given (the launcher pins the T2000).

  python cycles/cycle105_mix_sweep.py --make-mixes                 # write mixes.json
  python cycles/cycle105_mix_sweep.py --run --size 25m             # all pending 25M runs
  python cycles/cycle105_mix_sweep.py --run --size 100m --limit 1  # one pending 100M run
  python cycles/cycle105_mix_sweep.py --bench                      # tokens/s per size
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.rion_transformer import RionConfig, RionTransformer  # noqa: E402

ROOT = "data/mix_domains"
DOMAINS = ["fineweb_edu", "dclm", "wiki", "cosmopedia", "math", "code", "qa", "tinystories"]
CTX = 512
RAG_VAL = "data/rag_sft_v2_mt16/val.pt"

SIZES = {
    # name: (config overrides, tokens per run, micro-batch, accum, peak lr)
    # Sized for the Quadro T2000 (~2.7 GB free next to the desktop, no tensor cores): fp32 runs
    # ~7k tok/s at 25M and ~1.5k tok/s at 100M, so 6M tokens is ~15 min / ~70 min per run.
    # 16k tokens per optimizer step at both sizes.
    "25m": (dict(n_layers=8, n_heads=6, d_model=384, d_ff=1024), 6_000_000, 8, 4, 1.5e-3),
    "100m": (dict(n_layers=16, n_heads=10, d_model=640, d_ff=1728, use_gradient_checkpointing=True),
             6_000_000, 4, 8, 8e-4),
}

# Hand-picked mixes, always run first. The rest are random draws (RegMix).
DESIGNED = {
    "current": {"fineweb_edu": 0.9, "tinystories": 0.1},
    "proposal": {"fineweb_edu": 0.30, "dclm": 0.25, "code": 0.12, "wiki": 0.10,
                 "cosmopedia": 0.08, "math": 0.08, "qa": 0.05, "tinystories": 0.02},
    "uniform": {d: 1 / 8 for d in DOMAINS},
    "web_only": {"fineweb_edu": 0.5, "dclm": 0.5},
    "llama_like": {"fineweb_edu": 0.25, "dclm": 0.25, "math": 0.25, "code": 0.17, "wiki": 0.08},
    "smol_like": {"fineweb_edu": 0.35, "dclm": 0.25, "cosmopedia": 0.15, "code": 0.12, "math": 0.08,
                  "wiki": 0.05},
    "knowledge": {"fineweb_edu": 0.35, "wiki": 0.3, "cosmopedia": 0.2, "qa": 0.1, "dclm": 0.05},
    "qa_heavy": {"fineweb_edu": 0.4, "wiki": 0.2, "qa": 0.15, "cosmopedia": 0.15, "dclm": 0.1},
}
QA_CAP = 0.15  # qa has ~7M tokens; above this a 60M-token run repeats it more than ~1.3x


def norm(w):
    w = {d: float(w.get(d, 0.0)) for d in DOMAINS}
    s = sum(w.values())
    return {d: v / s for d, v in w.items()}


def make_mixes(n_random, seed):
    rng = np.random.default_rng(seed)
    mixes = [{"id": k, "kind": "designed", "w": norm(v)} for k, v in DESIGNED.items()]
    i = 0
    while i < n_random:
        # vary sparsity: low alpha -> a few domains dominate, high alpha -> even mixes
        alpha = float(rng.choice([0.2, 0.5, 1.0, 2.0]))
        w = rng.dirichlet([alpha] * len(DOMAINS))
        if w[DOMAINS.index("qa")] > QA_CAP:
            continue
        mixes.append({"id": f"r{i:03d}", "kind": "random", "alpha": alpha,
                      "w": {d: float(x) for d, x in zip(DOMAINS, w)}})
        i += 1
    return mixes


class Domains:
    def __init__(self):
        self.train, self.val = {}, {}
        for d in DOMAINS:
            self.train[d] = np.memmap(os.path.join(ROOT, d, "train.bin"), dtype=np.uint16, mode="r")
            self.val[d] = np.memmap(os.path.join(ROOT, d, "val.bin"), dtype=np.uint16, mode="r")

    def batch(self, w, bsz, rng):
        names = list(w)
        p = np.array([w[n] for n in names])
        pick = rng.choice(len(names), size=bsz, p=p / p.sum())
        rows = []
        for j in pick:
            arr = self.train[names[j]]
            o = int(rng.integers(0, len(arr) - CTX - 1))
            rows.append(np.asarray(arr[o:o + CTX + 1], dtype=np.int64))
        x = torch.from_numpy(np.stack(rows))
        return x[:, :-1], x[:, 1:]


def val_windows(arr, n, seed):
    rng = np.random.default_rng(seed)
    offs = rng.integers(0, len(arr) - CTX - 1, size=n)
    return torch.from_numpy(np.stack([np.asarray(arr[o:o + CTX + 1], dtype=np.int64) for o in offs]))


def rag_set(n=400):
    """(tokens, targets) pairs from Rion's RAG val set; loss only on the answer tokens."""
    v = torch.load(RAG_VAL, weights_only=False)
    toks, offs, ls = v["tokens"], v["offsets"], v["label_start"]
    out = []
    for i in range(min(n, len(ls))):
        a, b, s = int(offs[i]), int(offs[i + 1]), int(ls[i])
        seq = toks[a:b].long()
        lab = s - a  # first answer token, relative to the example
        if len(seq) > CTX + 1:  # keep the end (the answer), drop the oldest context
            cut = len(seq) - (CTX + 1)
            seq, lab = seq[cut:], max(1, lab - cut)
        x, y = seq[:-1].clone(), seq[1:].clone()
        y[: max(0, lab - 1)] = -1
        if (y != -1).sum() == 0:
            continue
        out.append((x, y))
    return out


def fwd_loss(model, x, y):
    out = model(x, y, return_logits=False)
    return out[1]


def amp():
    """bf16 autocast where the GPU has it (Ampere+); plain fp32 on the T2000, where fp16
    without tensor cores measured 3x SLOWER than fp32 (2.0k vs 6.0k tok/s)."""
    ok = torch.cuda.get_device_capability()[0] >= 8
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=ok)


@torch.no_grad()
def evaluate(model, doms, rag, dev, dom_n=48):
    model.eval()
    res = {}
    for d in DOMAINS:
        xs = val_windows(doms.val[d], dom_n, seed=105)
        tot = 0.0
        for i in range(0, len(xs), 8):
            b = xs[i:i + 8].to(dev)
            with amp():
                loss = fwd_loss(model, b[:, :-1], b[:, 1:])
            tot += loss.item() * len(b)
        res[d] = tot / len(xs)
    nll = n_tok = 0.0
    for x, y in rag:
        with amp():
            loss = fwd_loss(model, x[None].to(dev), y[None].to(dev))
        k = int((y != -1).sum())
        nll += loss.item() * k; n_tok += k
    res["rag"] = nll / n_tok
    res["avg_domains"] = float(np.mean([res[d] for d in DOMAINS]))
    model.train()
    return res


def train_one(mix, size, doms, rag, dev, seed=0, tokens=None, dom_n=48):
    over, n_tok, mb, accum, lr = SIZES[size]
    n_tok = tokens or n_tok
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = RionConfig(context_length=CTX, vocab_size=32000, **over)
    model = RionTransformer(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    step_tok = mb * accum * CTX
    steps = max(2, n_tok // step_tok)
    warm = max(1, steps // 20)
    w = {d: v for d, v in mix["w"].items() if v > 0}
    t0 = time.time()
    loss = torch.tensor(0.0)
    for step in range(steps):
        f = step / warm if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr * f
        for _ in range(accum):
            x, y = doms.batch(w, mb, rng)
            with amp():
                loss = fwd_loss(model, x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 200 == 0:
            el = time.time() - t0
            print(f"  [{mix['id']}/{size}] step {step}/{steps} loss {loss.item():.3f} "
                  f"{(step + 1) * step_tok / max(el, 1e-9) / 1e3:.1f}k tok/s", flush=True)
            if not math.isfinite(loss.item()):
                print(f"  [{mix['id']}/{size}] non-finite loss, stopping", flush=True)
                break
    torch.cuda.synchronize()
    secs = time.time() - t0
    del opt  # free the optimizer state before eval: the 100M does not fit both on the T2000
    torch.cuda.empty_cache()
    res = evaluate(model, doms, rag, dev, dom_n)
    del model
    return {"mix": mix["id"], "kind": mix["kind"], "size": size, "params": n_params, "tokens": steps * step_tok,
            "seed": seed, "w": mix["w"], "loss": res, "secs": round(secs), "time": time.strftime("%Y-%m-%d %H:%M")}


def done_set(path):
    s = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            s.add((r["mix"], r["size"], r.get("seed", 0)))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-mixes", action="store_true")
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--size", default="25m", choices=list(SIZES))
    ap.add_argument("--limit", type=int, default=0, help="stop after this many runs (0 = all pending)")
    ap.add_argument("--only", default="", help="comma list of mix ids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--results", default=os.path.join(ROOT, "results.jsonl"))
    ap.add_argument("--mixes", default="", help="mix file (default data/mix_domains/mixes.json)")
    ap.add_argument("--rag-n", type=int, default=400, help="RAG val examples to score")
    ap.add_argument("--dom-n", type=int, default=48, help="val windows per domain")
    a = ap.parse_args()

    mpath = a.mixes or os.path.join(ROOT, "mixes.json")
    if a.make_mixes:
        m = make_mixes(a.n_random, seed=105)
        json.dump(m, open(mpath, "w"), indent=1)
        print(f"wrote {len(m)} mixes -> {mpath}")
        return 0

    dev = "cuda"
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)
    doms = Domains()
    if a.bench:
        for size in SIZES:
            _, _, mb, accum, _ = SIZES[size]
            mix = {"id": "bench", "kind": "bench", "w": norm(DESIGNED["uniform"])}
            r = train_one(mix, size, doms, rag_set(50), dev, tokens=mb * accum * CTX * 60)
            rate = r["tokens"] / max(r["secs"], 1)
            print(f"BENCH {size}: params {r['params']/1e6:.1f}M, {rate/1e3:.1f}k tok/s, "
                  f"60M tokens ~ {60e6 / rate / 60:.0f} min, rag {r['loss']['rag']:.3f}", flush=True)
        return 0

    mixes = json.load(open(mpath))
    if a.only:
        keep = set(a.only.split(","))
        mixes = [m for m in mixes if m["id"] in keep]
    rag = rag_set(a.rag_n)
    n = 0
    for mix in mixes:
        if (mix["id"], a.size, a.seed) in done_set(a.results):
            continue
        print(f"== {mix['id']} {a.size} seed {a.seed}", flush=True)
        r = train_one(mix, a.size, doms, rag, dev, seed=a.seed, tokens=a.tokens or None, dom_n=a.dom_n)
        with open(a.results, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"   rag {r['loss']['rag']:.4f} | avg {r['loss']['avg_domains']:.4f} | {r['secs']}s", flush=True)
        torch.cuda.empty_cache()
        n += 1
        if a.limit and n >= a.limit:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
