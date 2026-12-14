"""Cycle 93 (docs/logs/TRAINING_LOG.md): gpt-fast decode (src/fast_decode.py, Gem #22) vs eager.

1. Exactness: greedy output of FastDecoder == eager on every prompt, plain path and tool path,
   with prompt-lookup decoding off and on (PLD exercises the multi-token verify + rollback).
2. Speed: tok/s for eager vs fast, PLD 0 vs 8, greedy and the serving sampler (t0.3 + DRY 0.8).

    python cycles/cycle93_fast_decode.py --json out.json        # GPU picked by CUDA_VISIBLE_DEVICES
"""
import argparse, contextlib, io, json, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "cycles"))
os.chdir(ROOT)
import sentencepiece as spm
from backend import run_rag as rr
import cycle77_tst_ablation as c77
from src.rion_transformer import RionConfig, load_for_inference
from src.fast_decode import FastDecoder
from src.rag_prompt import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
ap.add_argument("--model", choices=["500m", "4b"], default="500m")
ap.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
ap.add_argument("--json", default=None)
args = ap.parse_args()

OPEN = ["What is Rion?", "Tell me about Ferrari.", "Explain the Breathe Cycle.", "What is the Mouth model?",
        "Describe the C-Suite architecture.", "Tell me about Toyota.", "Tell me about Anthropic.",
        "What did the training log say about the 4b model?", "Describe BMW's history.",
        "What lessons came out of the experiment cycles?", "Tell me about Nvidia.",
        "What is retrieval-augmented generation in Rion?"]
CALC = ["What is 17 times 23?", "What is 1234 plus 5678?", "What is 15% of 240?",
        "How much is 99 divided by 3?", "What is 2 to the power of 10?", "Compute 45 * 12 + 7."]
qb = c77.build_qbank("rion_memory/03-Knowledge/companies", 95)
FACT = [q["q"] for q in qb[::14]][:20]

dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(dev))
sp = spm.SentencePieceProcessor(); sp.Load("data/tokenizer_v2/tokenizer.model")
dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
cfg = {"500m": RionConfig.rion_500m, "4b": RionConfig.rion_4b}[args.model](vocab_size=sp.GetPieceSize())
eager = load_for_inference(cfg, args.ckpt, dt, dev)
fast = FastDecoder(eager)
r = rr.VaultRetriever("data/vault_index.pt", dev)


def prompt_for(q):
    res = [x for x in r.search(q, k=3) if x[2] >= 0.30]
    return build_prompt(q, context=rr.fit_context(sp, res, 300) if res else None, history=[])


PLAIN = [prompt_for(q) for q in OPEN + FACT]
TOOLQ = CALC + OPEN[:6] + FACT[::2]


def plain(model, p, seed, **kw):
    torch.manual_seed(seed); st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        text, n, t = rr.generate_stream(model, sp, p, dev, max_new=200, stats=st, **kw)
    return text, n, t


def tools(model, q, seed, **kw):
    torch.manual_seed(seed); st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        text, n, t = rr.generate_stream_tools(model, sp, prompt_for(q), dev, max_new=200, stats=st,
                                              calc_query=q, **kw)
    return text, n, t


R = {"gpu": torch.cuda.get_device_name(dev), "dtype": args.dtype, "model": args.model, "ckpt": args.ckpt}
plain(eager, PLAIN[0], 0, temp=0); plain(fast, PLAIN[0], 0, temp=0)          # warm-up + graph capture

for path, fn, items in [("plain", plain, PLAIN), ("tools", tools, TOOLQ)]:
    for k in (0, 8):
        same = 0; diffs = []
        for it in items:
            a = fn(eager, it, 0, temp=0, dry=0.0, pld=k)[0]
            b = fn(fast, it, 0, temp=0, dry=0.0, pld=k)[0]
            same += a == b
            if a != b and len(diffs) < 3:
                j = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                diffs.append(f"...{a[max(0, j-40):j+40]!r} vs ...{b[max(0, j-40):j+40]!r}")
        R[f"exact_{path}_pld{k}"] = f"{same}/{len(items)}"
        print(f"exactness {path:<5} pld={k}: fast == eager greedy on {same}/{len(items)}", flush=True)
        for d in diffs:
            print("   first diff:", d)

for path, fn, items in [("plain", plain, PLAIN), ("tools", tools, TOOLQ)]:
    for tag, kw in [("greedy", dict(temp=0, dry=0.0)), ("t0.3+dry0.8", dict(temp=0.3, dry=0.8))]:
        for k in (0, 8):
            for name, model in [("eager", eager), ("fast", fast)]:
                n_tot = t_tot = 0.0
                for it in items:
                    for seed in range(2):
                        _x, n, t = fn(model, it, seed, pld=k, **kw)
                        n_tot += n; t_tot += t
                key = f"{path} {tag} pld={k} {name}"
                R[key] = round(n_tot / t_tot, 1)
                print(f"{key:<36} {n_tot / t_tot:6.1f} tok/s  ({int(n_tot)} tokens)", flush=True)

if args.json:
    json.dump(R, open(args.json, "w"), indent=2)
