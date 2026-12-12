"""Cycle 94 — Gem #23: GGUF export of rion-500m for llama.cpp. Is it exact, and is it faster?

Runs entirely on CPU (+ optionally the T2000 for the llama.cpp GPU row) so it never touches the
PRO 2000 healing run. Needs the exports first:
  python -m src.export_gguf --ckpt checkpoints/rion-500m/best.pt --model 500m --out scratch/gguf/rion-500m-f16.gguf
  python -m src.export_gguf --ckpt checkpoints/rion-500m-rag-mt2/best.pt --out scratch/gguf/rion-500m-rag-mt2-f16.gguf
  llama-quantize <f16> <q8_0|q4_k_m out> Q8_0|Q4_K_M

Checks:
  1. tokenizer  — llama.cpp's tokenization == SentencePiece on val text + real RAG prompts
  2. perplexity — llama-perplexity protocol (ctx 512, score 2nd half of each chunk) reproduced in
                  PyTorch fp32 on the same text: f16 must match; q8/q4 show the quantization cost
  3. greedy     — 48 greedy tokens on RAG prompts, PyTorch fp32 vs llama.cpp per quant
  4. speed      — llama-bench decode tok/s on CPU (and T2000), vs PyTorch fp32 CPU decode
"""
import argparse, json, math, os, subprocess, sys, tempfile, time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "cycles")); os.chdir(ROOT)
import sentencepiece as spm
from src.rion_transformer import RionConfig, load_for_inference
from src.export_gguf import normalize_text

ap = argparse.ArgumentParser()
ap.add_argument("--gguf-dir", default="scratch/gguf")
ap.add_argument("--chunks", type=int, default=24)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--t2000", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--json", default="scratch/cycle94.json")
args = ap.parse_args()
torch.set_num_threads(args.threads)

QUANTS = ["f16", "q8_0", "q4_k_m"]
CPU_ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")
T2K_ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")   # never the PRO 2000
sp = spm.SentencePieceProcessor(); sp.Load("data/tokenizer_v2/tokenizer.model")
dev = torch.device("cpu")
out = {}


def gg(model, q):
    return os.path.join(args.gguf_dir, f"{model}-{q}.gguf")


def run(cmd, env=CPU_ENV, timeout=1800):
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed:\n{r.stderr[-2000:]}")
    return r.stdout, r.stderr


# ---------- texts ----------
val = np.memmap("data/pretrain_v2/val.bin", dtype=np.uint16, mode="r")
val_text = sp.Decode(val[: (args.chunks + 4) * 512 + 2000].astype(int).tolist())

from backend import run_rag as rr
import cycle77_tst_ablation as c77
from src.rag_prompt import build_prompt
retr = rr.VaultRetriever("data/vault_index.pt", dev)
OPEN = ["What is Rion?", "Tell me about Ferrari.", "Explain the Breathe Cycle.", "Tell me about Toyota.",
        "Tell me about Anthropic.", "Describe BMW's history.", "Tell me about Nvidia."]
qb = c77.build_qbank("rion_memory/03-Knowledge/companies", 95)
FACT = [q["q"] for q in qb[::14]][:9]


def prompt_for(q):
    res = [x for x in retr.search(q, k=3) if x[2] >= 0.30]
    return build_prompt(q, context=rr.fit_context(sp, res, 300) if res else None, history=[])


PROMPTS = [prompt_for(q) for q in OPEN + FACT]

# ---------- 1. tokenizer ----------
tok_ok, tok_n = 0, 0
samples = PROMPTS + [sp.Decode(val[i: i + 400].astype(int).tolist()) for i in range(0, 400 * 12, 400)]
with tempfile.TemporaryDirectory() as td:
    for s in samples:
        f = os.path.join(td, "t.txt"); open(f, "w").write(normalize_text(s))
        o, _ = run(["llama-tokenize", "-m", gg("rion-500m", "q4_k_m"), "-f", f, "--ids", "--no-bos",
                    "--log-disable"])
        ids = json.loads(o.strip().splitlines()[-1])
        tok_n += 1; tok_ok += ids == sp.Encode(s)
out["tokenize"] = {"identical": tok_ok, "of": tok_n}   # after normalize_text(); raw newline text fails
print(f"[tokenize] llama.cpp == SentencePiece on {tok_ok}/{tok_n} texts", flush=True)

# ---------- 2. perplexity ----------
ref = load_for_inference(RionConfig.rion_500m(vocab_size=sp.GetPieceSize()), "checkpoints/rion-500m/best.pt",
                         torch.float32, dev)
toks = sp.Encode(val_text)
nll, cnt = 0.0, 0
with torch.no_grad():
    for c in range(args.chunks):
        x = torch.tensor(toks[c * 512:(c + 1) * 512])[None]
        logits = ref(x)[0][0].float()
        lp = F.log_softmax(logits[255:511], -1)
        nll -= lp.gather(-1, x[0, 256:512, None]).sum().item(); cnt += 256
pt_ppl = math.exp(nll / cnt)
del ref
ppl = {"pytorch_fp32": round(pt_ppl, 4)}
with tempfile.TemporaryDirectory() as td:
    f = os.path.join(td, "val.txt"); open(f, "w").write(val_text)
    for q in QUANTS:
        _, e = run(["llama-perplexity", "-m", gg("rion-500m", q), "-f", f, "-c", "512", "-b", "512",
                    "--chunks", str(args.chunks), "-ngl", "0", "-t", str(args.threads)])
        line = [l for l in e.splitlines() if "Final estimate" in l][-1]
        ppl[q] = float(line.split("PPL =")[1].split()[0])
print("[ppl]", ppl, flush=True)
out["ppl"] = ppl

# ---------- 3. greedy + PyTorch CPU speed ----------
model = load_for_inference(RionConfig.rion_500m(vocab_size=sp.GetPieceSize()),
                           "checkpoints/rion-500m-rag-mt2/best.pt", torch.float32, dev)
N = 48


def pt_greedy(p):
    ids = torch.tensor(sp.Encode(p))[None]
    with torch.no_grad():
        logits, _, past = model(ids, return_cache=True)
        gen = []
        t0 = time.time()
        for i in range(N):
            lg = logits[0, -1].clone(); lg[sp.eos_id()] = -float("inf")   # llama.cpp --ignore-eos bans EOS
            nxt = int(lg.argmax())
            gen.append(nxt)
            logits, _, past = model(torch.tensor([[nxt]]), past_key_values=past,
                                    start_pos=ids.shape[1] + i, return_cache=True)
        dt = time.time() - t0
    return sp.Decode(gen), N / dt


pt_out, pt_tps = [], []
for p in PROMPTS:
    s, tps = pt_greedy(p); pt_out.append(s); pt_tps.append(tps)
greedy = {}
for q in QUANTS:
    same, pref = 0, []
    for p, ref_s in zip(PROMPTS, pt_out):
        o, _ = run(["llama-completion", "-m", gg("rion-500m-rag-mt2", q), "-p", normalize_text(p), "--no-escape", "-n", str(N),
                    "--temp", "0", "--no-display-prompt", "-no-cnv", "--ignore-eos", "-ngl", "0",
                    "-t", str(args.threads), "--no-warmup", "-c", "1024"])
        a, b = o.strip(), ref_s.strip()
        same += a == b
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        pref.append(k / max(1, len(b)))
    greedy[q] = {"identical": same, "of": len(PROMPTS), "mean_common_prefix": round(float(np.mean(pref)), 3)}
    print(f"[greedy] {q}: {same}/{len(PROMPTS)} identical, mean common prefix {np.mean(pref):.0%}", flush=True)
out["greedy"] = greedy

# ---------- 4. speed ----------
speed = {"pytorch_fp32_cpu_decode": round(float(np.median(pt_tps)), 1)}
for q in QUANTS:
    o, _ = run(["llama-bench", "-m", gg("rion-500m-rag-mt2", q), "-ngl", "0", "-t", str(args.threads),
                "-p", "512", "-n", "64", "-r", "2", "-o", "json"])
    for row in json.loads(o):
        kind = "decode" if row["n_gen"] else "prefill"
        speed[f"llama_cpu_{q}_{kind}"] = round(row["avg_ts"], 1)
    if args.t2000:
        o, _ = run(["llama-bench", "-m", gg("rion-500m-rag-mt2", q), "-ngl", "99", "-p", "512", "-n", "64",
                    "-r", "2", "-o", "json"], env=T2K_ENV)
        for row in json.loads(o):
            kind = "decode" if row["n_gen"] else "prefill"
            speed[f"llama_t2000_{q}_{kind}"] = round(row["avg_ts"], 1)
out["speed"] = speed
for k, v in speed.items():
    print(f"[speed] {k:34s} {v:8.1f} tok/s", flush=True)

json.dump(out, open(args.json, "w"), indent=1)
print("wrote", args.json)
