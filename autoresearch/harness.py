"""autoresearch/harness.py — the READ-ONLY half of the overnight lab (Gem #13).

Owns everything an experiment must not be able to game:
  * data access (train windows from data/pretrain_v2/train.bin)
  * the evaluator: 64 FIXED val windows x 512 tokens (seed 1234), scored in nats/token AND
    bits-per-byte (bpb is tokenizer-independent, so it stays honest if an agent ever touches
    the tokenizer path)
  * the time budget, the GPU choice, and the keep/revert decision.

GPU safety: the PRO 2000 is refused while the healing run (systemd unit rion-heal-c92) is
active, so an overnight queue can never OOM-kill it. `--gpu auto` picks the PRO 2000 only
when healing is not running, else the T2000.

No git. "Keep" snapshots train.py to autoresearch/best/train.py; "revert" copies it back.
Committing is left to a human.

Usage:
  python autoresearch/harness.py run --name baseline                       # one run of train.py
  python autoresearch/harness.py run --name canon -- --canon               # flags go to train.py
  python autoresearch/harness.py queue autoresearch/queue.json --seeds 0 1 # baseline + each entry
  python autoresearch/harness.py agent-step --name "try rmsnorm eps"       # agent loop: run, keep/revert
  python autoresearch/harness.py report
"""
import argparse, datetime, json, os, shutil, statistics, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "pretrain_v2")
TOKENIZER = os.path.join(ROOT, "data", "tokenizer_v2", "tokenizer.model")
RESULTS = os.path.join(HERE, "results.tsv")
LOGDIR = os.path.join(ROOT, "scratch", "autoresearch")
BEST = os.path.join(HERE, "best", "train.py")
VOCAB = 32000
EVAL_CTX, EVAL_WINDOWS, EVAL_SEED = 512, 64, 1234
GPU_INDEX = {"t2000": "0", "pro2000": "1"}      # PCI_BUS_ID order on this box
HEAL_UNIT = "rion-heal-c92"
COLS = ["time", "name", "gpu", "seed", "flags", "val_loss", "val_bpb", "tokens", "tok_s",
        "params_m", "peak_mem_gb", "verdict"]


# ---------------------------------------------------------------- data + evaluator (imported by train.py)
def _mm(split):
    return np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint16, mode="r")


def train_batches(batch, ctx, seed, device):
    import torch
    data = _mm("train")
    rng = np.random.default_rng(seed)
    while True:
        ix = rng.integers(0, len(data) - ctx - 1, size=batch)
        buf = np.stack([data[i:i + ctx + 1] for i in ix]).astype(np.int64)
        t = torch.from_numpy(buf).pin_memory().to(device, non_blocking=True)
        yield t[:, :-1], t[:, 1:]


_BYTES = None


def _token_bytes():
    global _BYTES
    if _BYTES is None:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(); sp.Load(TOKENIZER)
        b = np.zeros(VOCAB, dtype=np.int64)
        for i in range(VOCAB):
            if sp.IsControl(i) or sp.IsUnknown(i):
                continue
            b[i] = 1 if sp.IsByte(i) else len(sp.IdToPiece(i).replace("▁", " ").encode("utf-8"))
        _BYTES = b
    return _BYTES


def eval_windows():
    data = _mm("val")
    rng = np.random.default_rng(EVAL_SEED)
    ix = rng.integers(0, len(data) - EVAL_CTX - 1, size=EVAL_WINDOWS)
    return np.stack([data[i:i + EVAL_CTX + 1] for i in ix]).astype(np.int64)


def evaluate(logits_fn, ctx, device):
    """Score a model on the fixed windows. logits_fn(x:(B,512) int64) -> (B,512,V) logits."""
    import math
    import torch
    import torch.nn.functional as F
    w = eval_windows()
    nll, n_tok = 0.0, 0
    n_bytes = int(_token_bytes()[w[:, 1:]].sum())
    with torch.no_grad():
        for i in range(0, len(w), 4):
            t = torch.from_numpy(w[i:i + 4]).to(device)
            lg = logits_fn(t[:, :-1]).float()
            nll += F.cross_entropy(lg.reshape(-1, lg.size(-1)), t[:, 1:].reshape(-1), reduction="sum").item()
            n_tok += t[:, 1:].numel()
    return {"val_loss": round(nll / n_tok, 5), "val_bpb": round(nll / math.log(2) / n_bytes, 5)}


# ---------------------------------------------------------------- runner
def healing_active():
    r = subprocess.run(["systemctl", "--user", "is-active", HEAL_UNIT], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating", "reloading")


def pick_gpu(choice):
    if choice == "auto":
        return "t2000" if healing_active() else "pro2000"
    if choice == "pro2000" and healing_active():
        sys.exit(f"refusing --gpu pro2000: {HEAL_UNIT} is running on it (would risk an OOM kill)")
    return choice


def run_one(name, flags, gpu, seed, budget_s, mem_max="6G"):
    os.makedirs(LOGDIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = os.path.join(LOGDIR, f"{stamp}_{name.replace(' ', '_')}_s{seed}.log")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU_INDEX[gpu],
               PYTHONUNBUFFERED="1")
    cmd = [sys.executable, os.path.join(HERE, "train.py"), "--budget-s", str(budget_s),
           "--seed", str(seed), *flags]
    if shutil.which("systemd-run"):     # host-RAM cap: a runaway experiment must not take the desktop down
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem_max}",
               "-p", "MemorySwapMax=0", *cmd]
    res = {"error": "no result"}
    with open(log, "w") as f:
        try:
            p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               timeout=budget_s + 900, cwd=ROOT)
            f.write(p.stdout)
            lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON:")]
            if lines:
                res = json.loads(lines[-1][len("RESULT_JSON:"):])
            else:
                res = {"error": f"exit {p.returncode}: " + (p.stdout.strip().splitlines() or ["?"])[-1][:200]}
        except subprocess.TimeoutExpired as e:
            f.write(str(e.stdout or "")); res = {"error": "timeout"}
    row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "name": name, "gpu": gpu,
           "seed": seed, "flags": " ".join(flags), **{k: res.get(k, "") for k in COLS[5:11]},
           "verdict": res.get("error", "")}
    _append(row)
    print(f"[{name} s{seed}] " + (f"bpb {res['val_bpb']:.4f} loss {res['val_loss']:.4f} "
                                  f"{res['tok_s']:,} tok/s {res['tokens'] / 1e6:.1f}M tok"
                                  if "val_bpb" in res else f"FAILED {res.get('error')}") + f"  log {log}",
          flush=True)
    return res


def _append(row):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a") as f:
        if new:
            f.write("\t".join(COLS) + "\n")
        f.write("\t".join(str(row.get(c, "")) for c in COLS) + "\n")


def _rows():
    if not os.path.exists(RESULTS):
        return []
    lines = open(RESULTS).read().splitlines()
    hdr = lines[0].split("\t")
    return [dict(zip(hdr, l.split("\t"))) for l in lines[1:]]


def noise_band(bpbs, floor=0.002):
    """Two-sigma decision band from repeated baseline runs (never tighter than `floor` bpb)."""
    sd = statistics.stdev(bpbs) if len(bpbs) > 1 else 0.0
    return max(2 * sd, floor)


# ---------------------------------------------------------------- modes
def cmd_queue(a):
    q = json.load(open(a.queue))
    gpu = pick_gpu(a.gpu)
    budget = q.get("budget_s", a.budget_s)
    base_flags = q.get("base_flags", [])
    print(f"queue: {len(q['experiments'])} experiments x seeds {a.seeds} on {gpu}, {budget}s each "
          f"(+ baseline), ~{(len(q['experiments']) + 1) * len(a.seeds) * (budget + 60) / 3600:.1f} h", flush=True)
    base = [run_one("baseline", base_flags, gpu, s, budget) for s in a.seeds]
    bb = [r["val_bpb"] for r in base if "val_bpb" in r]
    if not bb:
        sys.exit("baseline failed; not running experiments")
    b_mean, band = statistics.mean(bb), noise_band(bb)
    summary = [("baseline", b_mean, 0.0, "—")]
    for e in q["experiments"]:
        if healing_active() and gpu == "pro2000":
            sys.exit("healing started meanwhile; stopping the queue")
        rs = [run_one(e["name"], base_flags + e["flags"], gpu, s, budget) for s in a.seeds]
        xs = [r["val_bpb"] for r in rs if "val_bpb" in r]
        if not xs:
            verdict, m = "FAILED", float("nan")
        else:
            m = statistics.mean(xs)
            verdict = "WIN" if m < b_mean - band else ("LOSS" if m > b_mean + band else "tie")
        _append({"time": datetime.datetime.now().isoformat(timespec="seconds"), "name": e["name"],
                 "gpu": gpu, "seed": "mean", "flags": " ".join(e["flags"]), "val_bpb": round(m, 5),
                 "verdict": f"{verdict} vs baseline {b_mean:.4f} ±{band:.4f}"})
        summary.append((e["name"], m, m - b_mean, verdict))
    print(f"\n{'experiment':22s} {'bpb':>8s} {'Δ':>8s}  verdict   (band ±{band:.4f})")
    for n, m, d, v in summary:
        print(f"{n:22s} {m:8.4f} {d:+8.4f}  {v}")


def cmd_run(a):
    run_one(a.name, a.flags, pick_gpu(a.gpu), a.seeds[0], a.budget_s)


def cmd_agent_step(a):
    """One iteration of the agent loop: score train.py as it is now; keep or revert it."""
    gpu = pick_gpu(a.gpu)
    train = os.path.join(HERE, "train.py")
    kept = [r for r in _rows() if r["verdict"].startswith("KEEP")]
    if not os.path.exists(BEST) or not kept:
        os.makedirs(os.path.dirname(BEST), exist_ok=True)
        res = run_one(a.name or "agent-baseline", [], gpu, 0, a.budget_s)
        if "val_bpb" not in res:
            sys.exit("baseline failed")
        shutil.copy(train, BEST)
        _append({"time": datetime.datetime.now().isoformat(timespec="seconds"), "name": a.name or "agent-baseline",
                 "gpu": gpu, "seed": 0, "val_bpb": res["val_bpb"], "verdict": f"KEEP (first) {res['val_bpb']}"})
        return
    best = float(kept[-1]["verdict"].split()[-1])
    res = run_one(a.name or "agent-step", [], gpu, 0, a.budget_s)
    if "val_bpb" in res and res["val_bpb"] < best - a.min_gain:
        shutil.copy(train, BEST)
        v = f"KEEP {res['val_bpb']}"
    else:
        shutil.copy(BEST, train)
        v = f"REVERT (best stays) {best}"
    _append({"time": datetime.datetime.now().isoformat(timespec="seconds"), "name": a.name or "agent-step",
             "gpu": gpu, "seed": 0, "val_bpb": res.get("val_bpb", ""), "verdict": v})
    print(v)


def cmd_report(a):
    for r in _rows():
        if r["seed"] == "mean" or r["verdict"].startswith(("KEEP", "REVERT")):
            print(f"{r['time']}  {r['name']:22s} bpb {r['val_bpb']:>8s}  {r['verdict']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("run", "queue", "agent-step", "report"):
        p = sub.add_parser(m)
        p.add_argument("--gpu", choices=["auto", "t2000", "pro2000"], default="auto")
        p.add_argument("--budget-s", type=float, default=300)
        p.add_argument("--seeds", type=int, nargs="+", default=[0])
        p.add_argument("--name", default=None)
        if m == "queue":
            p.add_argument("queue")
        if m == "run":
            p.add_argument("flags", nargs=argparse.REMAINDER)
        if m == "agent-step":
            p.add_argument("--min-gain", type=float, default=0.002)
    a = ap.parse_args()
    if a.mode == "run":
        a.flags = [f for f in a.flags if f != "--"]
        a.name = a.name or ("baseline" if not a.flags else " ".join(a.flags))
    {"run": cmd_run, "queue": cmd_queue, "agent-step": cmd_agent_step, "report": cmd_report}[a.mode](a)


if __name__ == "__main__":
    main()
