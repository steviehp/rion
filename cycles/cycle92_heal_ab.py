"""Cycle 92 (docs/logs/TRAINING_LOG.md): equal-token A/B on rion-4b from step_25000: BAdam+compile+FP8 (b1xa4) vs fused all-layer APOLLO+FP8 (b1xa1).
8.19M tokens each; val (fixed windows, seed 1234) every 819k tokens; lr schedule of the real 150k-step run.
Runs each arm under a 14 GB RAM cap on the PRO 2000 (PCI index 1); deletes the ~7 GB checkpoints
each arm writes. ~3 h total. Arm A (BAdam) OOMs whenever it activates an early block -- that is a result.
"""
import subprocess, time, re, os, json, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "scratch", "cycle92_logs")   # gitignored; per-arm logs + results.json
os.makedirs(LOG, exist_ok=True)
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1", PYTHONUNBUFFERED="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
BASE = ["cycles/pretrain_500m.py", "--model", "4b", "--data", "data/pretrain_v2",
        "--resume", "checkpoints/rion-4b-healed/step_25000.pt", "--max-steps", "150000",
        "--max-lr", "1e-4", "--min-lr", "1e-5", "--warmup", "2000", "--eval-steps", "64",
        "--ckpt-interval", "999999", "--gen-interval", "999999", "--compile", "--fp8", "--seed", "11"]
ARMS = {
    "A_badam_fp8": (["--badam", "--ckpt-every", "2", "--batch-size", "1", "--accum", "4",
                     "--stop-at", "25500", "--eval-interval", "50"], 16384),
    "B_fused_apollo_fp8": (["--optimizer", "apollo", "--fused-step", "--batch-size", "1", "--accum", "1",
                            "--stop-at", "27000", "--eval-interval", "200"], 4096),
}
R = {}
for name, (extra, tps) in ARMS.items():
    out = f"{ROOT}/scratch/ab_lomo/{name}"; os.makedirs(out, exist_ok=True)
    t0 = time.time(); evals = []; train = []; lines = []
    p = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=14G",
                          f"{ROOT}/.venv/bin/python", "-u"] + BASE + ["--out", out] + extra,
                         cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    with open(f"{LOG}/{name}.log", "w") as fh:
        for line in p.stdout:
            now = time.time() - t0; fh.write(f"{now:8.1f} {line}"); fh.flush(); lines.append(line)
            m = re.search(r"\[eval\] step (\d+) \| train ([\d.]+) \| val ([\d.]+)", line)
            if m:
                st = int(m.group(1)); evals.append(dict(step=st, tokens=(st - 25000) * tps, t=round(now),
                                                        train=float(m.group(2)), val=float(m.group(3))))
            m = re.match(r"Step (\d+) \| Loss: ([\d.]+)", line)
            if m: train.append((int(m.group(1)), float(m.group(2))))
    p.wait()
    R[name] = dict(exit=p.returncode, evals=evals, train=train, wall_s=round(time.time() - t0),
                   tail=[l.rstrip() for l in lines[-8:]] if p.returncode else [])
    shutil.rmtree(out, ignore_errors=True)   # best.pt / final.pt are ~7 GB each
    print(name, json.dumps({k: v for k, v in R[name].items() if k != "train"}), flush=True)
    json.dump(R, open(f"{LOG}/results.json", "w"), indent=2)
shutil.rmtree(f"{ROOT}/scratch/ab_lomo", ignore_errors=True)   # keep LOG
print("DONE")
