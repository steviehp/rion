"""
test_all_methods.py -- end-to-end regression battery for everything built or
touched in the 2026-08-25/26 rion-4b work, pinned to ONE GPU.

Covers, in dependency order:
  env      torch CUDA, and that we are on the GPU we asked for
  grow     cycles/grow_rion.py --selftest (widen + identity-deepen invariants)
  eval     cycles/cycle79_error_taxonomy.py --selftest, cycle80 --selftest
  vault    cycles/audit_vault.py (mesh topology + index sync)
  data     cycles/gen_external_traces.py --dry-run (cached; no refetch)
  rope     cast_params_ keeps rope_freqs complex64 (the bf16 footgun)
  preset   rion_4b builds on-device in bf16 at the expected parameter count
  sft500   finetune_rag 500m adamw   -- untouched default path (regression)
  soap500  finetune_rag 500m soap+badam
  sft4b    finetune_rag 4b soap+badam on the grown checkpoint
  pre4b    pretrain_500m 4b badam (the healing path) on the memmap corpus
  serve    run_rag 4b --dtype bf16 one-shot query
  live79   cycle79 --live on the 4b (slow; --skip-slow to omit)

Every subprocess inherits CUDA_VISIBLE_DEVICES from this process, and no test
passes --gpu, so the pin holds everywhere (the training scripts honour a preset
CUDA_VISIBLE_DEVICES when no explicit flag is given).

THESE ARE LIVENESS CHECKS, NOT MEASUREMENTS. Every training test runs ~3 steps
at lr 1e-9 with a 2-3 batch eval, purely to prove the path executes without
NaN/OOM. The loss values printed in the summary are from samples far too small
to mean anything -- the 4b eval reported val_ppl 1.06 at --eval-steps 2 and
2.06 at --eval-steps 60 on the same checkpoint. Read PASS/FAIL, not the numbers.
For real numbers use cycles/sweep_throughput.py (throughput) or
cycles/cycle79_error_taxonomy.py --live (quality).

Usage:
  python cycles/test_all_methods.py --gpu-index 1
  python cycles/test_all_methods.py --gpu-index 1 --skip-slow
  python cycles/test_all_methods.py --gpu-index 1 --json results/test_all.json
"""
import os
import re
import sys
import json
import time
import shutil
import argparse
import subprocess

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(PROJECT, ".venv", "Scripts", "python.exe")
if not os.path.exists(PY):
    PY = sys.executable
SCRATCH = os.path.join(PROJECT, "_testrun")

CKPT_500M = "checkpoints/rion-500m-rag-mt2/best.pt"
CKPT_4B_GROWN = "checkpoints/rion-4b/grown.pt"
CKPT_4B_SFT = "checkpoints/rion-4b/best.pt"
DATA_SFT = "data/rag_sft_v2_ext"
DATA_PRE = "data/pretrain_v2"


def run(cmd, timeout, env):
    t0 = time.time()
    try:
        p = subprocess.run([PY, "-u"] + cmd, cwd=PROJECT, env=env, timeout=timeout,
                           capture_output=True, text=True, errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or ""), time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"")
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return -9, out + f"\n[TIMEOUT after {timeout}s]", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description="Run every method on one GPU")
    ap.add_argument("--gpu-index", default="1",
                    help="physical GPU index to pin (1 = RTX PRO 2000 Blackwell)")
    ap.add_argument("--skip-slow", action="store_true",
                    help="skip the cycle79 --live gauntlet")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_index
    env["PYTHONIOENCODING"] = "utf-8"

    os.makedirs(SCRATCH, exist_ok=True)

    def out(p):
        return os.path.join(SCRATCH, p)

    # (name, argv, timeout_s, success predicate over combined output)
    tests = [
        ("env", ["-c",
                 "import torch;assert torch.cuda.is_available();"
                 "n=torch.cuda.get_device_name(0);print('DEVICE:',n);"
                 "print('COUNT:',torch.cuda.device_count());"
                 "print('FREE_GiB: %.2f'%(torch.cuda.mem_get_info()[0]/2**30))"],
         180, lambda o: "DEVICE:" in o),

        ("grow", ["cycles/grow_rion.py", "--selftest"], 900,
         lambda o: "ALL PASS" in o and "deepen-only: exact" in o),

        ("eval79", ["cycles/cycle79_error_taxonomy.py", "--selftest"], 600,
         lambda o: "pass" in o.lower()),

        ("eval80", ["cycles/cycle80_uncertainty.py", "--selftest"], 600,
         lambda o: "pass" in o.lower() or "ok" in o.lower()),

        # 2026-12-08 TODO.md upgrades: Min-p/DRY, prompt lookup, wikilink PPR, Cautious optimizer
        ("sampling", ["-m", "src.sampling"], 300, lambda o: "ALL PASS" in o),
        ("pld", ["-m", "src.prompt_lookup"], 600, lambda o: "ALL PASS" in o),
        ("graph", ["-m", "src.vault_graph"], 300, lambda o: "ALL PASS" in o),
        ("cautious", ["-m", "src.optim.cautious"], 300, lambda o: "ALL PASS" in o),
        ("fused", ["-m", "src.optim.fused_step"], 300, lambda o: "ALL PASS" in o),
        ("fastdec", ["-m", "src.fast_decode"], 300, lambda o: "ALL PASS" in o),
        ("soup", ["-m", "src.ckpt_soup", "--selftest"], 120, lambda o: "ALL PASS" in o),
        # Cycle 97: MCP client (stdio + HTTP test server, reconnect, secrets, config); CPU-only
        ("mcp", ["cycles/cycle97_mcp_client.py"], 300, lambda o: "ALL PASS" in o),

        ("vault", ["cycles/audit_vault.py"], 900,
         lambda o: "MESH TOPOLOGY" in o and "scoped notes NOT indexed:  0" in o),

        ("data", ["cycles/gen_external_traces.py", "--dry-run",
                  "--n-norobots", "200", "--n-hotpot", "200",
                  "--n-longform", "300", "--n-wildchat", "300"], 1800,
         lambda o: "DRY RUN" in o),

        ("rope", ["-c",
                  "import sys;sys.path.insert(0,'.');import torch;"
                  "from src.rion_transformer import RionTransformer,RionConfig,cast_params_;"
                  "c=RionConfig(n_layers=2,n_heads=4,d_model=64,d_ff=128,vocab_size=128,context_length=64);"
                  "m=RionTransformer(c).cuda();cast_params_(m,torch.bfloat16);"
                  "assert m.rope_freqs.dtype==torch.complex64,m.rope_freqs.dtype;"
                  "assert next(m.parameters()).dtype==torch.bfloat16;"
                  "x=torch.randint(0,128,(1,16),device='cuda');"
                  "_,l=m(x,x);assert torch.isfinite(l),l;print('ROPE_OK loss',float(l))"],
         300, lambda o: "ROPE_OK" in o),

        ("preset", ["-c",
                    "import sys,time;sys.path.insert(0,'.');import torch;"
                    "from src.rion_transformer import RionTransformer,RionConfig;"
                    "c=RionConfig.rion_4b();t=time.time();"
                    "d=torch.get_default_dtype();torch.set_default_dtype(torch.bfloat16);"
                    "m=RionTransformer(c) if False else None;"
                    "exec('with torch.device(\"cuda\"):\\n m=RionTransformer(c)');"
                    "torch.set_default_dtype(d);torch.cuda.synchronize();"
                    "n=sum(p.numel() for p in m.parameters());"
                    "print('PARAMS',n);print('BUILD_S %.1f'%(time.time()-t));"
                    "print('ALLOC_GiB %.2f'%(torch.cuda.memory_allocated()/2**30));"
                    "assert n==3_456_903_168,n"],
         900, lambda o: "PARAMS 3456903168" in o),

        ("sft500", ["cycles/finetune_rag.py", "--model", "500m", "--ckpt", CKPT_500M,
                    "--out", out("sft500"), "--data", DATA_SFT, "--steps", "3",
                    "--batch-size", "2", "--accum", "2", "--max-lr", "1e-9",
                    "--warmup", "1", "--eval-interval", "3", "--eval-steps", "3",
                    "--ckpt-interval", "9999"], 1800,
         lambda o: "[eval]" in o and "nan" not in o.lower()),

        ("soap500", ["cycles/finetune_rag.py", "--model", "500m", "--ckpt", CKPT_500M,
                     "--out", out("soap500"), "--data", DATA_SFT, "--optim", "soap",
                     "--badam", "--steps", "3", "--batch-size", "2", "--accum", "2",
                     "--max-lr", "1e-9", "--warmup", "1", "--eval-interval", "3",
                     "--eval-steps", "3", "--ckpt-interval", "9999"], 1800,
         lambda o: "[badam]" in o and "[eval]" in o and "nan" not in o.lower()),

        ("sft4b", ["cycles/finetune_rag.py", "--model", "4b", "--ckpt", CKPT_4B_GROWN,
                   "--out", out("sft4b"), "--data", DATA_SFT, "--optim", "soap",
                   "--badam", "--steps", "3", "--batch-size", "1", "--accum", "4",
                   "--max-lr", "1e-9", "--warmup", "1", "--eval-interval", "3",
                   "--eval-steps", "2", "--ckpt-interval", "9999"], 3600,
         lambda o: "[badam]" in o and "[eval]" in o and "nan" not in o.lower()),

        ("pre4b", ["cycles/pretrain_500m.py", "--model", "4b", "--data", DATA_PRE,
                   "--resume", CKPT_4B_GROWN, "--out", out("pre4b"), "--badam",
                   "--batch-size", "1", "--accum", "4", "--max-steps", "3",
                   "--warmup", "1", "--eval-interval", "3", "--eval-steps", "2",
                   "--ckpt-interval", "9999", "--gen-interval", "9999",
                   "--max-lr", "1e-9"], 3600,
         lambda o: "[badam]" in o and "[eval]" in o and "nan" not in o.lower()),

        ("serve", ["backend/run_rag.py", "--model", "4b", "--dtype", "bf16",
                   "--ckpt", CKPT_4B_SFT, "--query", "When was Ford founded?"], 1800,
         lambda o: "1903" in o),
    ]

    if not args.skip_slow:
        tests.append(("live79", ["cycles/cycle79_error_taxonomy.py", "--live",
                                 "--model", "4b", "--dtype", "bf16",
                                 "--ckpt", CKPT_4B_SFT,
                                 "--out", out("live79.json")], 7200,
                      lambda o: "single-turn" in o and "correct" in o))

    results, device_name = [], "?"
    print(f"Pinning CUDA_VISIBLE_DEVICES={args.gpu_index}\n" + "=" * 72)
    for name, cmd, timeout, ok_fn in tests:
        print(f"--- {name} ---", flush=True)
        rc, output, dt = run(cmd, timeout, env)
        passed = rc == 0 and ok_fn(output)
        if name == "env":
            m = re.search(r"DEVICE: (.+)", output)
            if m:
                device_name = m.group(1).strip()
            for line in output.splitlines():
                if line.startswith(("DEVICE:", "COUNT:", "FREE_GiB:")):
                    print("  " + line.strip())
        note = ""
        for pat in (r"\[eval\][^\n]*", r"max_abs_logit_diff[^\n,]*",
                    r"correct\s+\d+\s+[\d.]+%", r"peak allocated[^\n]*",
                    r"PARAMS \d+", r"ROPE_OK[^\n]*", r"connected components\s+\d+"):
            m = re.search(pat, output)
            if m:
                note = m.group(0).strip()
                break
        print(f"  {'PASS' if passed else 'FAIL'}  {dt:6.1f}s   {note}", flush=True)
        if not passed:
            tail = "\n".join(l for l in output.strip().splitlines()[-12:])
            print(f"  ---- last output ----\n{tail}\n  ---------------------", flush=True)
        results.append({"test": name, "pass": passed, "rc": rc,
                        "seconds": round(dt, 1), "note": note})

    n_pass = sum(1 for r in results if r["pass"])
    print("=" * 72)
    print(f"GPU: {device_name}")
    print(f"{'test':<10}{'result':>8}{'seconds':>10}   note")
    for r in results:
        print(f"{r['test']:<10}{'PASS' if r['pass'] else 'FAIL':>8}"
              f"{r['seconds']:>10.1f}   {r['note'][:44]}")
    print("=" * 72)
    print(f"{n_pass}/{len(results)} passed")
    print("NOTE: loss values above are liveness smoke only (3 steps at lr 1e-9,\n"
          "      2-3 eval batches) and are NOT measurements -- the same 4b\n"
          "      checkpoint reads val_ppl 1.06 at --eval-steps 2 and 2.06 at 60.")

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump({"gpu": device_name, "results": results},
                  open(args.json, "w"), indent=2)
        print(f"JSON -> {args.json}")

    shutil.rmtree(SCRATCH, ignore_errors=True)
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
