"""Cycle 109: can the 4B use what's far back in an 8K window once YaRN stretches it? (needle test)

A short fact ("The access code for the Lisbon office is 4817.") is planted at a set depth inside long filler
(Rion's own training log, real prose), and the text ends by asking for it as a completion:
"... The access code for the Lisbon office is". Scored right if the greedy continuation starts with the
code. Run per llama-server config (4K plain, 8K plain, 8K YaRN, ...), same needles and depths.

    python cycles/cycle109_needle.py --name yarn8k --ctx 8192 -- --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 4096
"""
import argparse, json, os, random, subprocess, sys, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--ctx", type=int, required=True)
ap.add_argument("--model", default="scratch/gguf/rion-4b-heal-q8_0.gguf")
ap.add_argument("--port", type=int, default=8791)
ap.add_argument("--out", default="data/cycle109/needle.jsonl")
args, extra = ap.parse_known_args()
extra = extra[1:] if extra[:1] == ["--"] else extra

CITIES = ["Lisbon", "Osaka", "Denver", "Tallinn", "Nairobi", "Quito", "Perth", "Bergen"]
FILLER = open(os.path.join(ROOT, "docs/logs/TRAINING_LOG.md"), encoding="utf-8").read()


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: HTTP {e.code}: {e.read()[:300]!r}")


def ntok(text):
    return len(post("/tokenize", {"content": text})["tokens"])


env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "1"))
srv = subprocess.Popen(["llama-server", "-m", args.model, "-c", str(args.ctx), "-ngl", "99", "-fa", "on",
                        "--port", str(args.port), "-np", "1", *extra],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2); break
        except Exception:
            time.sleep(1)
    lines = FILLER.splitlines(keepends=True)
    per_line = ntok("".join(lines[:400])) / 400
    rows = []
    rng = random.Random(0)
    for total in sorted({min(args.ctx, 4096) - 300, args.ctx - 300}):          # fill to just under the window
        n_lines = int(total / per_line)
        for depth in (0.05, 0.25, 0.5, 0.75, 0.95):
            for city in CITIES:
                code = str(rng.randint(1000, 9999))
                start = rng.randint(0, max(0, len(lines) - n_lines - 1))
                needle = f"\nThe access code for the {city} office is {code}.\n"
                n = n_lines
                while True:                               # lines vary in density: shrink until it fits
                    body = lines[start:start + n]
                    cut = int(len(body) * (1 - depth))    # depth = how far back from the end the needle sits
                    prompt = ("".join(body[:cut]) + needle + "".join(body[cut:])
                              + f"\nThe access code for the {city} office is")
                    if ntok(prompt) <= total:
                        break
                    n = int(n * 0.95)
                r = post("/completion", {"prompt": prompt, "n_predict": 6, "temperature": 0, "cache_prompt": False})
                got = r["content"].strip()
                rows.append({"name": args.name, "ctx": args.ctx, "fill": r["tokens_evaluated"], "depth": depth,
                             "city": city, "code": code, "got": got, "ok": got.startswith(code)})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for fill in sorted({r["fill"] // 1000 for r in rows}):
        sub = [r for r in rows if r["fill"] // 1000 == fill]
        by = {d: sum(r["ok"] for r in sub if r["depth"] == d) for d in (0.05, 0.25, 0.5, 0.75, 0.95)}
        print(f"{args.name} ~{fill}k tokens: {sum(r['ok'] for r in sub)}/{len(sub)}  by depth back from end: {by}")
finally:
    srv.terminate(); srv.wait()
