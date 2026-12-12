"""
cycle100_context_pack.py -- does sentence-level packing put more answers on screen? (Part A, CPU only)

Rion's 500M gives retrieved notes about (1024 - max_new 200 - 192) / 2 = 316 tokens. The shipped packer keeps
whole 600-char chunks in retrieval order; src/context_pack.py keeps the sentences that match the question.

This replays run_rag's retrieval exactly (route_types, the Cycle 89 per-entity budget at 2+ entities, flat
top-k otherwise, min-score filter), packs the result each way, and counts how often the GOLD ANSWER string
is in the packed context, and how many tokens that used. No model, no GPU.

Part B (--live): answer accuracy with the 500M. Each arm runs run_rag as a child (greedy, --no-facts so the
model must read the context rather than the fact store answering, --no-tools), /clear before every question,
and scores "gold answer string in the answer". Arms: chunks, sentences best-first, sentences best-last.

Usage:
  python cycles/cycle100_context_pack.py [--json results/cycle100_partA.json] [--show 3]
  python cycles/cycle100_context_pack.py --live --json results/cycle100_partB.json

Part B always runs on the T2000 (--gpu 0, PCI bus order). Plain CUDA_VISIBLE_DEVICES=0 is NOT enough: CUDA
orders devices fastest-first, so without CUDA_DEVICE_ORDER=PCI_BUS_ID "0" is the PRO 2000, where healing runs.
"""
import argparse
import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)
sys.path.append(os.path.join(PROJECT_DIR, "cycles"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--index", default="data/vault_index.pt")
    ap.add_argument("--companies", default="rion_memory/03-Knowledge/companies")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--json", default=None)
    ap.add_argument("--show", type=int, default=0, help="print N packed contexts where the arms disagree")
    ap.add_argument("--live", action="store_true", help="part B: answer accuracy with the model")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--limit", type=int, default=0, help="part B: first N questions only")
    ap.add_argument("--arms", default="chunks,sentences,sentences_best_last", help="part B: which arms to run")
    ap.add_argument("--gpu", default="0", help="part B: PCI-bus GPU index (0 = T2000; never 1 while healing)")
    args = ap.parse_args()
    if args.live:
        return live(args)

    import sentencepiece as spm
    import torch
    import cycle77_tst_ablation as c77
    from backend.run_rag import VaultRetriever, fit_context
    from src.fact_lookup import FactStore, per_entity_search, route_types

    sp = spm.SentencePieceProcessor()
    sp.Load(args.tokenizer)
    fs = FactStore(args.companies)
    r = VaultRetriever(args.index, torch.device("cpu"))
    bank = c77.build_qbank(args.companies, 95) + c77.build_hard_qbank(args.companies, 95, seed=0)
    print(f"n={len(bank)} questions with gold answers\n")

    def retrieve(q, k):
        inc, exc = route_types(q, fs)
        ents = fs.entities_in(q)
        res = []
        if len(ents) >= 2:
            res = [x for x in per_entity_search(r, ents, FactStore.intent(q) or "", per=2,
                                                k_cap=max(k, 2 * len(ents)), types=inc, exclude_types=exc)
                   if x[2] >= args.min_score]
        if not res:
            res = [x for x in r.search(q, k=k, types=inc, exclude_types=exc) if x[2] >= args.min_score]
        return res, [fs.display.get(e) or e for e in ents]

    arms = [("chunks", 3), ("sentences", 3), ("sentences", 6), ("sentences", 10)]
    budgets = (128, 316)
    cache = {k: [retrieve(it["q"], k) for it in bank] for k in sorted({k for _p, k in arms})}
    out, shown = {}, 0
    print(f"{'arm':<22}" + "".join(f"{'budget ' + str(b):>26}" for b in budgets))
    for pack, k in arms:
        row = f"{pack + ' k=' + str(k):<22}"
        for b in budgets:
            hit = toks = 0
            by_kind = {}
            for it, (res, ents) in zip(bank, cache[k]):
                ctx = fit_context(sp, res, b, pack=pack, question=it["q"], entities=ents) if res else ""
                ok = it["gold"].lower() in ctx.lower()
                hit += ok
                toks += len(sp.Encode(ctx))
                by_kind.setdefault(it["kind"], [0, 0])
                by_kind[it["kind"]][0] += ok
                by_kind[it["kind"]][1] += 1
                if args.show and shown < args.show and pack == "sentences" and k == 6 and b == 316 and ok != (
                        it["gold"].lower() in fit_context(sp, cache[3][bank.index(it)][0], b).lower()):
                    shown += 1
                    print(f"\n--- {it['q']} (gold {it['gold']}, sentences {'HIT' if ok else 'MISS'})\n{ctx}\n")
            out[f"{pack}_k{k}_b{b}"] = {"acc": hit / len(bank), "tokens": toks / len(bank),
                                        "by_kind": {kk: v[0] / v[1] for kk, v in by_kind.items()}}
            row += f"{100 * hit / len(bank):>13.1f}% {toks / len(bank):>6.0f} tok   "
        print(row)
    print("\nby question kind at the real budget (316):")
    kinds = sorted(next(iter(out.values()))["by_kind"])
    print(f"{'arm':<22}" + "".join(f"{kk:>11}" for kk in kinds))
    for pack, k in arms:
        bk = out[f"{pack}_k{k}_b316"]["by_kind"]
        print(f"{pack + ' k=' + str(k):<22}" + "".join(f"{100 * bk[kk]:>10.1f}%" for kk in kinds))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=2)
        print(f"\nJSON -> {args.json}")


PROMPT, ANSWER = "you> ", "rion> "


class Repl:
    """run_rag.py as a child, one question at a time (the same protocol rion_web uses)."""

    def __init__(self, flags, gpu="0"):
        import subprocess
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
        self.p = subprocess.Popen([sys.executable, "-u", "backend/run_rag.py", *flags], cwd=PROJECT_DIR, text=True, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.read()

    def read(self) -> str:
        buf = ""
        while not buf.endswith(PROMPT):
            ch = self.p.stdout.read(1)
            if not ch:
                raise RuntimeError("run_rag exited:\n" + buf[-2000:])
            buf += ch
        return buf[: -len(PROMPT)]

    def ask(self, q: str) -> str:
        self.p.stdin.write("/clear\n")
        self.p.stdin.flush()
        self.read()
        self.p.stdin.write(q.replace("\n", " ") + "\n")
        self.p.stdin.flush()
        out = self.read()
        lines = [ln for ln in out.split("\n") if ln.strip() and not ln.startswith((" ", "("))]
        return " ".join(ln[len(ANSWER):] if ln.startswith(ANSWER) else ln for ln in lines).strip()

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def live(args):
    import time
    import cycle77_tst_ablation as c77
    bank = c77.build_qbank(args.companies, 95) + c77.build_hard_qbank(args.companies, 95, seed=0)
    if args.limit:
        bank = bank[: args.limit]
    base = ["--ckpt", args.ckpt, "--temp", "0", "--no-facts", "--no-tools"]
    arms = {"chunks": ["--pack", "chunks"], "sentences": ["--pack", "sentences"],
            "sentences_best_last": ["--pack", "sentences", "--pack-order", "best_last"],
            "sentences_focus": ["--pack", "sentences", "--pack-focus"]}
    out = {}
    for name, flags in [(n, f) for n, f in arms.items() if n in args.arms.split(",")]:
        t0, repl = time.time(), Repl(base + flags, args.gpu)
        rows = []
        for i, it in enumerate(bank):
            a = repl.ask(it["q"])
            rows.append({"q": it["q"], "gold": it["gold"], "kind": it["kind"], "a": a,
                         "ok": it["gold"].lower() in a.lower()})
            if (i + 1) % 50 == 0:
                print(f"  {name}: {i + 1}/{len(bank)}  {100 * sum(r['ok'] for r in rows) / len(rows):.1f}%", flush=True)
        repl.close()
        kinds = sorted({r["kind"] for r in rows})
        out[name] = {"acc": sum(r["ok"] for r in rows) / len(rows), "secs": round(time.time() - t0),
                     "by_kind": {k: sum(r["ok"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)
                                 for k in kinds}, "rows": rows}
        print(f"{name:<22}{100 * out[name]['acc']:6.1f}%   " +
              "  ".join(f"{k} {100 * v:.0f}%" for k, v in out[name]["by_kind"].items()) +
              f"   ({out[name]['secs']}s)", flush=True)
        if args.json:
            os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
            json.dump(out, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
