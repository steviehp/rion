"""Cycle 106: does adding code to the pretraining mix help or hurt? A stricter test than Cycle 105.

Cycle 105 found Wiki + QA heavy mixes win on Rion's job (answering from retrieved passages) and that
the ranking holds from 25M to 100M (Spearman 0.95). Code looked mildly bad there, but every mix
changed many weights at once and each ran once. Here only code moves:

  - two base mixes with no code: "knowledge" (the 100M winner) and "wiki_lean" (the Cycle 105 fit's pick)
  - code added at 0, 5, 10, 20 and 30 percent, the other domains scaled down to make room

Stricter than Cycle 105:
  - 3 seeds per mix at 25M and 2 at 100M, so we see the run-to-run noise instead of guessing it
  - 12M training tokens per run instead of 6M
  - 3x the RAG examples (1200) and 160 val windows per domain instead of 48
  - a difference only counts if it beats the seed noise (paired t-test over seeds, 95%) AND is at
    least 0.01 nats, so a tiny but consistent gap is not called a win
  - "avg_no_code" leaves the code domain out, because more code trivially lowers code loss

  python cycles/cycle106_code.py --make-mixes   # writes data/mix_domains/mixes_c106.json
  python cycles/cycle106_code.py --analyze      # writes data/mix_domains/report_c106.md
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cycle105_mix_sweep import DESIGNED, DOMAINS, ROOT, norm  # noqa: E402

MIX_PATH = os.path.join(ROOT, "mixes_c106.json")
RESULTS = os.path.join(ROOT, "results_c106.jsonl")
REPORT = os.path.join(ROOT, "report_c106.md")
LEVELS = [0, 5, 10, 20, 30]
BASES = {
    "knowledge": DESIGNED["knowledge"],
    # Cycle 105 RegMix pick for rag (with 26 runs), code removed
    "wiki_lean": {"wiki": 0.434, "dclm": 0.275, "qa": 0.121, "fineweb_edu": 0.069, "math": 0.055,
                  "cosmopedia": 0.025, "tinystories": 0.011},
}
MIN_EFFECT = 0.01  # smaller rag gaps are not worth acting on, even when "significant"
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}  # two-sided 95% t critical values by df


def make_mixes():
    out = []
    for b, w in BASES.items():
        base = norm({d: v for d, v in w.items() if d != "code"})
        for c in LEVELS:
            mix = {d: base.get(d, 0.0) * (1 - c / 100) for d in DOMAINS}
            mix["code"] = c / 100
            out.append({"id": f"{b}_c{c:02d}", "kind": "code_ablation", "base": b, "code": c, "w": norm(mix)})
    json.dump(out, open(MIX_PATH, "w"), indent=1)
    print(f"wrote {len(out)} mixes -> {MIX_PATH}")


def metrics(r):
    L = dict(r["loss"])
    L["avg_no_code"] = float(np.mean([L[d] for d in DOMAINS if d != "code"]))
    return L


def analyze():
    rows = [json.loads(l) for l in open(RESULTS)] if os.path.exists(RESULTS) else []
    mixes = {m["id"]: m for m in json.load(open(MIX_PATH))}
    keys = ["rag", "avg_no_code", "math", "wiki", "qa", "code"]
    lines = ["# Cycle 106: does code help? (strict test)", "",
             "Lower loss is better. mean ± sd over seeds. 'rag vs 0%' is the paired difference against the same",
             "base with no code (same seeds); it is marked **better** / **worse** only if it beats the seed noise",
             "(paired t-test, 95%) and is at least 0.01; otherwise 'noise'.", ""]
    for size in ["25m", "100m"]:
        rs = [r for r in rows if r["size"] == size and r["mix"] in mixes]
        if not rs:
            continue
        toks = sorted({r["tokens"] for r in rs})
        lines += [f"## {size}: {len(rs)} runs ({', '.join(f'{t/1e6:.1f}M' for t in toks)} tokens each)", ""]
        for b in BASES:
            by = {}
            for r in rs:
                m = mixes[r["mix"]]
                if m["base"] == b:
                    by.setdefault(m["code"], {})[r["seed"]] = metrics(r)
            if not by:
                continue
            lines += [f"### base: {b}", "", "| code | seeds | " + " | ".join(keys) + " | rag vs 0% |",
                      "|---" * (len(keys) + 3) + "|"]
            for c in sorted(by):
                seeds = by[c]
                cells = []
                for k in keys:
                    v = np.array([s[k] for s in seeds.values()])
                    cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}")
                verdict = ""
                if c != 0 and 0 in by:
                    common = sorted(set(seeds) & set(by[0]))
                    if len(common) >= 2:
                        d = np.array([seeds[s]["rag"] - by[0][s]["rag"] for s in common])
                        se = d.std(ddof=1) / np.sqrt(len(d))
                        t = T95[len(d) - 1]
                        big = abs(d.mean()) >= MIN_EFFECT
                        tag = ("**better**" if big and d.mean() + t * se < 0 else
                               "**worse**" if big and d.mean() - t * se > 0 else "noise")
                        verdict = f"{d.mean():+.4f} ± {t * se:.4f} {tag}"
                    elif common:
                        verdict = f"{seeds[common[0]]['rag'] - by[0][common[0]]['rag']:+.4f} (1 seed)"
                lines.append(f"| {c}% | {len(seeds)} | " + " | ".join(cells) + f" | {verdict} |")
            lines.append("")
    open(REPORT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-mixes", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.make_mixes:
        make_mixes()
    if a.analyze:
        analyze()
