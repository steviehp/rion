"""
cycle105_analyze.py  --  Read the mix sweep results and say which data mix to use (Cycle 105).

From data/mix_domains/results.jsonl:
  1. ranks every mix at each size on "rag" (Rion's real job, held out) and on the average
     domain loss (all-round skill);
  2. fits a regression from mix weights -> loss on the 25M runs (RegMix), checks it with
     leave-one-out rank correlation, then searches 200k random mixes for the predicted best;
  3. scaling check: on mixes run at both sizes, does the 25M ranking hold at 100M?
  4. writes data/mix_domains/report.md

  python cycles/cycle105_analyze.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cycle105_mix_sweep import DOMAINS, QA_CAP, ROOT  # noqa: E402


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def feats(W):
    """Weights plus their square roots and pairwise products: lets the fit see diminishing
    returns and domains that help each other, while staying small enough for ~50 points."""
    W = np.asarray(W)
    cols = [W, np.sqrt(W)]
    for i in range(W.shape[1]):
        for j in range(i + 1, W.shape[1]):
            cols.append((W[:, i] * W[:, j])[:, None])
    return np.hstack(cols)


def fit(W, y, lam):
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=lam)
    m.fit(feats(W), y)
    return m


def loo(W, y, lam):
    pred = []
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        pred.append(fit(W[k], y[k], lam).predict(feats(W[i:i + 1]))[0])
    return spearman(np.array(pred), y), np.array(pred)


def main():
    path = os.path.join(ROOT, "results.jsonl")
    rows = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
    rows = [r for r in rows if np.isfinite(r["loss"]["rag"])]
    out = ["# Cycle 105: data-mix sweep report", ""]
    by = {}
    for r in rows:
        by.setdefault(r["size"], {})[r["mix"]] = r
    for size in ("25m", "100m"):
        R = by.get(size, {})
        if not R:
            continue
        p = next(iter(R.values()))
        out += [f"## {size}: {len(R)} runs ({p['params']/1e6:.1f}M params, {p['tokens']/1e6:.0f}M tokens each)", "",
                "| rank | mix | rag (job) | avg domains | top weights |", "|---|---|---|---|---|"]
        for i, r in enumerate(sorted(R.values(), key=lambda r: r["loss"]["rag"])):
            top = ", ".join(f"{d} {w:.0%}" for d, w in sorted(r["w"].items(), key=lambda x: -x[1]) if w >= 0.05)
            out.append(f"| {i+1} | {r['mix']} | {r['loss']['rag']:.4f} | {r['loss']['avg_domains']:.4f} | {top} |")
        out.append("")

    both = sorted(set(by.get("25m", {})) & set(by.get("100m", {})))
    if len(both) >= 3:
        out += ["## Does the 25M ranking hold at 100M?", ""]
        for key in ("rag", "avg_domains"):
            a = [by["25m"][m]["loss"][key] for m in both]
            b = [by["100m"][m]["loss"][key] for m in both]
            out.append(f"- {key}: Spearman rank correlation 25M vs 100M = **{spearman(a, b):.2f}** over {len(both)} mixes")
        b25 = min(both, key=lambda m: by["25m"][m]["loss"]["rag"])
        b100 = min(both, key=lambda m: by["100m"][m]["loss"]["rag"])
        out += [f"- best on rag at 25M: {b25}; at 100M: {b100}", ""]

    R = list(by.get("25m", {}).values())
    if len(R) >= 15:
        W = np.array([[r["w"].get(d, 0.0) for d in DOMAINS] for r in R])
        rng = np.random.default_rng(0)
        cand = []
        for alpha in (0.2, 0.5, 1.0, 2.0):
            c = rng.dirichlet([alpha] * len(DOMAINS), size=50_000)
            cand.append(c[c[:, DOMAINS.index("qa")] <= QA_CAP])
        cand = np.vstack(cand)
        out += ["## RegMix fit on the 25M runs", ""]
        for key in ("rag", "avg_domains"):
            y = np.array([r["loss"][key] for r in R])
            best_lam, best_rho = 1.0, -2.0
            for lam in (0.01, 0.1, 1.0, 10.0):
                rho, _ = loo(W, y, lam)
                if rho > best_rho:
                    best_lam, best_rho = lam, rho
            m = fit(W, y, best_lam)
            pr = m.predict(feats(cand))
            top = cand[np.argsort(pr)[:100]].mean(axis=0)
            top /= top.sum()
            pbest = float(m.predict(feats(top[None]))[0])
            out += [f"### Target: {key}",
                    f"- leave-one-out rank correlation: **{best_rho:.2f}** (ridge lambda {best_lam}); "
                    f"above ~0.7 the fit is worth trusting",
                    f"- best run seen: {y.min():.4f}; predicted for the recommended mix: {pbest:.4f}",
                    "- recommended mix (mean of the 100 best predicted):", ""]
            out += [f"  - {d}: {w:.1%}" for d, w in sorted(zip(DOMAINS, top), key=lambda x: -x[1])]
            out.append("")
            eff = []
            base = cand[:5000]
            for i, d in enumerate(DOMAINS):
                c2 = base.copy()
                c2[:, i] += 0.10
                c2 /= c2.sum(axis=1, keepdims=True)
                eff.append((d, float(np.mean(m.predict(feats(c2)) - m.predict(feats(base))))))
            out.append("- effect of adding 10 points of a domain (negative = helps): " +
                       ", ".join(f"{d} {e:+.3f}" for d, e in sorted(eff, key=lambda x: x[1])))
            out.append("")
    rep = os.path.join(ROOT, "report.md")
    with open(rep, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
