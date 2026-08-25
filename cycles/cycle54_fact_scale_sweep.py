"""
cycle54_fact_scale_sweep.py  --  Cycle 54: Gating vs. Fact-Set Scale

Follow-up to Cycle 53. Scaling the fact table F at fixed training steps sweeps
the *presentations-per-fact* axis -- the variable that separates the toy
worst case from real pretraining:

    F=300    -> ~100 presentations/fact   (Cycle 51/53 regime, worst case)
    F=1,000  -> ~31
    F=3,000  -> ~10
    F=10,000 -> ~3                        (realistic pretrain repetition)

Questions:
  1. Does fact leakage collapse naturally at low repetition (making gating
     less necessary), or does Adam memorize even rarely-seen facts?
  2. Does the gating benefit on core quality (structure CE) grow or shrink
     with fact load?
  3. Does strict gating's advantage over naive (Cycle 53) hold across scales?

Setup: same world generator as Cycle 51 but with per-batch fact streaming
(fact indices drawn uniformly from F fresh each batch, so expected
presentations/fact = steps * batch * fact_frac / F). Net + gating modes are
imported from Cycle 53 (exact per-sample gradient Lambda projection).

Run:  python cycles/cycle54_fact_scale_sweep.py --fvals 300 1000
      python cycles/cycle54_fact_scale_sweep.py --fvals 3000 10000
(results merge into data/cycle54_fact_scale_results.json)
"""

import os
import sys
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)

from cycles.cycle51_gating_curve_scaling import V, K, one_hot
from cycles.cycle53_adam_gating_interaction import Net, LAM_FACT

STEPS = 1200
BATCH = 64
FACT_FRAC = 0.30
SEEDS = [0, 1]
MODES = ["adam_nogate", "adam_naive", "adam_strict"]
N_FACT_SLOTS = int(BATCH * FACT_FRAC)        # 19 fact samples per batch


def make_world_f(rng, F):
    """Cycle 51 grammar + F-sized fact table."""
    dominant = rng.randint(0, V, size=(V, V))

    def sample_structure(n, r):
        X = np.zeros((n, K), dtype=np.int64)
        X[:, :2] = r.randint(0, V, size=(n, 2))
        for t in range(2, K):
            dom = dominant[X[:, t - 2], X[:, t - 1]]
            noise = r.randint(0, V, size=n)
            X[:, t] = np.where(r.rand(n) < 0.9, dom, noise)
        dom = dominant[X[:, K - 2], X[:, K - 1]]
        noise = r.randint(0, V, size=n)
        y = np.where(r.rand(n) < 0.9, dom, noise)
        return X, y

    fact_X = rng.randint(0, V, size=(F, K))
    fact_y = rng.randint(0, V, size=F)
    return sample_structure, fact_X, fact_y


def run(mode, seed, F, world):
    rng = np.random.RandomState(3000 + seed)
    sample_structure, fact_X, fact_y = world
    n_struct = BATCH - N_FACT_SLOTS

    Xva, yva = sample_structure(2000, np.random.RandomState(99))
    Xva_oh = one_hot(Xva)
    fact_oh = one_hot(fact_X)

    net = Net(rng)
    lam = np.zeros(BATCH)
    lam[n_struct:] = LAM_FACT
    for _ in range(STEPS):
        Xs, ys = sample_structure(n_struct, rng)
        fi = rng.randint(0, F, size=N_FACT_SLOTS)     # fresh draw: streaming
        X = np.concatenate([Xs, fact_X[fi]])
        y = np.concatenate([ys, fact_y[fi]])
        net.step(one_hot(X), y, lam, mode)

    return {"fact_acc": net.acc(fact_oh, fact_y),
            "structure_ce": net.ce(Xva_oh, yva)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fvals", type=int, nargs="+",
                        default=[300, 1000, 3000, 10000])
    args = parser.parse_args()

    out_path = os.path.join(HERE, "data", "cycle54_fact_scale_results.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for F in args.fvals:
        world = make_world_f(np.random.RandomState(42), F)
        ppf = STEPS * N_FACT_SLOTS / F
        for mode in MODES:
            runs = [run(mode, s, F, world) for s in SEEDS]
            r = {k: float(np.mean([x[k] for x in runs]))
                 for k in ("fact_acc", "structure_ce")}
            r["presentations_per_fact"] = round(ppf, 1)
            results[f"F{F}|{mode}"] = r
            print(f"F={F:<6} ({ppf:5.1f} pres/fact) {mode:<12} "
                  f"leak={r['fact_acc']:.3f}  structure_ce={r['structure_ce']:.4f}",
                  flush=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
