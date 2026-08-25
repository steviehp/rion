"""
cycle46_dynamic_breathing_triggers.py  --  Cycle 46: Dynamic Breathing Triggers (Q2.2)

Cycles 34/36 showed dynamic triggers FIRE sensibly. The open question (Q2.2):
do dynamic, self-regulating triggers MATCH the final quality of a swept static
schedule -- i.e., can we skip the sweep?

Setup: numpy MLP (Cycle 51 grammar task, structure only) with a maskable
hidden layer implementing the Breathe Cycle:
    grow phase   : h=64 active
    prune        : keep top-32 neurons by Taylor importance |a * dL/da|
    regrow       : reactivate 16 pruned neurons, random re-init (Cycle 36
                   found random regrowth best on natural text), Adam moments
                   reset for reactivated units

Conditions (2 seeds each, 2,000 steps):
    static_early : prune @300,  regrow @450
    static_sweet : prune @600,  regrow @900
    static_late  : prune @1200, regrow @1500
    dynamic      : prune  when val-loss improvement over the last 2 checks
                   (200 steps) < 2% relative;
                   regrow when val-loss variance over last 3 checks <= 1e-4
    no_breathe   : h=64 throughout (control)

Metric: final val CE @2,000 steps (+ trigger firing steps for the dynamic arm).
Success criterion: dynamic within noise of the best static arm.

Run:  python cycles/cycle46_dynamic_breathing_triggers.py
Outputs: data/cycle46_dynamic_triggers_results.json
"""

import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)

from cycles.cycle51_gating_curve_scaling import V, K, one_hot
from cycles.cycle54_fact_scale_sweep import make_world_f

H_WIDE, H_PRUNED, H_REGROWN = 64, 32, 48
STEPS = 2000
BATCH = 64
LR = 0.01
EVAL_EVERY = 100
SEEDS = [0, 1]


class BreatheNet:
    """MLP with neuron mask + Adam; supports prune/regrow."""

    def __init__(self, rng):
        d = K * V
        self.rng = rng
        self.W1 = rng.randn(d, H_WIDE) * np.sqrt(1.0 / d)
        self.b1 = np.zeros(H_WIDE)
        self.W2 = rng.randn(H_WIDE, V) * np.sqrt(1.0 / H_WIDE)
        self.b2 = np.zeros(V)
        self.mask = np.ones(H_WIDE)
        self.keys = ("W1", "b1", "W2", "b2")
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.keys}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.keys}
        self.t = 0
        self.importance = np.zeros(H_WIDE)

    def forward(self, X):
        self.A1 = np.tanh(X @ self.W1 + self.b1) * self.mask
        Z = self.A1 @ self.W2 + self.b2
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def step(self, X, y):
        n = len(y)
        P = self.forward(X)
        dlog = P.copy(); dlog[np.arange(n), y] -= 1.0; dlog /= n
        dA1 = (dlog @ self.W2.T) * (1 - np.tanh(X @ self.W1 + self.b1) ** 2) * self.mask
        # Taylor importance EMA: |a * dL/da| summed over batch
        self.importance = 0.95 * self.importance + 0.05 * np.abs(
            self.A1 * (dlog @ self.W2.T)).sum(axis=0)
        g = {"W2": self.A1.T @ dlog, "b2": dlog.sum(0),
             "W1": X.T @ dA1, "b1": dA1.sum(0)}
        self.t += 1
        for k in self.keys:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            setattr(self, k, getattr(self, k) - LR * mh / (np.sqrt(vh) + 1e-8))

    def prune(self):
        order = np.argsort(-self.importance)        # most important first
        self.mask[:] = 0
        self.mask[order[:H_PRUNED]] = 1

    def regrow(self):
        pruned = np.where(self.mask == 0)[0]
        n_new = H_REGROWN - int(self.mask.sum())
        revive = self.rng.choice(pruned, size=n_new, replace=False)
        self.mask[revive] = 1
        d = self.W1.shape[0]
        # random re-init (Cycle 36) + reset Adam moments for revived units
        self.W1[:, revive] = self.rng.randn(d, n_new) * np.sqrt(1.0 / d)
        self.b1[revive] = 0.0
        self.W2[revive, :] = self.rng.randn(n_new, V) * np.sqrt(1.0 / H_REGROWN)
        self.m["W1"][:, revive] = 0; self.v["W1"][:, revive] = 0
        self.m["b1"][revive] = 0;    self.v["b1"][revive] = 0
        self.m["W2"][revive, :] = 0; self.v["W2"][revive, :] = 0

    def ce(self, X, y):
        P = self.forward(X)
        return float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean())


def run(condition, seed, world):
    rng = np.random.RandomState(4000 + seed)
    sample_structure, _, _ = world
    Xva, yva = sample_structure(2000, np.random.RandomState(99))
    Xva_oh = one_hot(Xva)

    net = BreatheNet(rng)
    schedules = {"static_early": (300, 450), "static_sweet": (600, 900),
                 "static_late": (1200, 1500)}
    prune_at = regrow_at = None
    if condition in schedules:
        prune_at, regrow_at = schedules[condition]

    val_hist = []
    pruned = regrown = False
    fired = {"prune": None, "regrow": None}

    for s in range(1, STEPS + 1):
        Xs, ys = sample_structure(BATCH, rng)
        net.step(one_hot(Xs), ys)

        if s % EVAL_EVERY == 0:
            val_hist.append(net.ce(Xva_oh, yva))

            if condition == "dynamic":
                if (not pruned and len(val_hist) >= 3):
                    prev, cur = val_hist[-3], val_hist[-1]
                    if (prev - cur) / max(prev, 1e-9) < 0.02:   # <2% over 200 steps
                        net.prune(); pruned = True; fired["prune"] = s
                if (pruned and not regrown and fired["prune"] and
                        s >= fired["prune"] + 2 * EVAL_EVERY and len(val_hist) >= 3):
                    if np.var(val_hist[-3:]) <= 1e-4:
                        net.regrow(); regrown = True; fired["regrow"] = s

        if condition in schedules:
            if s == prune_at:
                net.prune(); fired["prune"] = s
            if s == regrow_at:
                net.regrow(); fired["regrow"] = s

    return {"final_ce": val_hist[-1], "fired": fired}


def main():
    world = make_world_f(np.random.RandomState(42), F=10)  # facts unused
    conditions = ["no_breathe", "static_early", "static_sweet",
                  "static_late", "dynamic"]
    results = {}
    for cond in conditions:
        runs = [run(cond, s, world) for s in SEEDS]
        ce = float(np.mean([r["final_ce"] for r in runs]))
        results[cond] = {"final_ce": ce,
                         "fired": [r["fired"] for r in runs]}
        extra = ""
        if cond == "dynamic":
            extra = "  triggers: " + str([r["fired"] for r in runs])
        print(f"{cond:<13} final val CE {ce:.4f}{extra}", flush=True)

    out = os.path.join(HERE, "data", "cycle46_dynamic_triggers_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
