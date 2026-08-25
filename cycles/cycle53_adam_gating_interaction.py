"""
cycle53_adam_gating_interaction.py  --  Cycle 53: Does Adam neutralize Eq.3 gating?

Tests Model_Rion.md section 3A empirically. The claim: naive gradient
discounting (delta * (1-lambda) BEFORE the optimizer) is neutralized by Adam,
because v_t adapts to the reduced gradient variance and the 1/sqrt(v_t)
normalization restores the effective step size. The proposed fix (LR-gating)
applies the gate AFTER moment normalization, which Adam cannot undo.

Six configurations on the Cycle 51 world (70% Markov structure / 30% facts,
clean gates: lambda = 0.85 on fact samples, 0 on structure):

  adam_nogate    : Adam baseline (upper bound on fact leakage)
  adam_naive     : per-sample grads * (1-lambda) -> Adam       (claim: neutralized)
  adam_lrgate    : ungated moments; update * (1-Lambda_p)      (the section 3A fix)
  adam_strict    : gated grads ALSO excluded from moments      (strict variant)
  sgd_nogate     : SGD baseline (control reference)
  sgd_naive      : naive gating under SGD                      (control: should work)

Lambda_p is the EXACT magnitude-weighted projection (no approximation):
  Lambda_p = sum_i lambda_i |g_{i,p}| / (sum_i |g_{i,p}| + eps)
computed from true per-sample gradients (cheap at MLP scale via einsum).

Metrics every 80 steps: model-only fact accuracy (leakage; chance = 1/V = 5%)
and structure val CE. Headline: "suppression retained" at the final step,
  retained = (leak_nogate - leak_cfg) / (leak_nogate - chance).

Run:  python cycles/cycle53_adam_gating_interaction.py
Outputs: data/cycle53_adam_gating_results.json (+ .png if matplotlib)
"""

import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)

from cycles.cycle51_gating_curve_scaling import make_world, one_hot, V, K, F

H = 32
STEPS = 800
BATCH = 64
EVAL_EVERY = 80
ADAM_LR = 0.01
SGD_LR = 0.5
LAM_FACT = 0.85
SEEDS = [0, 1]
N_TRAIN = 6000
FACT_FRAC = 0.30


class Net:
    def __init__(self, rng):
        d = K * V
        self.W1 = rng.randn(d, H) * np.sqrt(1.0 / d)
        self.b1 = np.zeros(H)
        self.W2 = rng.randn(H, V) * np.sqrt(1.0 / H)
        self.b2 = np.zeros(V)
        self.keys = ("W1", "b1", "W2", "b2")
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.keys}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.keys}
        self.t = 0

    def per_sample_grads(self, X, y):
        """Exact per-sample gradients via einsum. Returns dict k -> (n, *shape)."""
        n = X.shape[0]
        A1 = np.tanh(X @ self.W1 + self.b1)
        Z = A1 @ self.W2 + self.b2
        Z = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
        dlog = P.copy()
        dlog[np.arange(n), y] -= 1.0          # per-sample, no 1/n
        dA1 = (dlog @ self.W2.T) * (1 - A1 ** 2)
        return {
            "W2": np.einsum("nh,nv->nhv", A1, dlog),
            "b2": dlog,
            "W1": np.einsum("nd,nh->ndh", X, dA1),
            "b1": dA1,
        }

    def _moments(self, g):
        self.t += 1
        mh, vh = {}, {}
        for k in self.keys:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh[k] = self.m[k] / (1 - 0.9 ** self.t)
            vh[k] = self.v[k] / (1 - 0.999 ** self.t)
        return mh, vh

    def step(self, X, y, lam, mode):
        n = len(y)
        ps = self.per_sample_grads(X, y)

        if mode == "adam_naive" or mode == "sgd_naive":
            g = {k: np.einsum("n,n...->...", (1 - lam), ps[k]) / n for k in self.keys}
        else:
            g = {k: ps[k].mean(axis=0) for k in self.keys}

        if mode.startswith("sgd"):
            for k in self.keys:
                setattr(self, k, getattr(self, k) - SGD_LR * g[k])
            return

        if mode == "adam_strict":
            # gated grads excluded from the moment buffers too
            g_mom = {k: np.einsum("n,n...->...", (1 - lam), ps[k]) / n for k in self.keys}
        else:
            g_mom = g
        mh, vh = self._moments(g_mom)

        if mode in ("adam_lrgate", "adam_strict"):
            # exact magnitude-weighted projection of token gates onto parameters
            Lam = {}
            for k in self.keys:
                mag = np.abs(ps[k])
                num = np.einsum("n,n...->...", lam, mag)
                den = mag.sum(axis=0) + 1e-12
                Lam[k] = num / den
            for k in self.keys:
                upd = ADAM_LR * mh[k] / (np.sqrt(vh[k]) + 1e-8)
                setattr(self, k, getattr(self, k) - (1 - Lam[k]) * upd)
        else:  # adam_nogate, adam_naive
            for k in self.keys:
                upd = ADAM_LR * mh[k] / (np.sqrt(vh[k]) + 1e-8)
                setattr(self, k, getattr(self, k) - upd)

    def ce(self, X, y):
        A1 = np.tanh(X @ self.W1 + self.b1)
        Z = A1 @ self.W2 + self.b2
        Z = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
        return float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean())

    def acc(self, X, y):
        A1 = np.tanh(X @ self.W1 + self.b1)
        return float(((A1 @ self.W2 + self.b2).argmax(1) == y).mean())


def run(mode, seed, world):
    rng = np.random.RandomState(2000 + seed)
    sample_structure, fact_X, fact_y = world

    n_fact = int(N_TRAIN * FACT_FRAC)
    Xs, ys = sample_structure(N_TRAIN - n_fact)
    fi = rng.randint(0, F, size=n_fact)
    X = np.concatenate([Xs, fact_X[fi]]); y = np.concatenate([ys, fact_y[fi]])
    lam_all = np.zeros(len(y)); lam_all[len(ys):] = LAM_FACT   # clean gates
    Xoh = one_hot(X)

    Xva, yva = sample_structure(2000)
    Xva_oh, fact_oh = one_hot(Xva), one_hot(fact_X)

    net = Net(rng)
    idx = np.arange(len(y))
    curve = {"step": [], "fact_acc": [], "structure_ce": []}
    for s in range(1, STEPS + 1):
        b = rng.choice(idx, BATCH, replace=False)
        net.step(Xoh[b], y[b], lam_all[b], mode)
        if s % EVAL_EVERY == 0:
            curve["step"].append(s)
            curve["fact_acc"].append(net.acc(fact_oh, fact_y))
            curve["structure_ce"].append(net.ce(Xva_oh, yva))
    return curve


def main():
    world = make_world(np.random.RandomState(42))
    modes = ["adam_nogate", "adam_naive", "adam_lrgate", "adam_strict",
             "sgd_nogate", "sgd_naive"]
    results = {}
    for mode in modes:
        curves = [run(mode, s, world) for s in SEEDS]
        avg = {k: list(np.mean([c[k] for c in curves], axis=0))
               for k in ("fact_acc", "structure_ce")}
        avg["step"] = curves[0]["step"]
        results[mode] = avg
        print(f"{mode:<13} final fact_acc={avg['fact_acc'][-1]:.3f}  "
              f"structure_ce={avg['structure_ce'][-1]:.4f}", flush=True)

    chance = 1.0 / V
    print("\nSuppression retained vs same-optimizer no-gate baseline "
          f"(chance leak = {chance:.2f}):")
    for base, cfgs in (("adam_nogate", ["adam_naive", "adam_lrgate", "adam_strict"]),
                       ("sgd_nogate", ["sgd_naive"])):
        leak_base = results[base]["fact_acc"][-1]
        for c in cfgs:
            leak = results[c]["fact_acc"][-1]
            ret = (leak_base - leak) / max(leak_base - chance, 1e-9)
            print(f"  {c:<13} leak {leak:.3f} -> retained {ret*100:5.1f} percent")

    out = os.path.join(HERE, "data", "cycle53_adam_gating_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for mode in modes:
            style = "--" if mode.startswith("sgd") else "-"
            axes[0].plot(results[mode]["step"], results[mode]["fact_acc"],
                         style, label=mode)
            axes[1].plot(results[mode]["step"], results[mode]["structure_ce"],
                         style, label=mode)
        axes[0].axhline(1.0 / V, color="gray", ls=":", label="chance")
        axes[0].set_title("Fact leakage over training (lower = gate holding)")
        axes[1].set_title("Structure val CE (core quality)")
        for ax in axes:
            ax.set_xlabel("step"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        plt.suptitle("Cycle 53: Adam x Eq.3 gating interaction (Model_Rion 3A)")
        plt.tight_layout()
        png = os.path.join(HERE, "data", "cycle53_adam_gating.png")
        plt.savefig(png, dpi=120)
        print(f"saved {png}")
    except ImportError:
        print("(matplotlib unavailable -- skipped plot)")


if __name__ == "__main__":
    main()
