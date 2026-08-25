"""
cycle51_gating_curve_scaling.py  --  Cycle 51: Gating Curve Scaling (Q1.3)

Question (Q1.3): Does the optimal gating coefficient curve need to become
steeper (approaching hard gating) as model capacity increases, or do smooth
transitions scale better?

Toy-scale sweep on the numpy MLP substrate (CPU, no torch):

  Task: next-token prediction over V=20 symbols with two populations:
    - STRUCTURE (70%): order-2 Markov grammar, 90% deterministic -> the
      "language machinery" the core should learn.
    - FACTS (30%): F random (context -> target) pairs, pure memorization.
      These live in the retrieval store, so the core should NOT learn them.

  Retrieval confidence w per sample is noisy (facts ~N(0.85,0.1), structure
  ~N(0.15,0.1), clipped to [0,1]) so the SHAPE of the gating curve matters:
  smooth curves discount uncertain matches (risking under-training structure
  that merely looks retrievable); steep curves only discount near-certain
  matches (risking fact leakage into the weights).

  Gating curves g(w) = gradient multiplier (lambda = 1 - g):
    p=1   linear      g = 1 - w        (smoothest)
    p=2   quadratic   g = 1 - w^2      (current Eq.3-style choice)
    p=4   steep       g = 1 - w^4
    hard  threshold   g = 0 if w >= 0.5 else 1
    none  baseline    g = 1            (no gating)

  Capacity sweep: hidden width h in {8, 32, 128}, 2 seeds each.

  Metrics:
    - structure_ce : val CE on structure-only samples (core quality, lower
      is better) -- THE metric, since facts are answered by the store.
    - fact_acc    : model-only accuracy on stored facts (lower = less
      capacity wasted on memorization).

Run:  python cycles/cycle51_gating_curve_scaling.py
Outputs: data/cycle51_gating_curve_scaling_results.json (+ .png if matplotlib)
"""

import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V = 20          # vocab
K = 6           # context length (one-hot concat -> input dim K*V)
F = 300         # number of facts
N_TRAIN = 6000
N_VAL = 2000
STEPS = 400
BATCH = 128
LR = 0.01
FACT_FRAC = 0.30

CURVES = {
    "linear(p1)":    lambda w: 1.0 - w,
    "quadratic(p2)": lambda w: 1.0 - w**2,
    "steep(p4)":     lambda w: 1.0 - w**4,
    "hard(0.5)":     lambda w: (w < 0.5).astype(np.float64),
    "none":          lambda w: np.ones_like(w),
}
WIDTHS = [8, 32, 128]
SEEDS = [0, 1]


def make_world(rng):
    """Order-2 Markov grammar (90% deterministic) + F random fact pairs."""
    # grammar: for each (a, b) pair, a dominant next symbol
    dominant = rng.randint(0, V, size=(V, V))

    def sample_structure(n):
        X = np.zeros((n, K), dtype=np.int64)
        X[:, :2] = rng.randint(0, V, size=(n, 2))
        for t in range(2, K):
            dom = dominant[X[:, t - 2], X[:, t - 1]]
            noise = rng.randint(0, V, size=n)
            use_dom = rng.rand(n) < 0.9
            X[:, t] = np.where(use_dom, dom, noise)
        dom = dominant[X[:, K - 2], X[:, K - 1]]
        noise = rng.randint(0, V, size=n)
        y = np.where(rng.rand(n) < 0.9, dom, noise)
        return X, y

    # facts: unique random contexts -> random targets (NOT grammar-consistent)
    fact_X = rng.randint(0, V, size=(F, K))
    fact_y = rng.randint(0, V, size=F)
    return sample_structure, fact_X, fact_y


def one_hot(X):
    n = X.shape[0]
    out = np.zeros((n, K * V))
    for t in range(K):
        out[np.arange(n), t * V + X[:, t]] = 1.0
    return out


class MLP:
    def __init__(self, h, rng):
        d = K * V
        self.W1 = rng.randn(d, h) * np.sqrt(1.0 / d)
        self.b1 = np.zeros(h)
        self.W2 = rng.randn(h, V) * np.sqrt(1.0 / h)
        self.b2 = np.zeros(V)
        # Adam state
        self.m = {k: np.zeros_like(getattr(self, k)) for k in ("W1", "b1", "W2", "b2")}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in ("W1", "b1", "W2", "b2")}
        self.t = 0

    def forward(self, X):
        self.A1 = np.tanh(X @ self.W1 + self.b1)
        Z = self.A1 @ self.W2 + self.b2
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def step(self, X, y, gate):
        """One Adam step with per-sample gradient gating."""
        n = X.shape[0]
        p = self.forward(X)
        dlog = p.copy()
        dlog[np.arange(n), y] -= 1.0
        dlog /= n
        dlog *= gate[:, None]            # Eq.3-style per-sample discount
        g = {
            "W2": self.A1.T @ dlog, "b2": dlog.sum(0),
        }
        dA1 = (dlog @ self.W2.T) * (1 - self.A1**2)
        g["W1"] = X.T @ dA1
        g["b1"] = dA1.sum(0)
        self.t += 1
        for k in g:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            setattr(self, k, getattr(self, k) - LR * mh / (np.sqrt(vh) + 1e-8))

    def ce(self, X, y):
        p = self.forward(X)
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    def acc(self, X, y):
        return float((self.forward(X).argmax(1) == y).mean())


def run(h, curve_fn, seed, world):
    rng = np.random.RandomState(1000 + seed)
    sample_structure, fact_X, fact_y = world

    n_fact = int(N_TRAIN * FACT_FRAC)
    Xs, ys = sample_structure(N_TRAIN - n_fact)
    fi = rng.randint(0, F, size=n_fact)
    Xf, yf = fact_X[fi], fact_y[fi]
    X = np.concatenate([Xs, Xf]); y = np.concatenate([ys, yf])
    is_fact = np.zeros(len(y), dtype=bool); is_fact[len(ys):] = True
    # noisy retrieval confidence
    w = np.where(is_fact,
                 rng.normal(0.85, 0.10, len(y)),
                 rng.normal(0.15, 0.10, len(y))).clip(0, 1)
    Xoh = one_hot(X)

    Xva, yva = sample_structure(N_VAL)
    Xva_oh, fact_oh = one_hot(Xva), one_hot(fact_X)

    model = MLP(h, rng)
    idx = np.arange(len(y))
    for step in range(STEPS):
        b = rng.choice(idx, BATCH, replace=False)
        model.step(Xoh[b], y[b], curve_fn(w[b]))

    return {"structure_ce": model.ce(Xva_oh, yva),
            "fact_acc": model.acc(fact_oh, fact_y)}


def main():
    world = make_world(np.random.RandomState(42))
    results = {}
    for h in WIDTHS:
        for name, fn in CURVES.items():
            runs = [run(h, fn, s, world) for s in SEEDS]
            results[f"h{h}|{name}"] = {
                "structure_ce": float(np.mean([r["structure_ce"] for r in runs])),
                "fact_acc": float(np.mean([r["fact_acc"] for r in runs])),
            }
            r = results[f"h{h}|{name}"]
            print(f"h={h:<4} {name:<14} structure_ce={r['structure_ce']:.4f}  "
                  f"fact_acc={r['fact_acc']:.3f}", flush=True)

    out = os.path.join(HERE, "data", "cycle51_gating_curve_scaling_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out}")

    # winner per width by core quality
    print("\nOptimal curve per capacity (by structure CE):")
    for h in WIDTHS:
        best = min((k for k in results if k.startswith(f"h{h}|")),
                   key=lambda k: results[k]["structure_ce"])
        print(f"  h={h}: {best.split('|')[1]} "
              f"(ce {results[best]['structure_ce']:.4f})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        xs = np.arange(len(CURVES))
        for h in WIDTHS:
            ce = [results[f"h{h}|{c}"]["structure_ce"] for c in CURVES]
            fa = [results[f"h{h}|{c}"]["fact_acc"] for c in CURVES]
            axes[0].plot(xs, ce, marker="o", label=f"h={h}")
            axes[1].plot(xs, fa, marker="s", label=f"h={h}")
        for ax, title in zip(axes, ["Structure val CE (core quality, lower=better)",
                                    "Model-only fact accuracy (lower=less leakage)"]):
            ax.set_xticks(xs); ax.set_xticklabels(list(CURVES), rotation=20)
            ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
        plt.suptitle("Cycle 51: Gating curve shape x model capacity (Q1.3, toy scale)")
        plt.tight_layout()
        png = os.path.join(HERE, "data", "cycle51_gating_curve_scaling.png")
        plt.savefig(png, dpi=120)
        print(f"saved {png}")
    except ImportError:
        print("(matplotlib unavailable -- skipped plot)")


if __name__ == "__main__":
    main()
