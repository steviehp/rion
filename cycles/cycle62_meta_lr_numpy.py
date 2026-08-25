"""
cycle62_meta_lr_numpy.py  --  Mechanism validation for "learns to train faster as it trains".

Pure-NumPy proof of HYPERGRADIENT learning-rate adaptation on a small, ill-conditioned
next-token task (linear-softmax LM surrogate). No torch/GPU; validates the mechanism before
the CUDA version (cycle62_meta_lr.py) runs on the 5070 Ti.

Update rule (normalized hypergradient, scale-invariant):
    cos_t = <grad_t, grad_{t-1}> / (||grad_t|| ||grad_{t-1}||)
    lr_t  = lr_{t-1} * (1 + mu * cos_t)
i.e. consecutive gradients aligned (consistent descent) -> LR RISES (run accelerates);
gradients oppose (oscillation) -> LR FALLS. One dot product per step.

Pre-registered predictions (miss = miss):
  P1  HD from a 10x-too-small LR reaches the loss threshold in far fewer steps than
      fixed-small, approaching the grid-search-best fixed LR.
  P2  HD's effective LR rises over early training (self-acceleration) then settles.
  P3  HD does NOT massively beat the best fixed LR (no compounding); it ~matches it.
      The win is robustness to LR mis-specification, not super-linear speedup.
"""
import json, time
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / "results" / "cycle62_numpy"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)

D, V, N = 48, 24, 6000
COND = 100.0
STEPS = 800


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=1, keepdims=True)


def make_data():
    scales = np.logspace(0, -np.log10(COND), D)
    Q, _ = np.linalg.qr(RNG.standard_normal((D, D)))
    X = (RNG.standard_normal((N, D)) * scales) @ Q.T
    W_true = RNG.standard_normal((D, V)) * 1.5
    y = np.array([RNG.choice(V, p=row) for row in softmax(X @ W_true)])
    return X.astype(np.float64), y


def loss_and_grad(W, X, y):
    p = softmax(X @ W)
    n = X.shape[0]
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    P = p.copy(); P[np.arange(n), y] -= 1.0
    return loss, X.T @ P / n


def run(mode, lr0, mu=0.0, lr_max=20.0):
    W = np.zeros((D, V)); lr = float(lr0)
    g_prev = None; losses, lrs = [], []
    for t in range(STEPS):
        loss, g = loss_and_grad(W, X, y)          # full-batch -> clean gradient alignment
        if mode == "hd" and g_prev is not None:
            denom = (np.linalg.norm(g) * np.linalg.norm(g_prev)) + 1e-12
            cos = float((g * g_prev).sum() / denom)
            lr = float(np.clip(lr * (1.0 + mu * cos), 1e-4, lr_max))
        W = W - lr * g
        g_prev = g
        losses.append(loss); lrs.append(lr)
    return np.array(losses), np.array(lrs)


def steps_to(losses, thr):
    h = np.where(losses <= thr)[0]; return int(h[0]) if len(h) else None


if __name__ == "__main__":
    t0 = time.time()
    X, y = make_data()

    # fair baseline: grid-search the best FIXED lr
    grid = np.logspace(-0.7, 1.3, 11)   # ~0.2 .. 20
    grid_final = {}
    for lr in grid:
        c, _ = run("fixed", lr)
        grid_final[float(lr)] = float(c[-1]) if np.isfinite(c[-1]) else 1e9
    LR_GOOD = min(grid_final, key=grid_final.get)
    LR_SMALL = LR_GOOD / 10.0
    MU = 0.10

    runs = {
        "fixed_good":   run("fixed", LR_GOOD),
        "fixed_small":  run("fixed", LR_SMALL),
        "hd_from_small": run("hd", LR_SMALL, mu=MU),
    }
    curves = {k: v[0] for k, v in runs.items()}
    lrtraj = {k: v[1] for k, v in runs.items()}
    best = min(c.min() for c in curves.values())
    thr = best * 1.05
    s2t = {k: steps_to(c, thr) for k, c in curves.items()}
    finals = {k: float(c[-1]) for k, c in curves.items()}

    hd = lrtraj["hd_from_small"]
    traj = {"start": float(hd[0]), "peak": float(hd.max()),
            "peak_step": int(hd.argmax()), "end": float(hd[-1]),
            "rose_x": round(float(hd.max()) / float(hd[0]), 2),
            "lr_good": float(LR_GOOD)}

    results = {"task": {"D": D, "V": V, "N": N, "cond": COND, "steps": STEPS},
               "lr_good": LR_GOOD, "lr_small": LR_SMALL, "mu": MU,
               "threshold": thr, "best_loss": best,
               "steps_to_threshold": s2t, "final_loss": finals,
               "hd_lr_trajectory": traj, "wall_s": round(time.time() - t0, 2)}
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    col = {"fixed_good": "#2ca02c", "fixed_small": "#d62728", "hd_from_small": "#1f77b4"}
    for k, c in curves.items():
        a1.plot(c, label=k, color=col[k], lw=1.8)
    a1.axhline(thr, ls="--", c="gray", lw=1, label="threshold")
    a1.set_yscale("log"); a1.set_xlabel("step"); a1.set_ylabel("full-batch CE loss")
    a1.set_title("Loss curves"); a1.legend()
    a2.plot(hd, color="#1f77b4", lw=1.8)
    a2.axhline(LR_GOOD, ls="--", c="#2ca02c", lw=1, label="grid-best fixed LR")
    a2.axhline(LR_SMALL, ls=":", c="#d62728", lw=1, label="HD start LR")
    a2.set_xlabel("step"); a2.set_ylabel("effective LR")
    a2.set_title("HD learning-rate trajectory (self-acceleration)"); a2.legend()
    fig.tight_layout(); fig.savefig(OUT / "curves.png", dpi=110)

    print("=== cycle62 numpy meta-LR validation ===")
    print(f"grid-best fixed LR = {LR_GOOD:.3f} ; HD/small start = {LR_SMALL:.3f}")
    print(f"threshold (1.05x best={best:.4f}) = {thr:.4f}")
    print("steps to threshold:")
    for k, v in s2t.items(): print(f"  {k:15s}: {v}")
    print("final loss:")
    for k, v in finals.items(): print(f"  {k:15s}: {v:.4f}")
    print(f"HD lr: {traj['start']:.3f} -> peak {traj['peak']:.3f} @step {traj['peak_step']} "
          f"-> end {traj['end']:.3f}  (rose {traj['rose_x']}x; grid-best={LR_GOOD:.3f})")
    print(f"wall {results['wall_s']}s")
