"""
cycle63_pergroup_numpy.py -- Mechanism validation for cycle 63:
PER-GROUP learning rates driven by WITHIN-STEP microbatch gradient agreement (SNR).

Builds on cycle 62's finding: a single scalar hypergradient LR only MATCHES a tuned LR
(throttled by the worst-conditioned direction). Here each parameter GROUP (layer) gets its
own LR, and the "is it safe to go faster" signal is the cosine between two half-batch
gradients computed at the SAME step (a 1-step SNR estimate -- exactly what grad-accum gives
free), instead of the noisier consecutive-step cosine.

Per-group rule (for group g, each step):
    cos_g = <gA_g, gB_g> / (||gA_g|| ||gB_g||)     # agreement of two microbatch halves
    s_g   = 0.9 s_g + 0.1 cos_g                     # EMA
    lr_g  = clip( lr_g * (1 + mu * s_g), lo, hi )
    update group g with its own lr_g, using the full-batch grad (mean of the halves)

Task: 2-layer MLP next-token model -- layers have genuinely different gradient scales, the
setting where a single global LR is a real compromise and per-group should help.

Pre-registered predictions (miss = miss):
  P1  per-group+SNR reaches the loss threshold in FEWER steps than the grid-best FIXED LR
      (i.e. it BEATS, not just matches -- the thing scalar HD could not do in cycle 62).
  P2  the two groups' learned LRs DIVERGE (different layers want different rates), which is
      the mechanism behind any win.
  P3  per-group+SNR >= scalar-HD (the SNR signal + per-group granularity each help).
"""
import json, time
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / "results" / "cycle63_numpy"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)

D, Hd, V, N = 48, 64, 24, 8000
COND = 100.0
STEPS = 700
BATCH = 256
GROUPS = {"layer1": ["W1", "b1"], "layer2": ["W2", "b2"]}


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def make_data():
    scales = np.logspace(0, -np.log10(COND), D)
    Q, _ = np.linalg.qr(RNG.standard_normal((D, D)))
    X = (RNG.standard_normal((N, D)) * scales) @ Q.T
    W1t = RNG.standard_normal((D, Hd)); W2t = RNG.standard_normal((Hd, V))
    H = np.maximum(0, X @ W1t); logits = H @ W2t
    y = np.array([RNG.choice(V, p=r) for r in softmax(logits)])
    return X.astype(np.float64), y


def init():
    return {"W1": RNG.standard_normal((D, Hd)) * (1/np.sqrt(D)), "b1": np.zeros(Hd),
            "W2": RNG.standard_normal((Hd, V)) * (1/np.sqrt(Hd)), "b2": np.zeros(V)}


def fwd_back(P, Xb, yb):
    n = Xb.shape[0]
    Z1 = Xb @ P["W1"] + P["b1"]; Hh = np.maximum(0, Z1)
    logits = Hh @ P["W2"] + P["b2"]; p = softmax(logits)
    loss = -np.log(p[np.arange(n), yb] + 1e-12).mean()
    dlog = p.copy(); dlog[np.arange(n), yb] -= 1; dlog /= n
    g = {}
    g["W2"] = Hh.T @ dlog; g["b2"] = dlog.sum(0)
    dH = dlog @ P["W2"].T; dZ1 = dH * (Z1 > 0)
    g["W1"] = Xb.T @ dZ1; g["b1"] = dZ1.sum(0)
    return loss, g


def gflat(g, keys):
    return np.concatenate([g[k].ravel() for k in keys])


def run(mode, lr0, mu=0.0, lo=1e-4, hi=8.0, seed=1):
    rng = np.random.default_rng(seed)
    P = init()
    lr = {grp: float(lr0) for grp in GROUPS} if mode == "pergroup" else float(lr0)
    s_scalar = 0.0; s_grp = {grp: 0.0 for grp in GROUPS}
    g_prev = None; gprev_grp = {grp: None for grp in GROUPS}
    losses = []; lr_hist = {grp: [] for grp in GROUPS}; lr_scalar_hist = []
    for t in range(STEPS):
        idx = rng.integers(0, N, BATCH)
        if mode == "pergroup":
            half = BATCH // 2
            la, ga = fwd_back(P, X[idx[:half]], y[idx[:half]])
            lb, gb = fwd_back(P, X[idx[half:]], y[idx[half:]])
            loss = 0.5 * (la + lb)
            g = {k: 0.5 * (ga[k] + gb[k]) for k in ga}
            for grp, keys in GROUPS.items():
                a = gflat(ga, keys); b = gflat(gb, keys)
                snr = max(0.0, float(a @ b / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-12)))  # confidence >=0
                gf = gflat(g, keys)
                if gprev_grp[grp] is not None:
                    pv = gprev_grp[grp]   # EMA-denoised running gradient (low-noise braking ref)
                    cstep = float(gf @ pv / (np.linalg.norm(gf)*np.linalg.norm(pv) + 1e-12))
                    s_grp[grp] = 0.8*s_grp[grp] + 0.2*cstep
                    lr[grp] = float(np.clip(lr[grp]*(1 + mu*snr*s_grp[grp]), lo, hi))
                # update EMA gradient (denoise) then step
                gprev_grp[grp] = gf if gprev_grp[grp] is None else 0.7*gprev_grp[grp] + 0.3*gf
                for k in keys:
                    P[k] -= lr[grp]*g[k]
                lr_hist[grp].append(lr[grp])
        else:
            loss, g = fwd_back(P, X[idx], y[idx])
            if mode == "hd" and g_prev is not None:
                a = gflat(g, list(g)); b = gflat(g_prev, list(g))
                cos = float(a @ b / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-12))
                s_scalar = 0.9*s_scalar + 0.1*cos
                lr = float(np.clip(lr*(1 + mu*s_scalar), lo, hi))
            for k in P:
                P[k] -= lr*g[k]
            g_prev = g; lr_scalar_hist.append(lr)
        losses.append(loss)
    return {"loss": np.array(losses), "lr_grp": lr_hist, "lr_scalar": lr_scalar_hist}


def steps_to(c, thr):
    h = np.where(c <= thr)[0]; return int(h[0]) if len(h) else None


def sm(a, k=15):
    return np.convolve(a, np.ones(k)/k, "valid") if len(a) >= k else a


if __name__ == "__main__":
    t0 = time.time(); X, y = make_data()
    grid = np.logspace(-1.3, 0.7, 11)
    gf = {float(lr): float(run("fixed", lr)["loss"][-1]) for lr in grid}
    LR_GOOD = min(gf, key=gf.get); LR_SMALL = LR_GOOD / 10.0; MU = 0.15

    R = {
        "fixed_good":   run("fixed", LR_GOOD),
        "fixed_small":  run("fixed", LR_SMALL),
        "scalar_hd":    run("hd", LR_SMALL, mu=MU),
        "pergroup_snr": run("pergroup", LR_SMALL, mu=MU),
    }
    curves = {k: v["loss"] for k, v in R.items()}
    best = min(c.min() for c in curves.values()); thr = best * 1.05
    s2t = {k: steps_to(c, thr) for k, c in curves.items()}
    finals = {k: float(sm(c)[-1]) for k, c in curves.items()}
    pg = R["pergroup_snr"]["lr_grp"]
    grp_final = {g: float(v[-1]) for g, v in pg.items()}

    res = {"task": {"D": D, "H": Hd, "V": V, "N": N, "cond": COND, "steps": STEPS, "batch": BATCH},
           "lr_good": LR_GOOD, "lr_small": LR_SMALL, "mu": MU, "threshold": thr, "best": best,
           "steps_to_threshold": s2t, "final_loss": finals,
           "pergroup_final_lrs": grp_final,
           "pergroup_lr_divergence_x": round(max(grp_final.values())/ (min(grp_final.values())+1e-12), 2),
           "wall_s": round(time.time()-t0, 2)}
    (OUT/"results.json").write_text(json.dumps(res, indent=2))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    col = {"fixed_good": "#2ca02c", "fixed_small": "#d62728", "scalar_hd": "#ff7f0e", "pergroup_snr": "#1f77b4"}
    for k, c in curves.items(): a1.plot(sm(c), label=k, color=col[k], lw=1.8)
    a1.axhline(thr, ls="--", c="gray", lw=1); a1.set_yscale("log")
    a1.set_xlabel("step"); a1.set_ylabel("CE loss (smoothed)"); a1.set_title("Loss curves"); a1.legend()
    for g, v in pg.items(): a2.plot(v, lw=1.8, label=f"lr[{g}]")
    a2.axhline(LR_GOOD, ls="--", c="#2ca02c", lw=1, label="grid-best fixed LR")
    a2.set_xlabel("step"); a2.set_ylabel("per-group LR"); a2.set_title("Per-group LR divergence"); a2.legend()
    fig.tight_layout(); fig.savefig(OUT/"curves.png", dpi=110)

    print("=== cycle63 per-group + SNR validation ===")
    print(f"grid-best fixed LR={LR_GOOD:.3f}  start(small)={LR_SMALL:.3f}  thr={thr:.4f}")
    print("steps to threshold:", s2t)
    print("final loss:", {k: round(v,4) for k,v in finals.items()})
    print("per-group final LRs:", {k: round(v,3) for k,v in grp_final.items()},
          f"(diverged {res['pergroup_lr_divergence_x']}x)")
    print(f"wall {res['wall_s']}s")
