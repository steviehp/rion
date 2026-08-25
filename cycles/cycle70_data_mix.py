"""
cycle70_data_mix.py  --  Does mixing a COMPUTE task into pretraining buy compute skill,
and what does it cost general-text loss?  (Sandbox NanoRion probe, pure NumPy.)

WHY: RION's bet (Path 3) is tiny-core + retrieval -- retrieval handles factual STORAGE, but
generation/COMPUTATION (e.g. the C-Suite CTO writing code) must live in the weights. FineWeb-Edu
(the 500M corpus) is general text, not code/compute. This probe asks, at nano scale, the same
question the real run faces: add a compute-data fraction -> does the model acquire the skill, and
how much general-text loss does it cost?

NON-BAIT CONTROLS (lessons from cycle66's retraction):
  - FIXED vocab + FIXED params across every condition; only the data MIX RATIO changes.
  - EQUAL compute budget (same steps, same batch) across conditions.
  - The compute task is graded on FRESH samples -> success = generalization, not table memorization.
  - BOTH metrics always reported (compute skill AND general-text loss); no cherry-picking.

TWO COMPUTE TASKS (MODE env var):
  - "copy"   (default): copy 3 payload tokens after a delimiter. Induction/routing skill a 2-layer
               nano model reliably learns -> gives a clean, in-capacity signal.
  - "modadd": "a + b = (a+b) mod P" with held-out operand pairs. HARDER (grokking). At nano scale
               (d=48,L=2,~2.5k steps) it does NOT learn even in-distribution (acc ~ chance). That is
               itself a finding: skill difficulty is capacity-bound, and real code is harder than copy,
               so the real run needs a non-trivial code fraction AND enough capacity -- not a token mix.

RESULT (copy, d=48,L=2,T=10,B=64,2500 steps; see cycle70_results.json):
  ratio 0.00 -> copy 0.08 (chance ~0.025), general_loss 2.600   # no compute data -> no skill
  ratio 0.15 -> copy 1.00,                 general_loss 2.606   # 15% mix -> full skill, +0.005 loss
  ratio 0.30 -> copy 1.00,                 general_loss 2.604
  ratio 0.50 -> copy 1.00,                 general_loss 2.615   # cost starts to show by 50%
  => a modest compute fraction (~15-30%) buys the skill at negligible general-text cost.

Run:  python cycles/cycle70_data_mix.py            # full sweep, copy task
      MODE=modadd python cycles/cycle70_data_mix.py
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "lib"))
from nano_rion import NanoRion

MODE   = os.environ.get("MODE", "copy")
G, P   = 24, 13
SEP    = G + P            # also used as PLUS in modadd
EQ     = G + P + 1
PAD    = G + P + 2
BOS    = G + P + 3
V, T   = G + P + 4, 10
d, H, L = 48, 4, 2
STEPS  = int(os.environ.get("STEPS", 2500))
B, LR, WD = 64, 2e-3, 0.01
RATIOS = [float(x) for x in os.environ.get("RATIOS", "0.0,0.15,0.30,0.50,1.0").split(",")]
TRAIN_FRAC, SEED = 0.85, 0

rng = np.random.default_rng(SEED)
Tmat = rng.random((G, G)) ** 3
Tmat /= Tmat.sum(1, keepdims=True)

def gen_general(batch, r):
    s = np.empty((batch, T + 1), dtype=np.int64)
    s[:, 0] = r.integers(0, G, batch)
    for t in range(1, T + 1):
        cdf = np.cumsum(Tmat[s[:, t - 1]], axis=1)
        s[:, t] = (r.random(batch)[:, None] < cdf).argmax(1)
    return s

# ---- compute task builders ----
all_pairs = [(a, b) for a in range(P) for b in range(P)]
rng.shuffle(all_pairs)
n_tr = int(len(all_pairs) * TRAIN_FRAC)
train_pairs, test_pairs = all_pairs[:n_tr], all_pairs[n_tr:]

def copy_seqs(batch, r):
    pl = r.integers(0, P, (batch, 3))
    s = np.full((batch, T + 1), PAD, dtype=np.int64)
    s[:, 0] = BOS; s[:, 1:4] = G + pl; s[:, 4] = SEP; s[:, 5:8] = G + pl
    return s

def modadd_seqs(pairs):
    s = np.full((len(pairs), T + 1), PAD, dtype=np.int64)
    for i, (a, b) in enumerate(pairs):
        c = (a + b) % P
        s[i, 0] = BOS; s[i, 1] = G + a; s[i, 2] = SEP; s[i, 3] = G + b; s[i, 4] = EQ; s[i, 5] = G + c
    return s

def gen_compute(batch, r):
    if MODE == "copy":
        return copy_seqs(batch, r)
    return modadd_seqs([train_pairs[i] for i in r.integers(0, len(train_pairs), batch)])

def batch_for(ratio, r):
    nc = int(round(B * ratio)); parts = []
    if nc > 0:      parts.append(gen_compute(nc, r))
    if B - nc > 0:  parts.append(gen_general(B - nc, r))
    s = np.concatenate(parts, 0); s = s[r.permutation(len(s))]
    return s[:, :T], s[:, 1:T + 1]

# ---- AdamW ----
def init_adam(Pp): return ({k: np.zeros_like(v) for k, v in Pp.items()},
                           {k: np.zeros_like(v) for k, v in Pp.items()})
def adam(Pp, g, m, v, t, lr, b1=0.9, b2=0.98, eps=1e-8, wd=WD):
    for k in Pp:
        m[k] = b1 * m[k] + (1 - b1) * g[k]
        v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k]
        Pp[k] -= lr * ((m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps) + wd * Pp[k])

# ---- eval sets (fresh -> generalization) ----
gen_te = gen_general(512, np.random.default_rng(999))
if MODE == "copy":
    ev = copy_seqs(400, np.random.default_rng(7)); ev_idx = ev[:, :T].copy(); ev_pl = ev[:, 1:4] - G
    def compute_acc(model):
        model.forward(ev_idx, np.zeros_like(ev_idx)); p = model.cache[5]
        preds = np.stack([p[:, 4, :].argmax(1), p[:, 5, :].argmax(1), p[:, 6, :].argmax(1)], 1)
        return float(np.mean(preds == (G + ev_pl))), float(np.mean(np.all(preds == (G + ev_pl), 1)))
else:
    ev = modadd_seqs(test_pairs); ev_idx = ev[:, :T].copy(); ev_c = np.array([(a + b) % P for a, b in test_pairs])
    def compute_acc(model):
        model.forward(ev_idx, np.zeros_like(ev_idx))
        pred = model.cache[5][:, 4, :].argmax(1)
        a = float(np.mean(pred == (G + ev_c))); return a, a

def gloss(model):
    return model.forward(gen_te[:, :T], gen_te[:, 1:T + 1])

def main():
    print(f"cycle70 data-mix probe | MODE={MODE} | V={V} d={d} L={L} T={T} B={B} steps={STEPS} | chance~{1.0/V:.3f}")
    results = {"_meta": {"mode": MODE, "V": V, "d": d, "L": L, "T": T, "B": B, "steps": STEPS,
                         "chance_pertoken": round(1.0 / V, 3)}}
    for ratio in RATIOS:
        t0 = time.time()
        model = NanoRion(V, T, d, H, L, seed=SEED)
        m, v = init_adam(model.P); tr = np.random.default_rng(1234)
        for step in range(1, STEPS + 1):
            idx, tgt = batch_for(ratio, tr)
            model.forward(idx, tgt); g = model.backward(); adam(model.P, g, m, v, step, LR)
        acc, exact = compute_acc(model); gl = gloss(model)
        results[f"{ratio:.2f}"] = {"compute_acc": acc, "compute_exact": exact,
                                   "general_loss": gl, "secs": round(time.time() - t0, 1)}
        print(f"  ratio={ratio:.2f} | compute acc={acc:.3f} exact={exact:.3f} | general_loss={gl:.4f} | {time.time()-t0:.0f}s")
    out = os.path.join(os.path.dirname(__file__), "..", "scratch", "cycle70_results.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"saved -> {os.path.normpath(out)}")

if __name__ == "__main__":
    main()
