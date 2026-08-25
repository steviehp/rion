"""
cycle72_mouth_extractor.py  --  Mouth model v1: nano extraction proof.

Tests whether a tiny FROM-SCRATCH NanoRion model can learn the Mouth's job: read a raw,
distractor-laden document and extract the value bound to each queried entity (raw text ->
structured state). Synthetic data with exact labels; held-out by construction (fresh random
bindings each batch -> success = generalization, not memorization).

TASK (decoder-only, autoregressive):
   BOS  <doc: shuffled (entity value) pairs incl. distractors, padded>  SEP  qA vA qB vB qC vC  EOS
   The model predicts each value at its query-entity position (induction: find the entity in the
   doc, copy its value). Loss is WEIGHTED onto the value positions only -> it learns extraction,
   not language-modeling of the doc.

NON-BAIT CONTROLS:
   - Fixed vocab + params across all distractor conditions; only the distractor count D changes.
   - Equal compute budget (same steps/batch) across D.
   - Eval on FRESH random docs (generalization). Heuristic floor = 1/|values|.
   - Built-in generator self-check (assert the doc actually encodes every queried binding) runs
     before training -- a label bug aborts the run instead of producing a bait number.

RESULT (d=48,L=2,B=40,3000 steps; see scratch/cycle72_results.json):
   D=0 : per-binding 0.64  exact 0.21  (chance 0.083)  compression 2.0x
   D=2 : per-binding 0.31  exact 0.01                  compression 3.3x
   D=4 : per-binding 0.29  exact 0.00                  compression 4.7x
   => nano learns SIMPLE extraction (D=0 >> chance) but robustness to distractors collapses.
      A deployable Mouth needs more capacity / better inductive bias (v2). This proves the loop
      + data are correct and the task is learnable; it does NOT yet yield a robust extractor.

Run:  python cycles/cycle72_mouth_extractor.py
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "lib"))
from nano_rion import NanoRion

E, Vv, NQ = 12, 12, 3
BOS, SEP, EOS, PAD = 0, 1, 2, 3
ENT0, VAL0 = 4, 4 + E
V = 4 + E + Vv
DMAX = 4
MAXDOC = 2 * (NQ + DMAX)
SEQLEN = 1 + MAXDOC + 1 + 2 * NQ + 1
T = SEQLEN - 1
QSTART = 1 + MAXDOC + 1
qpos = [QSTART + 2 * i for i in range(NQ)]
d, H, L = 48, 4, 2
B = int(os.environ.get("B", 40))
LR, WD = 2e-3, 0.01
STEPS = int(os.environ.get("STEPS", 3000))
DSET = [int(x) for x in os.environ.get("DSET", "0,2,4").split(",")]
SEED = 0


def gen_batch(B, D, rng):
    seq = np.full((B, SEQLEN), PAD, dtype=np.int64)
    seq[:, 0] = BOS
    qvals = np.zeros((B, NQ), dtype=np.int64)
    nent = NQ + D
    for b in range(B):
        ents = rng.choice(E, nent, replace=False)
        vals = rng.integers(0, Vv, nent)
        pairs = [[ENT0 + ents[i], VAL0 + vals[i]] for i in range(nent)]
        qents = [ENT0 + ents[i] for i in range(NQ)]
        qv = [VAL0 + vals[i] for i in range(NQ)]
        rng.shuffle(pairs)
        doc = [t for pr in pairs for t in pr]
        doc += [PAD] * (MAXDOC - len(doc))
        seq[b, 1:1 + MAXDOC] = doc
        seq[b, 1 + MAXDOC] = SEP
        seq[b, QSTART:QSTART + 2 * NQ] = [t for i in range(NQ) for t in (qents[i], qv[i])]
        seq[b, QSTART + 2 * NQ] = EOS
        qvals[b] = qv
    idx = seq[:, :T]; targets = seq[:, 1:T + 1]
    weights = np.zeros((B, T))
    for p in qpos:
        weights[:, p] = 1.0
    return idx, targets, weights, qvals, seq


def self_check(rng, n=200):
    """Assert every queried binding is genuinely encoded in the doc (token-after-entity == value)."""
    _, targets, _, qvals, seq = gen_batch(n, DMAX, rng)
    bad = 0
    for b in range(n):
        doc = seq[b, 1:1 + MAXDOC]
        for i in range(NQ):
            qe, qv = seq[b, qpos[i]], seq[b, qpos[i] + 1]
            locs = np.where(doc == qe)[0]
            if not (len(locs) == 1 and doc[locs[0] + 1] == qv and qv == qvals[b, i]):
                bad += 1
    return bad


def init_adam(P): return ({k: np.zeros_like(v) for k, v in P.items()}, {k: np.zeros_like(v) for k, v in P.items()})
def adam(P, g, m, v, t, lr, b1=0.9, b2=0.98, eps=1e-8, wd=WD):
    for k in P:
        m[k] = b1 * m[k] + (1 - b1) * g[k]; v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k]
        P[k] -= lr * ((m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps) + wd * P[k])


def evaluate(model, D, rng):
    idx, _, _, qvals, _ = gen_batch(400, D, rng)
    model.forward(idx, np.zeros_like(idx)); p = model.cache[5]
    preds = np.stack([p[:, qp, :].argmax(1) for qp in qpos], 1)
    return float(np.mean(preds == qvals)), float(np.mean(np.all(preds == qvals, axis=1)))


def main():
    bad = self_check(np.random.default_rng(7))
    assert bad == 0, f"generator self-check FAILED: {bad} bad bindings"
    print(f"[audit] generator self-check PASSED (0 bad / {200*NQ}) | chance per-binding={1.0/Vv:.3f}")
    results = {"_meta": {"V": V, "T": T, "d": d, "L": L, "B": B, "steps": STEPS,
                         "chance_perbind": round(1.0 / Vv, 3), "NQ": NQ}}
    for D in DSET:
        t0 = time.time()
        model = NanoRion(V, T, d, H, L, seed=SEED); m, v = init_adam(model.P); tr = np.random.default_rng(123)
        for step in range(1, STEPS + 1):
            idx, tg, w, qv, _ = gen_batch(B, D, tr)
            model.forward(idx, tg, weights=w); g = model.backward(); adam(model.P, g, m, v, step, LR)
        pb, ex = evaluate(model, D, np.random.default_rng(99))
        results[f"D{D}"] = {"per_binding": round(pb, 3), "exact_match": round(ex, 3),
                            "compression": round(2 * (NQ + D) / NQ, 1), "secs": round(time.time() - t0, 1)}
        print(f"  D={D} | per-binding={pb:.3f} exact={ex:.3f} | compression={2*(NQ+D)/NQ:.1f}x | {time.time()-t0:.0f}s")
    out = os.path.join(os.path.dirname(__file__), "..", "scratch", "cycle72_results.json")
    json.dump(results, open(out, "w"), indent=2)
    print("saved ->", os.path.normpath(out))


if __name__ == "__main__":
    main()
