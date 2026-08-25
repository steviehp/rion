"""
cycle66_capability_scoreboard.py  --  Capability-per-Parameter scoreboard (Path 8, the keystone metric).

Knowledge-injection benchmark (Allen-Zhu "Physics of LMs" style): inject N synthetic facts
(subject -> object), train a dense model at several sizes, measure RECALL. Capability = facts
recalled; the headline number is BITS-OF-KNOWLEDGE / PARAMETER. This is the scoreboard that turns
every future RION experiment into a number instead of a loss-vibe, and the metric on which the
tiny-core + retrieval bet (Path 3) is a real result.

*** BAIT WARNING — v0 RESULT WAS INVALID (caught 2026-06-15) ***
The first run reported d24 recall 0.814 @ 500 steps and called it "capacity-saturated / ~1.2 bits/param,
matches Allen-Zhu". ALL THREE CLAIMS WERE BAIT:
  - d24 @ 500 steps recall 0.814, but @ 1000 steps recall 1.000 -> it was UNDERTRAINED, not saturated.
    No capacity wall was hit; the "bend" was a training artifact.
  - "1.2 bits/param" cherry-picked BLOCK params as denominator; honest bits/TOTAL-param = 0.225 (~10x
    below the 2 bits/param literature limit) -> models are nowhere near saturated at 3000 facts.
  - KV-memory "recall 1.0 at 0 params" is a TAUTOLOGY (a dict looks things up); not evidence of anything.

A NON-BAIT scoreboard requires: (1) train to CONVERGENCE; (2) FIXED small vocab with multi-token
entities so param count does NOT grow with #facts; (3) push #facts until a CONVERGED model saturates,
THEN read bits/param. And the real RION question needs a STORAGE+COMPUTATION task, not pure lookup
(pure facts are trivially offloadable -> retrieval wins by definition, which proves nothing).
The code below is the scaffold; the v0 numbers it printed are retracted. Re-run only with (1)-(3) fixed.

Next experiment (Path 3 proper): a task mixing storage (facts) + computation (reasoning over facts);
measure whether a small core + external memory matches a big dense model on the COMPUTE part while
memory handles storage. That is the >10%, weeks-not-months, assumption-attacking result.

Run (sandbox): python cycles/cycle66_capability_scoreboard.py
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "lib"))
from nano_rion import NanoRion
from muon_numpy import newton_schulz5

Ns, No = 3000, 100
Nf = Ns
BOS, R, SUB0 = 0, 1, 2
OBJ0 = 2 + Ns
V, T = 2 + Ns + No, 4


def make_facts(seed=0):
    g = np.random.default_rng(seed)
    obj = g.integers(0, No, Ns)
    seqs = np.stack([[BOS, SUB0 + i, R, OBJ0 + obj[i]] for i in range(Nf)])
    return seqs, obj


def ismat(k):
    return k != "tok" and "wn" not in k


def train_recall(d, L, seqs, obj, steps=500, B=64, mlr=0.05, elr=0.008, mom=0.9,
                 b1=0.9, b2=0.999, eps=1e-8, seed=1):
    m = NanoRion(V, T, d, 4, L, seed=seed)
    rng = np.random.default_rng(seed + 7)
    st = {k: {"m": 0, "v": 0, "buf": np.zeros_like(m.P[k])} for k in m.P}

    def sch(t):
        if t < 30:
            return t / 30
        p = (t - 30) / (steps - 30)
        return 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * p))

    for t in range(steps):
        ix = rng.integers(0, Nf, B)
        x = seqs[ix]
        ytar = np.concatenate([x[:, 1:], np.full((B, 1), BOS)], 1)
        m.forward(x, ytar)
        g = m.backward()
        lrt = sch(t)
        for k in m.P:
            s = st[k]
            if ismat(k) and m.P[k].ndim == 2:
                s["buf"] = mom * s["buf"] + g[k]
                ge = g[k] + mom * s["buf"]
                O = newton_schulz5(ge)
                m.P[k] -= lrt * mlr * max(1.0, m.P[k].shape[0] / m.P[k].shape[1]) ** 0.5 * O
            else:
                s["m"] = b1 * s["m"] + (1 - b1) * g[k]
                s["v"] = b2 * s["v"] + (1 - b2) * g[k] ** 2
                m.P[k] -= lrt * elr * (s["m"] / (1 - b1 ** (t + 1))) / (np.sqrt(s["v"] / (1 - b2 ** (t + 1))) + eps)
    q = seqs[:, :3]
    m.forward(q, np.zeros_like(q))
    p = m.cache[5]
    pred = p[:, 2, :].argmax(1)
    recall = float((pred == (OBJ0 + obj)).mean())
    total = sum(v.size for v in m.P.values())
    blockp = sum(v.size for k, v in m.P.items() if k.startswith("b"))
    return recall, total, blockp


if __name__ == "__main__":
    seqs, obj = make_facts(0)
    tot_bits = Nf * np.log2(No)
    print(f"CAPABILITY-PER-PARAMETER SCOREBOARD: {Nf} facts, {tot_bits:.0f} bits "
          f"(Allen-Zhu dense limit ~2 bits/param)")
    print(f"{'config':10s} {'params':>9s} {'blockP':>8s} {'recall':>7s} {'bits/blockP':>11s}")
    for d, L in [(24, 2), (48, 2), (96, 2)]:
        rec, pp, bp = train_recall(d, L, seqs, obj, seed=1)
        print(f"  d{d}L{L}   {pp:>9,d} {bp:>8,d} {rec:>7.3f} {rec*tot_bits/bp:>11.3f}")
    print(f"  KV-memory  {'~0':>9s} {'0':>8s} {1.000:>7.3f}   (facts live in DATA, not parameters)")
