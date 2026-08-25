# Cycle 80 Spec — Uncertainty Measurement → the Retrieve-or-Not Gate

**Status: Part-1 harness BUILT (2026-07-03) — `cycles/cycle80_uncertainty.py` (s1/s2 from a
logprob-logging decode, s3 from the retriever, s4 consistency@k; AUC + gate sweeps + oracle;
selftest passes). GPU run on `rion-500m-rag-mt2` pending; prints GO/NO-GO directly. Part 2 (the
Mouth gate) ships only on GO. Latency floor: serving must stay >= 25 tok/s decode — hard
constraint from Steve.**

## Why this cycle exists

Cycle 77's decisive finding points here: on comparison questions the parametric model wins 6/6
while retrieval drags it to 4/6 — retrieval is a *net negative* when the model already knows.
PROJECT_STATUS next-step 4 ("retrieve-or-not gate on the Mouth") is an uncertainty-estimation
problem: **estimate whether the 500M knows the answer parametrically; retrieve only if not.**
The oracle is already computable: per-question max(A, B) from Cycle 77 rows gives the gate's
upper bound (facts ~94%+, hard ~76%+ vs B's 64.7%). What's unknown is whether any cheap signal
approaches it. Post-SFT confidence is often miscalibrated, so this cycle MEASURES first and only
builds the gate if a signal clears the bar. (Prior art in-repo: Cycle 55's entropy gate split
draftable tokens 98.8% vs 51.2% — the raw signal quality is plausible.)

## Part 1 — measurement (go/no-go)

Run arm A (no retrieval) over both question banks on `rion-500m-rag-mt`, logging per question:

```
s1  mean logprob of generated answer tokens          (free — comes with the decode)
s2  entropy of the first content-token distribution  (free)
s3  retriever top-1 similarity for the raw question  (free — CRO already computes it; measures
                                                      "does the vault even have this")
s4  self-consistency: agreement of k=3 samples at temp 0.8   (~3x decode — measure, likely don't ship)
```

Score each signal by AUC against A-correctness, per qset. Gate policy sweep: retrieve iff
`s < threshold` (2D sweep for s1×s3), report gated accuracy + per-turn latency vs A, B, oracle.

**Go/no-go:** any free signal with AUC >= 0.75 on `hard` → build Part 2. All below → plan B:
a linear probe on the last-layer hidden state at the final prompt token, trained to predict
A-correctness (Cycle 55 exit-probe recipe). Probe train/test split must be BY ENTITY (a company's
questions never straddle the split) or the AUC is leakage. If the probe also fails, publish the
negative and fall back to always-retrieve (status quo, 88.9% facts) — that is an acceptable
outcome; the cycle still yields the calibration curve.

## Part 2 — the gate (only on go)

Gate lives in the Mouth/CEO dispatch (`src/mouth.py` route + `src/route_dispatch.py`), NOT a third
model call — Cycle 76/77 proved extra calls don't pay. Decision rule (cheapest that clears the bar):
`retrieve iff parametric-confidence low OR vault-similarity high` with thresholds from Part 1's
sweep. Costs at most one extra short prefill (~tens of ms on the 5070 Ti against the 0.18 s/turn
budget; comfortably inside the 25 tok/s floor). s4 ships only if it fits that same budget, which
at 3x decode it almost certainly does not.

## Pre-registered predictions

| # | Prediction | Basis |
|---|-----------|-------|
| P1 | s1 (mean logprob) AUC >= 0.75 on facts — known/unknown separate cleanly | A=16.7% vs B=88.9%: most facts are simply absent parametrically, which should read as low confidence |
| P2 | Oracle gate beats B by >= 8 pts on hard while matching B on facts | **VERIFIED 2026-07-02 from saved rows: facts oracle 91.7% vs B 88.9% (+2.8); hard oracle 76.5% vs B 64.7% (+11.8, A-only=2, neither=4). Premise holds — GPU run is justified.** |
| P3 | The best threshold gate recovers >= half of the oracle's gain over B | the miss condition = post-SFT miscalibration (confident wrong answers on comparison), which triggers plan B |
| P4 | s3 alone is NOT sufficient (vault coverage != model ignorance) | comparison questions: vault has both notes, model still better off parametric |

## Files
- `cycles/cycle80_uncertainty.py` — Part 1 harness (reuses cycle77 banks/gen; adds signal logging).
- `results/uncertainty_calibration.json` — signals + correctness per question; AUCs; sweep table.
- Part 2 (conditional): small diffs to `src/mouth.py` / `src/route_dispatch.py` + a `--gate` flag
  in `run_rag.py` behind which everything hides until proven.

## Verification
P2's oracle computed from saved rows before GPU time is spent; AUC implementation checked against
sklearn on random data; gate A/B'd with the SAME questions/checkpoint/seed as the ungated run;
Cycle 79 buckets rerun on gated output (the gate must not create new distraction errors on facts);
latency measured end-to-end at the run_rag level, pass iff >= 25 tok/s decode sustained.
