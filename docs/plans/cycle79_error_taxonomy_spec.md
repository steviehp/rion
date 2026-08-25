# Cycle 79 Spec — Error Taxonomy Harness (auto-bucketed failure analysis)

**Status: BUILT (2026-07-03) — `cycles/cycle79_error_taxonomy.py`. Selftest passes (8 bucket cases
+ echo-overlap); `--from-json` on the saved hard rows reproduces B=64.7% exactly (buckets: 2
distraction / 2 retrieval-miss / 1 format / 1 extraction). `--live` GPU run on `rion-500m-rag-mt2`
pending. cycle77 extractors hardened (`founder_surname`) + per-qset/ckpt filenames; BMW note's
Founders field fixed (re-index required).**

## Why this cycle exists

Every eval so far reports a single accuracy number, and the failure analysis behind it (Cycle 77's
by-kind breakdown, Cycle 78's echo diagnosis) was done by hand, once, and can't be re-run. That
makes retrain verdicts mushy: when the anti-echo tune comes back and facts-B moves from 88.9% to
X, "did the echo die or did accuracy just shuffle?" needs buckets, not a scalar. Every bucket
below is *mechanically* detectable from data the harness already logs (`run_arm` returns
`answer / hit / ret_hit / fired / dt`; per-question `rows` are already saved). Cheap, no training,
and it compounds every future cycle — buckets tell the 3-experiment freeze where to spend next.

## Method

A pure function `bucket(row, extras) -> str` over per-question records, plus a scripted
multi-turn probe. Single-turn buckets (from Cycle 77 rows, arms A and B):

```
correct          hit=1
retrieval-miss   hit=0 and ret_hit=0                  -> CRO's fault (indexing/embedding/query)
extraction-fail  hit=0 and ret_hit=1                  -> CTO's fault (right chunk in context, wrong answer)
distraction      A-row hit=1 and B-row hit=0          -> retrieval actively hurt (Cycle 77 comparison mode)
format/abstain   answer empty, a greeting, or no entity token overlap with the question
```

`distraction` requires joining A and B rows per question — the harness runs (or loads) both arms.
Multi-turn probe (Cycle 78-style scripted 3-entity conversations, ~12 convos from the company
notes, reusing `gen_multiturn_records` for the script):

```
echo             wrong AND answer's content-token overlap with the PREVIOUS assistant turn
                 exceeds its overlap with the retrieved context (the Ford->Ferrari signature)
contamination    wrong AND a previous entity's gold fact string appears in the current answer
```

Output: `results/error_taxonomy.json` — per-arm bucket counts + the per-question bucket labels,
so two runs (pre/post retrain) diff cleanly. A `--from-json` mode buckets saved results with no
GPU; `--live` mode re-runs the banks (reuses `cycle77_tst_ablation.build_qbank/build_hard_qbank`
and `run_arm` unchanged) and adds the multi-turn probe.

## Pre-registered predictions

| # | Prediction | Basis |
|---|-----------|-------|
| P1 | On facts-B errors, **extraction-fail > retrieval-miss** (retrieval is ~100% but the 500M drops facts it was handed) | Cycle 75 multi-fact gap; Cycle 77 ret-hit=100% at acc=88.9% |
| P2 | On hard-B errors, **distraction is the largest bucket** (>= half), concentrated in `compare` questions | Cycle 77: A wins comparison 6/6, B 4/6 |
| P3 | Multi-turn probe on `rion-500m-rag-tst` (pre-fix ckpt) shows **echo >= 1/3 of wrong turns**; on `rion-500m-rag-mt` echo drops to ~0. If echo persists, next lever = upsample the 186 anti-echo traces, not more epochs | Cycle 78 turn-3; this is the retrain's acceptance test |

## Files
- `cycles/cycle79_error_taxonomy.py` — `bucket()` pure + `--from-json` (CPU) + `--live --ckpt ...` (GPU).
- `results/error_taxonomy.json` — machine-diffable output.

## Verification
`bucket()` unit-tested on hand-written synthetic rows (one per bucket, plus ambiguous ties —
tie-break order: echo > contamination > retrieval-miss > extraction-fail); `--from-json` run on
both saved Cycle 77 JSONs must reproduce their published accuracy numbers exactly before any live
run is trusted; live run only after the anti-echo finetune finishes.
