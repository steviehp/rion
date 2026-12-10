# Rion overnight lab: rules for the agent (Gem #13)

You are running time-boxed training experiments to lower **val_bpb** of a small Rion-shaped LM.
Lower is better. Every run gets the same wall-clock budget, so faster code is a legitimate win.

## What you may change
- `autoresearch/train.py`, and only that file: architecture, optimizer, LR schedule, batch size,
  init, normalisation, attention, anything inside it.

## What you must not change
- `autoresearch/harness.py` (the evaluator, data, budget and GPU choice), `data/`, the tokenizer.
- Nothing in `src/`, `cycles/` or `checkpoints/`. Never touch the healing run (`rion-heal-c92`).
- No git commands. The harness keeps and reverts by snapshot. A human commits.

## The loop
1. Read `autoresearch/results.tsv` (or run `python autoresearch/harness.py report`) to see the
   current best and what has already been tried. Don't repeat a REVERTed idea unchanged.
2. Make ONE focused change to `train.py`, small enough to explain in one line.
3. Run `python autoresearch/harness.py agent-step --name "<one-line description>"`.
   It trains for the budget, scores the result, and then either KEEPs `train.py` (snapshots it as the new best) or
   REVERTs it to the last best. A run must beat the best by `--min-gain` (0.002 bpb).
4. Repeat. Prefer simple changes. A win that adds 50 lines for 0.002 bpb is worse than
   a 3-line one. If two ideas tie, keep the simpler one.

## Taste (what has worked or failed on Rion before; see docs/logs/TRAINING_LOG.md)
- Small microbatches beat big ones on this hardware (Cycle 2026-08-25 sweep).
- Cautious masking tied AdamW (Cycle 91), so don't retry it.
- The architecture gems are already flags: `--canon --gated-attn --dyt --doc-mask --nope-every N`.
  Run `harness.py queue autoresearch/queue.json --seeds 0 1` first for their noise-banded verdicts.
- One run is noisy. Before trusting a KEEP, the human re-checks it with `queue` at 2+ seeds.

## Hardware
- `--gpu auto` uses the PRO 2000 (bf16, 16 GB) only when healing is NOT running, else the
  T2000 (fp32; fp16 is 4.6× slower there, batch auto-drops to 4). Results from the two GPUs
  are not comparable, because the same budget buys different token counts. Compare within one GPU only.
