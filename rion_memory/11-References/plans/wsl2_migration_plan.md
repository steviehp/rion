---
type: reference
source: docs/plans/wsl2_migration_plan.md
---

# WSL2 Migration Plan — Cutting the 500M Pretrain from ~15 Days

**Status: LARGELY SUPERSEDED (2026-06-12).** `triton-windows` 3.7.0 works natively
with torch 2.11+cu128 on both sm_120 cards — the live 500M run restarted with
`--compile` at step 5000 and holds ~7,090 tok/s (**1.45x**, ~10 days remaining).
No WSL2 migration needed for compile. Measured along the way: 5070 Ti is 1.9x
faster than the Blackwell at the 500M workload (438 vs ~840 ms/micro-step);
`--no-checkpoint` is dead on 16 GB (VRAM spill, 20x slower); Inductor can't
codegen the [[Concept-RoPE|RoPE]] complex multiply — tested in Cycle 61: real-arith rewrite gives
compiled parity and 11% slower eager, so the complex impl stays (no upside there).
WSL2 (Ubuntu-24.04 confirmed installed, both GPUs visible, no torch yet) is
still the path for NCCL if asymmetric DDP is ever built — see Phase 2.

Resolves futureplans.md section 1 ([[Concept-Triton-Kernels|Triton]]/WSL2, "highest-value move") against the
live `cycles/pretrain_500m.py` run on the Blackwell.

---

## 0. Verified facts (from the running script + live log)

- Throughput: ~4,900 tok/s native Windows, bf16 autocast, gradient checkpointing ON.
- Tokens/step: 4 batch x 16 accum x 1024 ctx = 65,536 → ~13.4 s/step.
- 100k steps total → ~15.5 days wall from step 0.
- Resume is clean: `--resume` restores model + optimizer + step (pretrain_500m.py:188-194),
  and the LR schedule is stateless (`get_lr(step, ...)` — recomputed, nothing to restore).
  Data sampling is i.i.d. random over the memmap, so there is no sampler position to lose.
- Full checkpoints (`step_N.pt`, with optimizer) land every 2,500 steps ≈ every 9.3 h.
  `best.pt` has NO optimizer state — never resume from it.
- `--compile` flag already exists in the script. `--no-checkpoint` flag also exists
  (~30% faster if activations fit, per its own help text).

## 1. Expected numbers

| Configuration | tok/s (est.) | Remaining time from ~step 5k | Saved |
| :--- | :--- | :--- | :--- |
| Current (native, grad-ckpt) | 4,900 | ~14.4 d | — |
| WSL2 + torch.compile | 6,400–7,400 (1.3–1.5x) | ~9.6–11 d | ~4 d |
| + `--no-checkpoint` (if VRAM fits) | ~8,300–9,800 (1.7–2.0x) | ~7.2–8.5 d | ~6–7 d |
| + asymmetric DDP w/ 5070 Ti (NCCL) | ~16,000+ (3x+) | ~4.5 d | ~10 d (build risk) |

DDP row assumes the futureplans s2 micro-step ratio (5070 Ti 0.16s vs Blackwell
0.39s) holds at 500M — measured at smaller scale, treat as hypothesis until Phase 3 probes it.

## 2. Phase 0 — prep that costs the run nothing (can do today)

1. **Pause Windows updates** (already a DO-NOW; a surprise reboot is the real
   15-day risk regardless of migration).
2. Install WSL2 + Ubuntu 24.04: `wsl --install -d Ubuntu-24.04`.
3. Inside WSL: CUDA-enabled PyTorch (cu126+ wheel), `triton`, `sentencepiece`, `numpy`.
   NVIDIA driver passes through automatically — do NOT install a Linux driver in WSL.
4. **Copy the data bins to ext4** (e.g. `~/rion-data/pretrain_v2/`): `train.bin`,
   `val.bin`, `meta.json`. This is mandatory — `np.memmap` random reads through
   `/mnt/c` go over the 9P file bridge and would erase the entire compile gain.
   Repo code can stay on `/mnt/c` (read once at startup); the checkpoint output
   dir should also be ext4 (4.7 GB+ writes every 2,500 steps), synced back to
   NTFS by a cron/script if desired.
5. Smoke test on the **5070 Ti** (free, doesn't touch the run): 200 steps of
   `pretrain_500m.py --gpu 5070 --compile --max-steps 200 --out /tmp/smoke`
   against the ext4 bins. Confirms [[Concept-Triton-Kernels|Triton]] compiles the model, measures the real
   speedup ratio, and tests `--no-checkpoint` VRAM headroom at batch 4 / ctx 1024.
   (Both cards are 16 GB — a fit on the 5070 Ti predicts a fit on the Blackwell.)

## 3. Phase 1 — the cutover (~30 min downtime)

1. Wait for the next `step_N.pt` (every 2,500 steps; max wait 9.3 h — do not
   shorten `--ckpt-interval` on the live run).
2. Stop the Windows run immediately after the save. Anything past the checkpoint
   is lost, so cut over right after one lands.
3. Copy `step_N.pt` + `checkpoints/rion-500m/training_log.json` to ext4.
   (The script appends to `training_log.json` in `--out`; carrying it over keeps
   `best_val` and the curve history continuous.)
4. Resume in WSL:
   ```
   python cycles/pretrain_500m.py --resume <ext4>/step_N.pt \
       --data <ext4>/pretrain_v2 --out <ext4>/checkpoints/rion-500m \
       --compile [--no-checkpoint if smoke test passed]
   ```
5. Watch 100 steps: first step slow (compile), then tok/s should settle 30%+
   above 4,900. Val at the next eval should land on the existing curve (compile
   changes numerics slightly; a few millinats of wobble is normal, a jump is not).

**Abort path:** if anything is off, the Windows environment is untouched —
resume natively from the same `step_N.pt` and lose only the downtime.

## 4. Known gotchas

- **`_orig_mod.` prefix:** after `torch.compile`, `model.state_dict()` keys are
  prefixed with `_orig_mod.`. Checkpoints saved by the compiled run will not load
  into an uncompiled model (or into [[Concept-Supervised-Fine-Tuning|SFT]] scripts) without stripping. One-line fix
  to make before cutover — save the unwrapped module:
  ```python
  raw_model = model
  # ... after: model = torch.compile(model)
  # save raw_model.state_dict() everywhere instead of model.state_dict()
  ```
  Conversely, resuming an *unprefixed* Windows checkpoint works fine because the
  script loads state BEFORE wrapping in compile (lines 188 → 196). Good ordering, keep it.
- **`model.generate` under compile** (`--gen-interval` samples): dynamic shapes
  may trigger recompiles or graph breaks. Harmless but slow; if sampling stalls,
  set `--gen-interval` huge and sample offline from checkpoints instead.
- **GPU naming in WSL:** verify `nvidia-smi` name strings inside WSL before
  trusting `--gpu blackwell` / `RION_GPU` (the pre-torch pinning logic is
  unchanged, but the reported names can differ).
- **ext4 disk budget:** bins (~14 GB) + checkpoints (4.7 GB x ~40 step saves if
  kept) — prune old `step_N.pt` or sync-and-delete to NTFS.

## 5. Phase 2 (optional) — asymmetric DDP, NCCL edition

Only after Phase 1 is stable. This is futureplans s2 / Cycle 37, now viable
because WSL2 provides NCCL (Cycle 50's Gloo 0.43 GB/s failure mode is gone;
Cycle 56 measured the bus itself at 5.5 GB/s).

- Probe first: time a 500M micro-step on each card under WSL+compile to get the
  real split ratio (the 0.16/0.39 numbers predate the 500M).
- Split the 16 accum micro-batches proportionally (ratio ~2.4 → 11:5), scale
  gradient contributions by actual token counts, sync once per step via NCCL all-reduce.
- Cost: consumes the 5070 Ti for the run's duration + a build/validation cycle.
  Decide only if Phase 1's ~8-day projection still feels too slow.

## 6. Interaction with the [[Concept-Retrieval-Augmented-Generation|RAG]] [[Concept-Supervised-Fine-Tuning|SFT]] plan

Independent of this migration: futureplans s7 requires the **chunk-isolated
encoding layout decision before the 500M [[Concept-Retrieval-Augmented-Generation|RAG]] [[Concept-Supervised-Fine-Tuning|SFT]] data build**. The early-
checkpoint [[Concept-Supervised-Fine-Tuning|SFT]] pipeline shakedown (on the 5070 Ti, vs a ~day-4 `best.pt`) can
proceed in parallel with either path — it conflicts with Phase 2 only (both
want the 5070 Ti).

## 7. Go/no-go checklist

- [ ] Windows updates paused
- [ ] WSL2 + CUDA PyTorch + [[Concept-Triton-Kernels|Triton]] installed
- [ ] Bins copied to ext4, md5-verified
- [ ] 5070 Ti smoke test: compile works, speedup measured, `--no-checkpoint` VRAM verdict
- [ ] `_orig_mod` save fix committed
- [ ] Cutover scheduled right after a `step_N.pt` save
