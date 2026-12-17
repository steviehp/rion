"""Aligned training windows: pack whole documents into fixed rows, and train on whole rows.

The trainer (cycles/pretrain_500m.py get_batch) cuts each window at a random token, so a window often starts in
the middle of a conversation or a notes example: in the Stage 1 mix ~30% of far-back answers and a third of
UltraChat's last replies were trained with their start cut off (training the model to answer without the note).
Here documents are best-fit packed into rows of ctx+1 tokens (EOS between them, PAD at the end of a row), and
training samples whole rows; PAD targets become -1, which the loss ignores. A document longer than a row is split
into row-sized pieces (unavoidable). Used by cycles/long_ctx_train.py --aligned; the trainer file is untouched.

    python cycles/aligned_windows.py --src data/stage1_mix --out data/stage1_mix_aligned --ctx 4096
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

EOS, PAD = 2, 3


def pack_rows(docs, row_len, pad=PAD):
    """Best-fit-decreasing: each document (longest first) goes into the open row with the least room that still
    fits it. Returns a (rows, row_len) uint16 array, rows padded with `pad`."""
    pieces = []
    for d in docs:
        for s in range(0, len(d), row_len):
            pieces.append(d[s:s + row_len])
    pieces.sort(key=len, reverse=True)
    rows = []                                   # list of lists of pieces
    room = np.zeros(row_len + 1, dtype=np.int64)  # room[c] = how many open rows have exactly c tokens free
    by_room = [[] for _ in range(row_len + 1)]
    for p in pieces:
        n = len(p)
        fits = np.flatnonzero(room[n:])
        if len(fits):
            c = n + int(fits[0])
            r = by_room[c].pop()
            room[c] -= 1
        else:
            r, c = len(rows), row_len
            rows.append([])
        rows[r].append(p)
        left = c - n
        if left:
            by_room[left].append(r)
            room[left] += 1
    out = np.full((len(rows), row_len), pad, dtype=np.uint16)
    for i, parts in enumerate(rows):
        flat = np.concatenate(parts)
        out[i, :len(flat)] = flat
    return out


def aligned_batch(mm, batch_size, ctx, device, pad=PAD):
    """Like the trainer's get_batch, but each window is one whole packed row; PAD targets are -1 (ignored)."""
    row = ctx + 1
    n_rows = len(mm) // row
    ix = np.random.randint(0, n_rows, size=batch_size, dtype=np.int64)
    rows = np.stack([np.asarray(mm[i * row:(i + 1) * row], dtype=np.int64) for i in ix])
    x = torch.from_numpy(rows[:, :ctx].copy())
    y = torch.from_numpy(rows[:, 1:].copy())
    y[y == pad] = -1
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()
    a = np.array(np.memmap(os.path.join(args.src, "train.bin"), dtype=np.uint16, mode="r"))
    assert not (a == PAD).any(), "the source already contains the PAD token"
    docs = [d for d in np.split(a, np.flatnonzero(a == EOS) + 1) if len(d)]
    rows = pack_rows(docs, args.ctx + 1)
    rng = np.random.default_rng(0)
    rows = rows[rng.permutation(len(rows))]
    os.makedirs(args.out, exist_ok=True)
    rows.tofile(os.path.join(args.out, "train.bin"))
    for f in os.listdir(args.src):                  # validation stays as it is: the eval reads documents whole
        if f.startswith("val") and f.endswith(".bin"):
            shutil.copyfile(os.path.join(args.src, f), os.path.join(args.out, f))
    meta = json.load(open(os.path.join(args.src, "meta.json")))
    meta.update({"packed_row": args.ctx + 1, "pad": PAD, "rows": int(len(rows)),
                 "pad_share": float((rows == PAD).mean()), "packed_from": args.src,
                 "train_tokens": int(rows.size)})
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"{len(docs):,} documents -> {len(rows):,} rows of {args.ctx + 1}; padding {meta['pad_share']:.2%}")


if __name__ == "__main__":
    main()
