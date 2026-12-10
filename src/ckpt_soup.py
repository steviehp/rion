"""Checkpoint soup / LAWA (Gem #24): average the weights of checkpoints from ONE training run.

Averaging the last few checkpoints along a single trajectory smooths out the noise of the
final steps and often gives a free val-loss drop (LAWA, Kaddour 2022; Sanyal 2023).
It only makes sense for checkpoints that share a trajectory (same run, nearby steps):
averaging unrelated fine-tunes is a different, much riskier thing.

Streams tensor by tensor from mmap'd checkpoints and accumulates each tensor in fp32, so
peak RAM is ~one copy of the result (4B bf16: ~7 GB) plus one fp32 tensor. Optimizer state
is dropped: the soup is for evaluation / inference / a fresh fine-tune, not for resuming.

  python -m src.ckpt_soup checkpoints/rion-4b-heal-c92/step_{125000,127500,130000}.pt \
      --out checkpoints/rion-4b-heal-c92/soup_last3.pt
  python -m src.ckpt_soup --selftest
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _sd(ck):
    sd = ck.get("model") or ck.get("model_state_dict") or ck
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def soup(paths, weights=None, out_dtype=None):
    """Return (state_dict, meta) for the weighted average of `paths`' model weights."""
    if weights is None:
        weights = [1.0] * len(paths)
    assert len(weights) == len(paths) and sum(weights) > 0
    tot = float(sum(weights))
    cks = [torch.load(p, map_location="cpu", mmap=True, weights_only=False) for p in paths]
    sds = [_sd(c) for c in cks]
    keys = list(sds[0])
    for p, s in zip(paths[1:], sds[1:]):
        if set(s) != set(keys):
            raise ValueError(f"{p}: parameter names differ from {paths[0]}")
    out = {}
    for k in keys:
        ref = sds[0][k]
        if any(s[k].shape != ref.shape for s in sds):
            raise ValueError(f"shape mismatch on {k}")
        if not ref.is_floating_point():         # int buffers (none today): take the last
            out[k] = sds[-1][k].clone()
            continue
        acc = torch.zeros(ref.shape, dtype=torch.float32)
        for s, w in zip(sds, weights):
            acc.add_(s[k].float(), alpha=w / tot)
        out[k] = acc.to(out_dtype or ref.dtype)
    meta = {"soup_of": [os.path.abspath(p) for p in paths], "weights": list(weights),
            "step": max(int(c.get("step", 0) or 0) for c in cks)}
    if cks[-1].get("config") is not None:
        meta["config"] = cks[-1]["config"]
    return out, meta


def _selftest():
    import tempfile
    torch.manual_seed(0)
    a = {"w": torch.randn(4, 3), "b": torch.randn(3).bfloat16()}
    b = {"w": torch.randn(4, 3), "b": torch.randn(3).bfloat16()}
    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.pt"), os.path.join(td, "b.pt")
        torch.save({"model": a, "step": 10}, pa)
        torch.save({"model": {"_orig_mod." + k: v for k, v in b.items()}, "step": 20}, pb)
        s, m = soup([pa, pb])
        assert torch.allclose(s["w"], (a["w"] + b["w"]) / 2), "mean wrong"
        assert s["b"].dtype == torch.bfloat16, "dtype not preserved"
        assert m["step"] == 20
        s, _ = soup([pa, pa, pa])
        assert torch.equal(s["w"], a["w"]), "soup of identical ckpts must be identical"
        s, _ = soup([pa, pb], weights=[3, 1])
        assert torch.allclose(s["w"], 0.75 * a["w"] + 0.25 * b["w"]), "weights wrong"
        torch.save({"model": {"w": torch.randn(5, 3), "b": b["b"]}}, pb)
        try:
            soup([pa, pb]); raise AssertionError("shape mismatch not caught")
        except ValueError:
            pass
    print("ckpt_soup selftest: ALL PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpts", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--weights", type=float, nargs="*", default=None)
    ap.add_argument("--out-dtype", choices=["keep", "bf16", "fp32"], default="keep")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if len(a.ckpts) < 2 or not a.out:
        ap.error("need >=2 checkpoints and --out")
    dt = {"keep": None, "bf16": torch.bfloat16, "fp32": torch.float32}[a.out_dtype]
    sd, meta = soup(a.ckpts, a.weights, dt)
    torch.save({"model": sd, **meta}, a.out)
    print(f"wrote {a.out}: mean of {len(a.ckpts)} checkpoints, step {meta['step']}")


if __name__ == "__main__":
    main()
