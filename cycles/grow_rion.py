"""
grow_rion.py -- depth+width up-scaling: rion-500m (24L x 1280) -> rion-4b (66L x 2048).

Spec: docs/superpowers/specs/2026-08-20-rion-2b-growth-design.md (Rion-4B)

Widen (function-preserving to ~1e-2 logit drift):
  * 2D weights: old block top-left, new rows/cols = N(0, 2e-3) noise
    (exact-zero padding would make new-capacity grads identically zero -> dead).
  * qkv is FUSED (3*d, d): split into Q,K,V, expand each independently, re-fuse.
    head_dim stays 64, new heads append after old ones -> RoPE unchanged.
  * RMSNorm weights: multiply by sqrt(d_old/d_new) (=0.7906 for 1280->2048),
    new entries = that same scale; compensates rms() averaging over more dims.
Deepen (exact identity at init):
  * 42 fresh blocks interleaved among the 24 old ones (LLaMA-Pro); each new
    block's attn.out_proj.weight and ffn.down_proj.weight zeroed -> pre-norm
    residual branches emit exactly 0 -> bitwise-identical logits.

Verification gate: max |logit diff| <= 0.05 on real vault text, else no output
checkpoint and nonzero exit. Verification runs on CPU by default: two fp32
models (2 GB + 13.8 GB) don't reliably fit GPU 0, and 8x256 tokens on CPU
takes only minutes.

Usage:
  python cycles/grow_rion.py --selftest                     # CPU, tiny configs
  python cycles/grow_rion.py \
      --ckpt checkpoints/rion-500m-rag-mt2/best.pt \
      --out checkpoints/rion-4b/grown.pt
"""
import os
import sys
import math
import json
import glob
import argparse

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

NOISE_STD = 2e-3
DRIFT_GATE = 5e-2

BLOCK_TENSORS = [
    "attn_norm.weight", "attn.qkv.weight", "attn.out_proj.weight",
    "ffn_norm.weight", "ffn.gate_proj.weight", "ffn.up_proj.weight",
    "ffn.down_proj.weight",
]


def widen_2d(old, rows, cols, gen, std=None):
    new = torch.randn(rows, cols, generator=gen, dtype=old.dtype) * (NOISE_STD if std is None else std)
    new[:old.shape[0], :old.shape[1]] = old
    return new


def widen_qkv(old, d_old, d_new, gen):
    q, k, v = old.split(d_old, dim=0)
    return torch.cat([widen_2d(m, d_new, d_new, gen) for m in (q, k, v)], dim=0)


def widen_norm(old, d_new):
    scale = math.sqrt(old.shape[0] / d_new)
    new = torch.full((d_new,), scale, dtype=old.dtype)
    new[:old.shape[0]] = old * scale
    return new


def interleave_layout(n_old, n_add):
    """Positions of old blocks with n_add fresh blocks evenly interleaved."""
    layout, inserted = [], 0
    for i in range(n_old):
        layout.append(("old", i))
        target = math.ceil(n_add * (i + 1) / n_old)
        layout.extend([("new", None)] * (target - inserted))
        inserted = target
    assert len(layout) == n_old + n_add
    return layout


def build_grown_state_dict(sd_old, cfg_old, cfg_new, seed):
    assert cfg_new.d_model % cfg_new.n_heads == 0
    assert cfg_old.d_model // cfg_old.n_heads == cfg_new.d_model // cfg_new.n_heads, \
        "head_dim must not change (RoPE tables depend on it)"
    gen = torch.Generator().manual_seed(seed)
    d_o, d_n, f_n = cfg_old.d_model, cfg_new.d_model, cfg_new.d_ff

    # RMSNorm divides by d, so its epsilon must shrink by the same ratio or the
    # weight rescale below is only approximate -- that error compounds over
    # every norm in the stack (measured: 0.078 logit drift at 24L when unfixed).
    eps_o = getattr(cfg_old, "rms_eps", 1e-6)
    cfg_new.rms_eps = eps_o * d_o / d_n

    wide = {
        "tok_emb.weight": widen_2d(sd_old["tok_emb.weight"], cfg_new.vocab_size, d_n, gen),
        "final_norm.weight": widen_norm(sd_old["final_norm.weight"], d_n),
    }
    for i in range(cfg_old.n_layers):
        p = f"blocks.{i}."
        wide[p + "attn_norm.weight"] = widen_norm(sd_old[p + "attn_norm.weight"], d_n)
        wide[p + "attn.qkv.weight"] = widen_qkv(sd_old[p + "attn.qkv.weight"], d_o, d_n, gen)
        wide[p + "attn.out_proj.weight"] = widen_2d(sd_old[p + "attn.out_proj.weight"], d_n, d_n, gen)
        wide[p + "ffn_norm.weight"] = widen_norm(sd_old[p + "ffn_norm.weight"], d_n)
        wide[p + "ffn.gate_proj.weight"] = widen_2d(sd_old[p + "ffn.gate_proj.weight"], f_n, d_n, gen)
        wide[p + "ffn.up_proj.weight"] = widen_2d(sd_old[p + "ffn.up_proj.weight"], f_n, d_n, gen)
        wide[p + "ffn.down_proj.weight"] = widen_2d(sd_old[p + "ffn.down_proj.weight"], d_n, f_n, gen)

    torch.manual_seed(seed)  # deterministic fresh init for the new blocks
    model_new = RionTransformer(cfg_new)
    sd_new = model_new.state_dict()

    layout = interleave_layout(cfg_old.n_layers, cfg_new.n_layers - cfg_old.n_layers)
    for j, (kind, i) in enumerate(layout):
        pj = f"blocks.{j}."
        if kind == "old":
            for t in BLOCK_TENSORS:
                sd_new[pj + t] = wide[f"blocks.{i}." + t]
        else:
            sd_new[pj + "attn.out_proj.weight"] = torch.zeros_like(sd_new[pj + "attn.out_proj.weight"])
            sd_new[pj + "ffn.down_proj.weight"] = torch.zeros_like(sd_new[pj + "ffn.down_proj.weight"])
    sd_new["tok_emb.weight"] = wide["tok_emb.weight"]
    sd_new["lm_head.weight"] = wide["tok_emb.weight"]  # tied
    sd_new["final_norm.weight"] = wide["final_norm.weight"]

    model_new.load_state_dict(sd_new)  # strict: any shape mistake fails here
    return model_new, layout


@torch.no_grad()
def compare_models(model_a, model_b, seqs, device):
    """Two-pass compare: run A over all seqs, then B, so only one model's
    activations are live at a time. Returns (max |logit diff|, mean KL(a||b),
    argmax agreement fraction)."""
    logits_a = []
    model_a.eval().to(device)
    for ids in seqs:
        la, _ = model_a(ids.unsqueeze(0).to(device))
        logits_a.append(la.float().cpu())
    model_a.cpu()

    max_diff, kls, agree, total = 0.0, [], 0, 0
    model_b.eval().to(device)
    for ids, la in zip(seqs, logits_a):
        lb, _ = model_b(ids.unsqueeze(0).to(device))
        lb = lb.float().cpu()
        max_diff = max(max_diff, (la - lb).abs().max().item())
        pa = torch.softmax(la, dim=-1)
        kls.append((pa * (torch.log_softmax(la, -1) - torch.log_softmax(lb, -1))).sum(-1).mean().item())
        agree += (la.argmax(-1) == lb.argmax(-1)).sum().item()
        total += la.shape[1]
    model_b.cpu()
    return max_diff, sum(kls) / len(kls), agree / total


def load_vault_seqs(tokenizer_path, n_seqs, seq_len):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(tokenizer_path)
    files = sorted(glob.glob("rion_memory/**/*.md", recursive=True))
    files = [f for f in files if os.sep + "_" not in f][:40]
    text = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files)
    ids = sp.Encode(text)
    seqs = [torch.tensor(ids[i * seq_len:(i + 1) * seq_len], dtype=torch.long)
            for i in range(n_seqs)]
    assert all(len(s) == seq_len for s in seqs), "not enough vault text to build verify seqs"
    return seqs


def selftest():
    torch.manual_seed(0)
    tiny = dict(vocab_size=128, context_length=64)
    cfg_a = RionConfig(n_layers=4, n_heads=4, d_model=64, d_ff=256, **tiny)
    model_a = RionTransformer(cfg_a)
    sd_a = model_a.state_dict()
    seqs = [torch.randint(0, 128, (32,)) for _ in range(4)]

    # 1) deepen only (same width): must be EXACT
    cfg_c = RionConfig(n_layers=11, n_heads=4, d_model=64, d_ff=256, **tiny)
    model_c, layout = build_grown_state_dict(sd_a, cfg_a, cfg_c, seed=1234)
    d, kl, ag = compare_models(model_a, model_c, seqs, "cpu")
    assert d == 0.0, f"deepen-only must be exact, got max diff {d}"
    print(f"[selftest] deepen-only: exact (layout {[k for k, _ in layout]})")

    # 2) widen only (same depth): small drift
    cfg_b = RionConfig(n_layers=4, n_heads=6, d_model=96, d_ff=320, **tiny)
    model_b, _ = build_grown_state_dict(sd_a, cfg_a, cfg_b, seed=1234)
    d, kl, ag = compare_models(model_a, model_b, seqs, "cpu")
    assert d < DRIFT_GATE, f"widen drift {d} >= {DRIFT_GATE}"
    print(f"[selftest] widen-only: max diff {d:.2e}, KL {kl:.2e}, argmax agree {ag:.3f}")

    # 3) full grow: small drift
    cfg_d = RionConfig(n_layers=11, n_heads=6, d_model=96, d_ff=320, **tiny)
    model_d, _ = build_grown_state_dict(sd_a, cfg_a, cfg_d, seed=1234)
    d, kl, ag = compare_models(model_a, model_d, seqs, "cpu")
    assert d < DRIFT_GATE, f"full-grow drift {d} >= {DRIFT_GATE}"
    print(f"[selftest] full grow: max diff {d:.2e}, KL {kl:.2e}, argmax agree {ag:.3f}")
    print("[selftest] ALL PASS")


def main():
    global NOISE_STD
    ap = argparse.ArgumentParser(description="Grow rion-500m into rion-4b")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/rion-500m-rag-mt2/best.pt")
    ap.add_argument("--out", default="checkpoints/rion-4b/grown.pt")
    ap.add_argument("--model-in", default="500m")
    ap.add_argument("--model-out", default="4b")
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--noise-std", type=float, default=NOISE_STD,
                    help="symmetry-breaking noise for new width entries; drift "
                         "grows ~quadratically with this, so widening to 2048 "
                         "needs a smaller value than the tiny selftest configs")
    ap.add_argument("--verify-seqs", type=int, default=8)
    ap.add_argument("--verify-len", type=int, default=256)
    ap.add_argument("--device", default="cpu",
                    help="verification device; cpu default (4B fp32 barely fits GPU 0)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    NOISE_STD = args.noise_std

    if args.selftest:
        selftest()
        return

    if os.path.exists(args.out) and not args.force:
        sys.exit(f"{args.out} exists; pass --force to overwrite")

    print(f"Loading {args.ckpt}")
    # weights_only load: the ckpt dict carries a pickled RionConfig + args,
    # so allowlist RionConfig instead of disabling the safety check entirely.
    torch.serialization.add_safe_globals([RionConfig])
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd_old = ckpt["model"] if "model" in ckpt else ckpt
    vocab = sd_old["tok_emb.weight"].shape[0]
    cfg_old = getattr(RionConfig, f"rion_{args.model_in}")(vocab_size=vocab)
    cfg_new = getattr(RionConfig, f"rion_{args.model_out}")(vocab_size=vocab)

    model_old = RionTransformer(cfg_old)
    model_old.load_state_dict(sd_old)

    print(f"Growing {cfg_old.n_layers}L x {cfg_old.d_model} -> {cfg_new.n_layers}L x {cfg_new.d_model}")
    model_new, layout = build_grown_state_dict(sd_old, cfg_old, cfg_new, args.seed)

    print(f"Verifying on {args.verify_seqs} vault sequences ({args.device})...")
    seqs = load_vault_seqs(args.tokenizer, args.verify_seqs, args.verify_len)
    max_diff, mean_kl, agree = compare_models(model_old, model_new, seqs, args.device)
    report = {
        "grown_from": args.ckpt, "seed": args.seed, "noise_std": NOISE_STD,
        "layout": [k for k, _ in layout],
        "max_abs_logit_diff": max_diff, "mean_kl": mean_kl, "argmax_agreement": agree,
    }
    print(json.dumps(report, indent=2))
    if max_diff > DRIFT_GATE:
        sys.exit(f"FAIL: max logit drift {max_diff:.4f} > {DRIFT_GATE}; checkpoint NOT saved")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model_new.cpu().state_dict(), "config": cfg_new,
                "grown_from": args.ckpt, "report": report}, args.out)
    print(f"PASS. Saved {args.out}")


if __name__ == "__main__":
    main()
