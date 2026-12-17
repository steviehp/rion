"""Liger fused kernels (BSD-2, linkedin/Liger-Kernel 0.8.6) for RionTransformer training, patched in at runtime so
src/rion_transformer.py stays untouched. Used by cycles/long_ctx_train.py --liger rmsnorm,swiglu,flce.

- rmsnorm: RMSNorm.forward -> LigerRMSNormFunction (one Triton kernel, forward and backward).
- swiglu:  silu(gate) * up -> LigerSiLUMulFunction (the activation only; the three Linears stay, so FP8 still applies).
- flce:    the training loss (targets given, return_logits=False) -> fused linear + cross-entropy: the logits are
           never stored for backward, the gradient is computed chunk by chunk in the forward pass.

    python cycles/liger_patch.py        # self-check on the GPU: patched vs plain loss and gradients
"""
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import src.rion_transformer as rt  # noqa: E402

PARTS = ("rmsnorm", "swiglu", "flce")
_orig = {"rmsnorm": rt.RMSNorm.forward, "swiglu": rt.SwiGLU.forward, "flce": rt.RionTransformer.forward}


def _rmsnorm(self, x):
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    return LigerRMSNormFunction.apply(x, self.weight, self.eps, 0.0, "llama", False)


def _swiglu(self, x):
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    return self.dropout(self.down_proj(LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x))))


@torch.compiler.disable
def _flce(flat_x, w, targets):
    """The fused loss runs outside torch.compile: dynamo can't trace Liger's chunked autograd function."""
    from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
    # accum_dtype fp32: the lm_head gradient is summed over chunks in fp32 (Liger's default sums in the input's bf16)
    loss = LigerFusedLinearCrossEntropyFunction.apply(flat_x, w, targets, None, None, -1, 0.0, 0.0,
                                                      "mean", None, False, torch.float32)
    return loss[0] if isinstance(loss, tuple) else loss


def _forward(self, idx, targets=None, past_key_values=None, start_pos=0, return_cache=False,
             return_logits=True, loss_chunk_tokens=512):
    if targets is None or return_logits or return_cache or past_key_values is not None or start_pos:
        return _orig["flce"](self, idx, targets, past_key_values, start_pos, return_cache, return_logits,
                             loss_chunk_tokens)
    x = self.emb_dropout(self.tok_emb(idx))
    ckpt_every = getattr(self, "checkpoint_every", 1)
    for i, block in enumerate(self.blocks):
        if self.use_gradient_checkpointing and self.training and (i % ckpt_every == 0):
            x, _ = torch.utils.checkpoint.checkpoint(block, x, self.rope_freqs, None, 0, use_reentrant=False)
        else:
            x, _ = block(x, self.rope_freqs, past_key_value=None, start_pos=0)
    x = self.final_norm(x)
    flat_x = x.reshape(-1, x.size(-1))
    w = self.lm_head.weight
    if flat_x.dtype != w.dtype:                     # under autocast the hidden state is bf16, the weight fp32
        flat_x = flat_x.to(torch.bfloat16)
        w = w.to(torch.bfloat16)
    loss = _flce(flat_x, w, targets.reshape(-1))
    return None, loss


def apply(parts=PARTS):
    """Patch the named parts in (any of rmsnorm, swiglu, flce). Returns the list applied."""
    parts = [p.strip() for p in (parts.split(",") if isinstance(parts, str) else parts) if p.strip()]
    bad = set(parts) - set(PARTS)
    if bad:
        raise ValueError(f"unknown Liger part(s): {sorted(bad)}; choose from {PARTS}")
    if "rmsnorm" in parts:
        rt.RMSNorm.forward = _rmsnorm
    if "swiglu" in parts:
        rt.SwiGLU.forward = _swiglu
    if "flce" in parts:
        rt.RionTransformer.forward = _forward
    return parts


def restore():
    rt.RMSNorm.forward = _orig["rmsnorm"]
    rt.SwiGLU.forward = _orig["swiglu"]
    rt.RionTransformer.forward = _orig["flce"]


def _self_check():
    """Both paths in bf16 autocast, each measured against exact fp32 gradients (bf16 vs bf16 alone is all noise).
    Passes if Liger's gradient error is no worse than 1.25x the plain path's, on every tensor group checked."""
    dev = torch.device("cuda")
    torch.manual_seed(0)
    cfg = rt.RionConfig(n_layers=4, n_heads=8, d_model=512, d_ff=1408, context_length=1024, vocab_size=32000)
    model = rt.RionTransformer(cfg).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)        # a little training: random-init grads are degenerate
    seq = torch.randint(0, 500, (1, 1025), device=dev).repeat(4, 1)
    for _ in range(60):
        opt.zero_grad()
        _, loss = model(seq[:, :-1], seq[:, 1:], return_logits=False)
        loss.backward()
        opt.step()
    idx, tgt = seq[:2, :-1], seq[:2, 1:].clone()
    tgt[:, -100:] = -1                                           # padding positions are ignored either way

    def run(amp):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            _, loss = model(idx, tgt, return_logits=False)
        loss.backward()
        return loss.item(), {n: p.grad.float().clone() for n, p in model.named_parameters() if p.grad is not None}

    ref_loss, ref = run(False)

    def err(g):
        return max(((g[n] - ref[n]).norm() / (ref[n].norm() + 1e-12)).item() for n in ref)

    base_loss, base_g = run(True)
    base_err = err(base_g)
    print(f"plain    loss {base_loss:.5f} (fp32 {ref_loss:.5f})   worst grad error vs fp32 {base_err:.2e}")
    ok = True
    for parts in [[p] for p in PARTS] + [list(PARTS)]:
        apply(parts)
        loss, g = run(True)
        restore()
        e = err(g)
        good = abs(loss - ref_loss) <= abs(base_loss - ref_loss) + 1e-3 * abs(ref_loss) and e <= 1.25 * base_err
        ok &= good
        print(f"{'+'.join(parts):22s} loss {loss:.5f}   worst grad error vs fp32 {e:.2e}   {'OK' if good else 'WORSE'}")
    print("SELF-CHECK", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _self_check() else 1)
