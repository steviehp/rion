"""
lora.py -- minimal parameter-efficient adapters for the custom RionTransformer (HF `peft` only works
on HF models). One LoRALinear with three interchangeable methods so a cycle can compare them:

  method="lora"  -- classic: dW = (alpha/r) * B@A, A random, B=0 (dW=0 at init).
  method="pissa" -- A,B initialized from the top-r SVD of the base weight (and subtracted from base
                    so the forward is unchanged at init); the principal components become trainable.
                    Faster convergence; beats LoRA. NOTE: this MODIFIES the base weight in place, so a
                    saved adapter is NOT separable from its residual base (fine for in-process cycles;
                    for deployment, save the whole model or keep the residual base alongside).
  method="dora"  -- decouple magnitude (trainable per-output-row scalar m = ||W||) from direction
                    (the LoRA-updated, renormalized weight). ~best accuracy, more compute/VRAM.

Targets (by child attribute name): the attention qkv/out_proj and the SwiGLU gate/up/down projections.
Base params are frozen; only adapter params train.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("qkv", "out_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0, method="lora"):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.method = r, alpha, method
        self.scaling = alpha / r
        out_f, in_f = base.weight.shape
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(r, in_f, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        if method == "pissa":
            self._init_pissa()
        else:
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # B stays 0 -> dW = 0 at init
        if method == "dora":
            self.m = nn.Parameter(base.weight.detach().float().norm(dim=1))   # (out,) column magnitudes

    def _init_pissa(self):
        W = self.base.weight.detach().float()                  # (out, in)
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = self.r
        s = S[:r].sqrt()
        self.B.data = U[:, :r] * s.unsqueeze(0)                # (out, r)
        self.A.data = s.unsqueeze(1) * Vh[:r, :]               # (r, in)
        self.scaling = 1.0                                     # adapter carries principal comps directly
        self.base.weight.data = (W - self.B.data @ self.A.data).to(self.base.weight.dtype)

    def forward(self, x):
        if self.method == "dora":
            W = self.base.weight.float() + self.scaling * (self.B @ self.A)   # (out, in)
            W = self.m.unsqueeze(1) * W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)
            return F.linear(x, W.to(x.dtype), self.base.bias)
        out = self.base(x)
        delta = (self.drop(x).float() @ self.A.t()) @ self.B.t()             # (.., out)
        return out + (self.scaling * delta).to(out.dtype)


def apply_lora(model, r=8, alpha=16, dropout=0.0, method="lora", targets=TARGETS):
    """Freeze the whole model, then replace target Linear children with LoRALinear. Returns the count
    of wrapped layers and the number of trainable parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = 0
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout, method))
                wrapped += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable


def adapter_state_dict(model):
    """Only the adapter tensors (A/B/m) -- a few MB. (PiSSA also needs its residual base; see header.)"""
    return {k: v for k, v in model.state_dict().items() if k.split(".")[-1] in ("A", "B", "m")}


def save_adapter(model, path):
    torch.save(adapter_state_dict(model), path)


def load_adapter(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
