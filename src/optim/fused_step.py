"""
fused_step.py -- LOMO-style optimizer step inside backward (futureplans.md Gem #2;
OpenLMLab/LOMO, and PyTorch's "optimizer step in backward" recipe).

Normal training holds every gradient until optimizer.step(): for rion-4b that is 6.9 GB of bf16
weights PLUS 6.9 GB of gradients, which is why all-layer APOLLO OOMs on a 16 GB card. Here each
parameter gets its own optimizer, and a post-accumulate-grad hook steps it and frees its gradient
the moment that gradient is final. Peak gradient memory drops to roughly one block's worth.

Consequences the caller must respect:
  * no gradient accumulation -- each backward IS an update (use a bigger micro-batch instead)
  * no global grad-norm clip (the grads never coexist); each tensor is clipped to
    max_norm * sqrt(numel / total_numel), i.e. its share of the global budget
  * whole-model torch.compile defeats it (the compiled backward emits all grads at once);
    compile per block instead

Self-test:  python -m src.optim.fused_step
"""
import math

import torch


class FusedStepOptim:
    """make_opt(param) -> torch.optim.Optimizer over [param] only. Mirrors pretrain_500m.Optims."""

    def __init__(self, params, make_opt, max_norm=1.0):
        self.params = [p for p in params if p.requires_grad]
        self.opts = {p: make_opt(p) for p in self.params}
        total = sum(p.numel() for p in self.params)
        self.max_norm = max_norm
        self._budget = {p: max_norm * math.sqrt(p.numel() / total) for p in self.params}
        self.kinds = ["adamw"]
        self._handles = [p.register_post_accumulate_grad_hook(self._hook) for p in self.params]

    @torch.no_grad()
    def _hook(self, p):
        if self.max_norm and self.max_norm > 0:
            n = p.grad.norm()
            b = self._budget[p]
            p.grad.mul_(torch.clamp(b / (n + 1e-6), max=1.0))
        self.opts[p].step()
        p.grad = None

    # -- the train loop's optimizer interface (Optims-compatible) --------------
    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        pass  # already stepped inside backward

    def set_lr(self, step, args):
        from math import cos, pi
        if step < args.warmup:
            lr = args.max_lr * (step + 1) / args.warmup
        elif step >= args.max_steps:
            lr = args.min_lr
        else:
            r = (step - args.warmup) / max(1, args.max_steps - args.warmup)
            lr = args.min_lr + 0.5 * (1 + cos(pi * r)) * (args.max_lr - args.min_lr)
        for o in self.opts.values():
            for g in o.param_groups:
                g["lr"] = lr
        return lr

    def state_dict(self):
        return {"fused_step": [self.opts[p].state_dict() for p in self.params]}

    def load_state_dict(self, sd):
        if not (isinstance(sd, dict) and "fused_step" in sd):
            raise ValueError("not a fused-step optimizer state (different optimizer saved it)")
        for p, s in zip(self.params, sd["fused_step"]):
            self.opts[p].load_state_dict(s)

    def remove(self):
        for h in self._handles:
            h.remove()


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        ok &= bool(cond)

    def net():
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 8))
        m[2].weight = torch.nn.Parameter(torch.randn(8, 32) * 0.1)
        return m

    torch.manual_seed(1)
    data = [(torch.randn(4, 16), torch.randn(4, 8)) for _ in range(20)]

    a = net(); oa = torch.optim.AdamW(a.parameters(), lr=1e-2, weight_decay=0.1)
    for x, y in data:
        oa.zero_grad(); torch.nn.functional.mse_loss(a(x), y).backward(); oa.step()

    b = net()
    fb = FusedStepOptim(b.parameters(), lambda p: torch.optim.AdamW([p], lr=1e-2, weight_decay=0.1),
                        max_norm=0)
    grads_left = []
    for x, y in data:
        fb.zero_grad(); torch.nn.functional.mse_loss(b(x), y).backward(); fb.step()
        grads_left.append(any(p.grad is not None for p in b.parameters()))
    check("fused AdamW == normal AdamW after 20 steps (no clip)",
          all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a.parameters(), b.parameters())))
    check("no gradient survives backward", not any(grads_left))

    # tied weight (one Parameter used twice): the hook must fire once, on the summed grad
    class Tied(torch.nn.Module):
        def __init__(s):
            super().__init__(); torch.manual_seed(0)
            s.emb = torch.nn.Embedding(10, 6); s.head = torch.nn.Linear(6, 10, bias=False)
            s.head.weight = s.emb.weight
        def forward(s, i):
            return s.head(s.emb(i))
    t1, t2 = Tied(), Tied()
    i = torch.tensor([1, 2, 3]); tgt = torch.tensor([4, 5, 6])
    o1 = torch.optim.SGD(t1.parameters(), lr=0.1)
    o1.zero_grad(); torch.nn.functional.cross_entropy(t1(i), tgt).backward(); o1.step()
    calls = {"n": 0}
    def mk(p):
        o = torch.optim.SGD([p], lr=0.1); real = o.step
        def counted(*a, **k):
            calls["n"] += 1; return real(*a, **k)
        o.step = counted; return o
    f2 = FusedStepOptim(t2.parameters(), mk, max_norm=0)
    torch.nn.functional.cross_entropy(t2(i), tgt).backward()
    check("tied weight stepped exactly once with the summed grad",
          calls["n"] == 1 and torch.allclose(t1.emb.weight, t2.emb.weight, atol=1e-7))

    # per-tensor clip budget: a huge grad gets scaled to its share of max_norm
    p = torch.nn.Parameter(torch.zeros(100)); q = torch.nn.Parameter(torch.zeros(300))
    f3 = FusedStepOptim([p, q], lambda x: torch.optim.SGD([x], lr=1.0), max_norm=1.0)
    (1000 * p.sum() + 1000 * q.sum()).backward()
    total = math.sqrt((p.norm() ** 2 + q.norm() ** 2).item())
    check(f"clipped update norm ~= max_norm (got {total:.3f})", abs(total - 1.0) < 1e-3)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
