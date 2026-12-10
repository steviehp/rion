"""
cautious.py -- Cautious optimizers (Liang et al. 2024, arXiv:2411.16085; kyleliang919/C-Optim).
futureplans.md Gem #3.

Momentum keeps pushing a weight the way it used to go even after this batch's gradient says the
opposite. The cautious mask applies the update u only where it agrees in sign with the current
gradient g, and rescales the survivors so the average step size is unchanged:

    m = (u * g > 0)          u <- u * m / mean(m)

When every coordinate agrees, mean(m) = 1 and the step is exactly the base optimizer's.

Self-test:  python -m src.optim.cautious
"""
import math

import torch


def cautious_(update, grad):
    """In-place cautious mask on an update tensor; returns it."""
    m = (update * grad > 0).to(update.dtype)
    update.mul_(m / m.mean().clamp_min(1e-3))
    return update


class CautiousAdamW(torch.optim.Optimizer):
    """AdamW (decoupled weight decay, bias-corrected) with the cautious mask on the Adam step."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                t = st["step"].item()
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.lerp_(g, 1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.mul_(1 - lr * wd)
                denom = (v.sqrt() / math.sqrt(1 - b2 ** t)).add_(eps)
                u = cautious_(m / denom, g)
                p.add_(u, alpha=-lr / (1 - b1 ** t))
        return loss


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        ok &= bool(cond)

    u = torch.tensor([1.0, -2.0, 3.0, -4.0]); g = torch.tensor([1.0, 1.0, -1.0, -1.0])
    out = cautious_(u.clone(), g)
    check("disagreeing coordinates zeroed", out[1].item() == 0 and out[2].item() == 0)
    check("survivors rescaled by 1/mean(mask)", torch.allclose(out[[0, 3]], torch.tensor([2.0, -8.0])))

    # On a quadratic with a constant gradient direction every coordinate always agrees on step 1,
    # so the first step must match torch.optim.AdamW exactly.
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(50)); b = torch.nn.Parameter(a.detach().clone())
    oa = torch.optim.AdamW([a], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    ob = CautiousAdamW([b], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    for p, o in ((a, oa), (b, ob)):
        (p ** 2).sum().backward(); o.step(); o.zero_grad()
    check("step 1 identical to torch AdamW", torch.allclose(a, b, atol=1e-7))

    # Rosenbrock-style valley: cautious should not be worse than AdamW after 300 steps.
    def run(opt_cls):
        torch.manual_seed(1)
        x = torch.nn.Parameter(torch.tensor([-1.5, 2.0]))
        o = opt_cls([x], lr=2e-2, betas=(0.9, 0.99), weight_decay=0.0)
        for _ in range(300):
            loss = (1 - x[0]) ** 2 + 20 * (x[1] - x[0] ** 2) ** 2
            o.zero_grad(); loss.backward(); o.step()
        x = x.detach()
        return float((1 - x[0]) ** 2 + 20 * (x[1] - x[0] ** 2) ** 2)
    la, lc = run(torch.optim.AdamW), run(CautiousAdamW)
    check(f"Rosenbrock after 300 steps: cautious {lc:.4f} <= adamw {la:.4f}", lc <= la)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
