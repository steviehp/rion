"""
soap.py -- PyTorch implementation of SOAP
(Second-order Optimizer with Orthogonal Adaptive Preconditioners)
Reference: Vyas et al., arXiv:2409.11321 (2024)

Rotates gradients into the eigenbasis of the Kronecker-factored covariance matrices (L and R),
runs Adam/AdamW per-coordinate updates in that eigenbasis, and projects back to weight space.
1D tensors and large embeddings automatically fallback to standard AdamW updates.
"""

import math
import torch
from torch.optim.optimizer import Optimizer
from typing import List, Optional, Tuple


class SOAP(Optimizer):
    """
    SOAP Optimizer for PyTorch.

    Args:
        params: Iterable of parameters to optimize
        lr: Learning rate (default: 3e-3)
        betas: Coefficients used for computing running averages of gradient and its square (default: (0.95, 0.95))
        eps: Term added to the denominator to improve numerical stability (default: 1e-8)
        weight_decay: Weight decay coefficient (default: 0.01)
        precondition_frequency: Frequency (in steps) to update the eigenbasis (default: 10)
        max_precond_dim: Maximum dimension for which to compute 2nd order Kronecker preconditioner (default: 8192)
        correct_bias: Whether to apply Adam bias correction (default: True)
    """

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: Tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 10,
        max_precond_dim: int = 8192,
        correct_bias: bool = True,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            correct_bias=correct_bias,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            lr = group["lr"]
            wd = group["weight_decay"]
            freq = group["precondition_frequency"]
            max_dim = group["max_precond_dim"]
            correct_bias = group["correct_bias"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SOAP does not support sparse gradients")

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    # Check if parameter qualifies for 2D Kronecker preconditioning
                    is_2d = (
                        p.dim() == 2
                        and p.shape[0] <= max_dim
                        and p.shape[1] <= max_dim
                    )
                    state["is_2d"] = is_2d

                    if is_2d:
                        m, n = p.shape
                        state["cov_L"] = torch.eye(m, device=p.device, dtype=p.dtype)
                        state["cov_R"] = torch.eye(n, device=p.device, dtype=p.dtype)
                        state["Q_L"] = torch.eye(m, device=p.device, dtype=p.dtype)
                        state["Q_R"] = torch.eye(n, device=p.device, dtype=p.dtype)

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                # Perform Decoupled Weight Decay
                if wd != 0:
                    p.mul_(1.0 - lr * wd)

                # Compute bias correction multipliers
                if correct_bias:
                    bias_correction1 = 1.0 - beta1 ** step
                    bias_correction2 = 1.0 - beta2 ** step
                else:
                    bias_correction1 = 1.0
                    bias_correction2 = 1.0

                if state["is_2d"]:
                    # Update Kronecker covariance matrices
                    # L = G * G^T, R = G^T * G
                    cov_L = state["cov_L"]
                    cov_R = state["cov_R"]
                    Q_L = state["Q_L"]
                    Q_R = state["Q_R"]

                    # Update covariance buffers
                    cov_L.mul_(beta2).addmm_(grad, grad.t(), beta=1.0, alpha=(1.0 - beta2) / grad.shape[1])
                    cov_R.mul_(beta2).addmm_(grad.t(), grad, beta=1.0, alpha=(1.0 - beta2) / grad.shape[0])

                    # Periodically update the Eigenbasis (Q_L, Q_R)
                    if step % freq == 1 or freq == 1:
                        _, q_l = torch.linalg.eigh(cov_L.float())
                        _, q_r = torch.linalg.eigh(cov_R.float())
                        Q_L.copy_(q_l.to(dtype=p.dtype))
                        Q_R.copy_(q_r.to(dtype=p.dtype))

                    # Project gradient into eigenbasis: G_rot = Q_L^T * G * Q_R
                    g_rot = torch.mm(torch.mm(Q_L.t(), grad), Q_R)

                    # Update moments in the eigenbasis
                    exp_avg.mul_(beta1).add_(g_rot, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)

                    # Adaptive normalization in eigenbasis
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    step_size = lr / bias_correction1
                    update_rot = (exp_avg / denom).mul_(step_size)

                    # Project back to original parameter space: U = Q_L * update_rot * Q_R^T
                    update = torch.mm(torch.mm(Q_L, update_rot), Q_R.t())
                    p.add_(update, alpha=-1.0)

                else:
                    # 1D tensors, vectors, or oversized matrices: Standard AdamW fallback
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    step_size = lr / bias_correction1
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
