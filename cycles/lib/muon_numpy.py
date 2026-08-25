"""muon_numpy.py -- Muon optimizer core in pure NumPy (Keller Jordan, 2024).

Muon = orthogonalize the (Nesterov) momentum of 2D weight MATRICES via a Newton-Schulz
iteration, then step. Embeddings, the (tied) head, and norm/bias params use AdamW instead.
This module gives the reusable pieces; cycles/lib/nano_rion.py is the test harness.

Verified on a gradient-checked mini-RION (RMSNorm/RoPE/SwiGLU/tied head): Muon+cosine beats
AdamW+cosine 5/5 seeds, +0.83%, with a tiny gap-std (held-out seeds win too). See
docs/logs/META_LR_RESEARCH_LOG.md. NOTE: this toy understates Muon — at real scale the
published gains are larger. Decisive test = real RionTransformer on the 5070 Ti.
"""
import numpy as np


def newton_schulz5(G, steps=5, eps=1e-7):
    """Approximate the orthogonal factor (matrix sign / UV^T) of G via quintic NS iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (np.linalg.norm(G) + eps)
    transpose = G.shape[0] > G.shape[1]
    if transpose:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if transpose else X


def muon_update(P, grad, buf, lr, momentum=0.95):
    """In-place-style Muon step for a 2D matrix param. Returns the new momentum buffer.

        buf <- momentum*buf + grad
        g   <- grad + momentum*buf           (Nesterov)
        O   <- newton_schulz5(g)             (orthogonalized direction)
        P   <- P - lr * sqrt(max(1, rows/cols)) * O
    Use AdamW for non-matrix params (embeddings, tied head, norms, biases).
    """
    buf = momentum * buf + grad
    g = grad + momentum * buf
    O = newton_schulz5(g)
    scale = max(1.0, P.shape[0] / P.shape[1]) ** 0.5
    P -= lr * scale * O
    return buf


def is_matrix_param(name, param):
    """Muon applies to 2D hidden weight matrices only — NOT embeddings/head/norms/biases.
    Adjust the name rules to your model's parameter naming."""
    return param.ndim == 2 and name not in ("tok", "tok_emb", "lm_head") and "norm" not in name and "wn" not in name
