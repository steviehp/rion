"""
cycle45_index_drift_heavy_projection.py — Q1.2 follow-up: Heavier Projection Training

Cycle 44 found that linear/nonlinear projection layers (300 training steps)
consistently scored 0.03-0.05 LOWER on Recall@5 than the raw drifted baseline,
across all 9 (drift x scale) configs. Drift itself was negligible (<=0.0085).

Open question carried forward:
    Is projection underperformance a fundamental property of this drift regime,
    or just a 300-step training budget too small to fit a useful 768x768 map?

This cycle reruns the EXACT SAME sweep as Cycle 44 (same drift levels, same
database scales, same model, same seed) with ONE change:

    PROJ_STEPS: 300 -> 1500   (5x heavier projection training budget)

Everything else is identical to cycle44_index_drift_projection.py so the two
result sets are directly comparable.

Methodology:
    1. Load trained Rion-125M (best.pt)
    2. Build kNN databases at 3 scales using original model hidden states
       - Keys:   final-layer hidden state h_i  (shape: [768])
       - Values: next-token label y_i           (int)
    3. Simulate drift: fine-tune the model for N steps on a held-out probe set
    4. Train alignment layers on (drifted_h, original_h) pairs for 1500 steps:
       - Linear:     W in R^{768x768}  (affine map)
       - Nonlinear:  768->768->768 MLP  (GELU activation)
    5. Evaluate recall@k (k=1,5,10) at each scale for:
       - Baseline   (raw drifted hidden states, no correction)
       - Linear     (linear_proj(drifted_h) -> old database)
       - Nonlinear  (mlp_proj(drifted_h)    -> old database)
    6. Plot 3x3 grid: scale x method, bar chart of recall@k

Run:
    python cycles/cycle45_index_drift_heavy_projection.py

Results saved to:
    data/cycle45_index_drift_heavy_projection_results.json
    data/cycle45_index_drift_heavy_projection.png
"""

import os
import sys
import json
import time
from pathlib import Path

# ── GPU selection (must run before `import torch`) ────────────────────────────
# Pins by UUID so the Blackwell is always cuda:0 regardless of PyTorch ordering.

def _select_gpu(default: str = "blackwell"):
    import subprocess
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(f"[gpu-select] honoring preset CUDA_VISIBLE_DEVICES="
              f"{os.environ['CUDA_VISIBLE_DEVICES']}")
        return
    sel = None
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            sel = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            sel = a.split("=", 1)[1]
    if sel is None:
        sel = os.environ.get("RION_GPU", default)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True,
        )
    except Exception as e:
        print(f"[gpu-select] nvidia-smi unavailable ({e}); using PyTorch default")
        return
    gpus = [tuple(p.strip() for p in line.split(",", 2))
            for line in out.strip().splitlines() if line.strip()]
    chosen = None
    if sel.isdigit():
        chosen = next(((u, n) for idx, u, n in gpus if idx == sel), None)
    else:
        chosen = next(((u, n) for idx, u, n in gpus
                       if sel.lower() in n.lower() or sel == u), None)
    if chosen is None:
        print(f"[gpu-select] no GPU matched '{sel}'. Available:")
        for idx, u, n in gpus:
            print(f"    [{idx}] {n}  {u}")
        print("[gpu-select] falling back to PyTorch default")
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen[0]
    print(f"[gpu-select] pinned to {chosen[1]}  ({chosen[0]})")

_select_gpu()  # must run before torch import

# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.rion_transformer import RionTransformer, RionConfig

# ── Config ────────────────────────────────────────────────────────────────────

CHECKPOINT     = PROJECT_DIR / "checkpoints" / "rion-125m" / "best.pt"
TRAIN_TOKENS   = PROJECT_DIR / "data" / "tinystories" / "train_tokens.pt"
VAL_TOKENS     = PROJECT_DIR / "data" / "tinystories" / "val_tokens.pt"
RESULTS_JSON   = PROJECT_DIR / "data" / "cycle45_index_drift_heavy_projection_results.json"
RESULTS_PNG    = PROJECT_DIR / "data" / "cycle45_index_drift_heavy_projection.png"

DB_SCALES      = [10_000, 50_000, 200_000]   # number of (key, value) pairs per database
DRIFT_STEPS_SWEEP = [500, 2_000, 5_000]      # drift intensities to sweep over (same as Cycle 44)
PROJ_STEPS     = 1_500                        # 5x heavier than Cycle 44 (was 300)
EVAL_QUERIES   = 2_000                        # queries for recall evaluation
K_VALUES       = [1, 5, 10]                   # recall@k thresholds
CONTEXT_LEN    = 64                           # short context for speed
BATCH_SIZE     = 32
LR_DRIFT       = 3e-5
LR_PROJ        = 1e-3
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model():
    print(f"Loading model from {CHECKPOINT}...")
    ckpt = torch.load(str(CHECKPOINT), map_location=DEVICE, weights_only=False)
    cfg  = ckpt["config"]
    model = RionTransformer(cfg).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  Loaded. Step={ckpt.get('step','?')}, val_loss={ckpt.get('val_loss', float('nan')):.4f}")
    return model


def copy_model(model):
    """Deep copy a model (for drift without touching original)."""
    import copy
    return copy.deepcopy(model)


# ── Hidden state extraction ───────────────────────────────────────────────────

@torch.no_grad()
def extract_hidden_states(model, tokens: torch.Tensor, batch_size: int = BATCH_SIZE):
    """Run model on token sequences and return final-layer hidden states + labels.

    Returns:
        hiddens: np.ndarray [N, d_model]  — hidden state before lm_head
        labels:  np.ndarray [N]           — corresponding next-token ids
    """
    model.eval()
    all_h, all_y = [], []
    n = len(tokens) - CONTEXT_LEN - 1

    for start in range(0, n, batch_size * CONTEXT_LEN):
        batch_x, batch_y = [], []
        for i in range(start, min(start + batch_size * CONTEXT_LEN, n), CONTEXT_LEN):
            x = tokens[i : i + CONTEXT_LEN]
            y = tokens[i + CONTEXT_LEN]      # next token after the window
            if len(x) < CONTEXT_LEN:
                continue
            batch_x.append(x)
            batch_y.append(y)
        if not batch_x:
            continue

        xb = torch.stack(batch_x).to(DEVICE)           # [B, ctx]
        yb = torch.stack(batch_y).to(DEVICE)            # [B]

        # Single forward pass — hook captures final_norm output
        h = _get_final_hidden(model, xb)                # [B, ctx, d_model]
        h_last = h[:, -1, :].cpu().float().numpy()      # [B, d_model]
        y_np   = yb.cpu().numpy()

        all_h.append(h_last)
        all_y.append(y_np)

        if sum(len(a) for a in all_h) >= 250_000:
            break

    return np.concatenate(all_h), np.concatenate(all_y)


def _get_final_hidden(model, x: torch.Tensor) -> torch.Tensor:
    """Extract final RMSNorm hidden states via a forward hook."""
    captured = {}

    def hook(module, inp, out):
        captured["h"] = out

    handle = model.final_norm.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    handle.remove()
    return captured["h"]


# ── kNN Database ──────────────────────────────────────────────────────────────

def build_database(model, tokens: torch.Tensor, n_tokens: int):
    """Build a kNN database of (hidden_state, next_token) pairs."""
    print(f"  Building database ({n_tokens:,} entries)...")
    t0 = time.time()
    hiddens, labels = extract_hidden_states(model, tokens)
    # Subsample to exactly n_tokens
    idx = np.random.choice(len(hiddens), min(n_tokens, len(hiddens)), replace=False)
    keys   = hiddens[idx].astype("float32")
    values = labels[idx]
    # L2-normalize keys for cosine similarity via inner product
    norms = np.linalg.norm(keys, axis=1, keepdims=True) + 1e-8
    keys  = keys / norms
    print(f"  Done in {time.time()-t0:.1f}s  shape={keys.shape}")
    return keys, values


def knn_search(db_keys: np.ndarray, query_keys: np.ndarray, k: int = 10):
    """Brute-force cosine similarity search. Returns indices [N, k]."""
    # db_keys: [D, d_model], query_keys: [N, d_model] — both L2-normalized
    scores = query_keys @ db_keys.T          # [N, D]
    top_k_idx = np.argpartition(scores, -k, axis=1)[:, -k:]   # [N, k]
    return top_k_idx


def recall_at_k(db_values, query_hidden, query_labels, projection=None, k_values=K_VALUES):
    """Evaluate recall@k: is the true next-token among the k nearest retrieved labels?"""
    q = query_hidden.astype("float32")
    if projection is not None:
        with torch.no_grad():
            qt = torch.tensor(q, device=DEVICE)
            q  = projection(qt).cpu().numpy().astype("float32")
    # Normalize
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)

    results = {}
    for k in k_values:
        top_idx = knn_search(db_values[0], q, k=k)          # [N, k]  db_values = (keys, labels)
        retrieved = db_values[1][top_idx]                    # [N, k] token labels
        hits = np.any(retrieved == query_labels[:, None], axis=1)
        results[k] = float(hits.mean())
    return results


# ── Drift simulation ──────────────────────────────────────────────────────────

def simulate_drift(model, tokens: torch.Tensor, n_steps: int = 500):
    """Fine-tune the model for n_steps on held-out tokens to simulate drift."""
    print(f"  Simulating drift: {n_steps} gradient steps...")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR_DRIFT)
    offset = len(tokens) // 2    # use second half (different from database build)

    for step in range(n_steps):
        start = np.random.randint(offset, len(tokens) - CONTEXT_LEN - 1)
        x = tokens[start : start + CONTEXT_LEN].unsqueeze(0).to(DEVICE)
        y = tokens[start + 1 : start + CONTEXT_LEN + 1].unsqueeze(0).to(DEVICE)
        logits, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print(f"    drift step {step+1}/{n_steps}  loss={loss.item():.4f}")

    model.eval()
    return model


# ── Projection layers ─────────────────────────────────────────────────────────

class LinearProjection(nn.Module):
    def __init__(self, d: int = 768):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=True)

    def forward(self, x):
        return self.proj(x)


class NonlinearProjection(nn.Module):
    def __init__(self, d: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def forward(self, x):
        return self.net(x)


def train_projection(orig_model, drift_model, tokens: torch.Tensor,
                     proj: nn.Module, n_steps: int = PROJ_STEPS):
    """Train projection: minimize ||proj(drifted_h) - original_h||^2."""
    print(f"  Training {proj.__class__.__name__} projection ({n_steps} steps)...")
    proj = proj.to(DEVICE)
    opt  = torch.optim.Adam(proj.parameters(), lr=LR_PROJ)

    final_loss = None
    for step in range(n_steps):
        # Sample a batch of positions
        starts = np.random.randint(0, len(tokens) - CONTEXT_LEN - 1, size=BATCH_SIZE)
        xs = torch.stack([tokens[s : s + CONTEXT_LEN] for s in starts]).to(DEVICE)

        with torch.no_grad():
            orig_h  = _get_final_hidden(orig_model,  xs)[:, -1, :]   # [B, d_model]
            drift_h = _get_final_hidden(drift_model, xs)[:, -1, :]

        proj_h = proj(drift_h)
        loss   = F.mse_loss(proj_h, orig_h)
        opt.zero_grad()
        loss.backward()
        opt.step()
        final_loss = loss.item()

        if (step + 1) % 250 == 0:
            print(f"    proj step {step+1}/{n_steps}  mse={loss.item():.6f}")

    proj.eval()
    return proj, final_loss


# ── Main experiment ───────────────────────────────────────────────────────────

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 60)
    print("Cycle 45 — Heavier Projection Training (Q1.2 follow-up)")
    print(f"Drift steps: {DRIFT_STEPS_SWEEP}")
    print(f"Projection steps: {PROJ_STEPS}  (Cycle 44 used 300)")
    print("=" * 60)

    # Load data
    print("\nLoading tokens...")
    train_tokens = torch.load(str(TRAIN_TOKENS), weights_only=True)
    val_tokens   = torch.load(str(VAL_TOKENS),   weights_only=True)
    print(f"  Train: {len(train_tokens):,} tokens  |  Val: {len(val_tokens):,} tokens")

    # Load original model — built once, reused for all drift levels
    print("\nStep 1: Loading original model...")
    orig_model = load_model()
    d_model    = orig_model.config.d_model

    # Build databases at each scale — built once, reused for all drift levels
    print("\nStep 2: Building kNN databases (once, shared across drift levels)...")
    databases = {}
    for scale in DB_SCALES:
        print(f"\n  Scale {scale:,}:")
        databases[scale] = build_database(orig_model, train_tokens, scale)

    # Extract original eval hidden states + labels — fixed reference
    print("\nStep 3: Extracting eval query set from val tokens...")
    eval_h_orig, eval_labels = extract_hidden_states(orig_model, val_tokens)
    rng_idx = np.random.choice(len(eval_h_orig), min(EVAL_QUERIES, len(eval_h_orig)), replace=False)
    eval_h_orig  = eval_h_orig[rng_idx]
    eval_labels  = eval_labels[rng_idx]
    print(f"  Eval set: {len(eval_labels):,} queries")

    # ── Sweep over drift intensities ──────────────────────────────────────────
    # all_results[drift_steps][scale][method] = {k: recall}
    all_results = {}
    proj_losses = {}   # proj_losses[drift_steps] = {"linear": final_mse, "nonlinear": final_mse}

    for drift_steps in DRIFT_STEPS_SWEEP:
        print(f"\n{'='*60}")
        print(f"DRIFT LEVEL: {drift_steps} steps")
        print(f"{'='*60}")

        # Fresh copy of original model for this drift level
        drift_model = copy_model(orig_model)
        drift_model = simulate_drift(drift_model, train_tokens, drift_steps)

        # Drifted hidden states for eval queries
        print(f"\n  Extracting drifted hidden states...")
        eval_h_drift, _ = extract_hidden_states(drift_model, val_tokens)
        eval_h_drift = eval_h_drift[rng_idx]

        # Train projections for this drift level (heavier budget: PROJ_STEPS)
        print(f"\n  Training projections ({PROJ_STEPS} steps each)...")
        linear_proj, lin_loss       = train_projection(orig_model, drift_model, train_tokens,
                                                         LinearProjection(d_model))
        nonlinear_proj, nl_loss     = train_projection(orig_model, drift_model, train_tokens,
                                                         NonlinearProjection(d_model))
        proj_losses[drift_steps] = {"linear": lin_loss, "nonlinear": nl_loss}

        # Evaluate at each scale
        print(f"\n  Evaluating recall@k...")
        results = {}
        for scale in DB_SCALES:
            db = databases[scale]
            results[scale] = {}
            print(f"\n    Scale {scale:,}:")

            r_orig = recall_at_k(db, eval_h_orig,  eval_labels, projection=None)
            r_base = recall_at_k(db, eval_h_drift, eval_labels, projection=None)
            r_lin  = recall_at_k(db, eval_h_drift, eval_labels, projection=linear_proj)
            r_nl   = recall_at_k(db, eval_h_drift, eval_labels, projection=nonlinear_proj)

            results[scale]["original"]   = r_orig
            results[scale]["baseline"]   = r_base
            results[scale]["linear"]     = r_lin
            results[scale]["nonlinear"]  = r_nl

            print(f"      Original:   {r_orig}")
            print(f"      Baseline:   {r_base}")
            print(f"      Linear:     {r_lin}")
            print(f"      Nonlinear:  {r_nl}")

        all_results[drift_steps] = results

    # Save combined results
    serializable = {
        str(ds): {str(sc): v for sc, v in res.items()}
        for ds, res in all_results.items()
    }
    serializable["_proj_final_mse"] = {str(ds): v for ds, v in proj_losses.items()}
    serializable["_proj_steps"] = PROJ_STEPS
    RESULTS_JSON.parent.mkdir(exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved → {RESULTS_JSON}")

    # Plots
    _plot_bars(all_results)
    _plot_drift_sweep(all_results)
    print(f"Plots saved → {RESULTS_PNG.parent}/cycle45_*.png")

    # Summary table
    _print_summary(all_results, proj_losses)


# ── Plotting ──────────────────────────────────────────────────────────────────

METHODS = ["original", "baseline", "linear", "nonlinear"]
MLABELS = ["Original\n(no drift)", "Baseline\n(drifted)", "Linear\nProj", "Nonlinear\nProj"]
COLORS  = ["#4ade80", "#f87171", "#60a5fa", "#a78bfa"]
K_SHOW  = 5


def _plot_bars(all_results: dict):
    """One bar-chart panel per drift level (rows) × scale (cols), recall@5."""
    n_drift  = len(DRIFT_STEPS_SWEEP)
    n_scales = len(DB_SCALES)
    fig, axes = plt.subplots(n_drift, n_scales,
                             figsize=(5 * n_scales, 4 * n_drift), sharey=True)
    fig.suptitle(
        f"Cycle 45 — Recall@{K_SHOW}: Drift Level × Database Scale × Projection "
        f"(PROJ_STEPS={PROJ_STEPS})",
        fontsize=14, y=1.01
    )

    for row, drift_steps in enumerate(DRIFT_STEPS_SWEEP):
        for col, scale in enumerate(DB_SCALES):
            ax  = axes[row][col]
            res = all_results[drift_steps][scale]
            vals = [res[m].get(K_SHOW, 0) for m in METHODS]
            bars = ax.bar(MLABELS, vals, color=COLORS, edgecolor="white",
                          linewidth=0.7, width=0.55)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.006,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=8, fontweight="bold")
            ax.set_ylim(0, 1.0)
            ax.yaxis.grid(True, alpha=0.3)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(f"Drift={drift_steps} steps\nRecall@{K_SHOW}", fontsize=9)
            if row == 0:
                ax.set_title(f"Scale {scale:,}", fontsize=10)

    plt.tight_layout()
    out = str(RESULTS_PNG)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Bar chart → {out}")


def _plot_drift_sweep(all_results: dict):
    """Line plot: recall@5 vs drift steps for each method, one panel per scale."""
    fig, axes = plt.subplots(1, len(DB_SCALES), figsize=(6 * len(DB_SCALES), 5), sharey=True)
    fig.suptitle(
        f"Cycle 45 — Recall@{K_SHOW} vs Drift Intensity (PROJ_STEPS={PROJ_STEPS})\n"
        f"(database scale × projection type)",
        fontsize=13
    )
    drift_x = DRIFT_STEPS_SWEEP

    for ax, scale in zip(axes, DB_SCALES):
        for method, label, color in zip(METHODS, ["Original", "Baseline", "Linear", "Nonlinear"], COLORS):
            ys = [all_results[ds][scale][method].get(K_SHOW, 0) for ds in drift_x]
            ax.plot(drift_x, ys, marker="o", label=label, color=color,
                    linewidth=2, markersize=7)
        ax.set_title(f"Scale {scale:,}", fontsize=11)
        ax.set_xlabel("Drift steps (fine-tune)")
        if ax == axes[0]:
            ax.set_ylabel(f"Recall@{K_SHOW}")
        ax.set_xticks(drift_x)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out = str(RESULTS_PNG).replace(".png", "_drift_sweep.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Drift sweep line chart → {out}")


def _print_summary(all_results: dict, proj_losses: dict):
    print("\n" + "=" * 78)
    print(f"SUMMARY — Recall@5  (PROJ_STEPS={PROJ_STEPS}, Cycle 44 used 300)")
    print("=" * 78)
    hdr = f"{'Drift':>6} | {'Scale':>8} | {'Original':>9} | {'Baseline':>9} | {'Linear':>9} | {'Nonlinear':>9} | Verdict"
    print(hdr)
    print("-" * 78)
    for drift_steps in DRIFT_STEPS_SWEEP:
        for scale in DB_SCALES:
            r = all_results[drift_steps][scale]
            orig = r["original"][K_SHOW]
            base = r["baseline"][K_SHOW]
            lin  = r["linear"][K_SHOW]
            nl   = r["nonlinear"][K_SHOW]
            drift_deg  = orig - base
            best_proj  = max(lin, nl)
            proj_vs_base = best_proj - base
            verdict = ("projection helps" if proj_vs_base > 0.005
                       else "projection ~ baseline" if proj_vs_base > -0.005
                       else "projection hurts")
            print(f"{drift_steps:>6} | {scale:>8,} | {orig:>9.4f} | {base:>9.4f} | "
                  f"{lin:>9.4f} | {nl:>9.4f} | Δdrift={drift_deg:+.4f}  {verdict}")

    print("\nFinal projection MSE (lower = tighter fit):")
    for drift_steps in DRIFT_STEPS_SWEEP:
        pl = proj_losses[drift_steps]
        print(f"  drift={drift_steps:>5}  linear_mse={pl['linear']:.6f}  nonlinear_mse={pl['nonlinear']:.6f}")


if __name__ == "__main__":
    main()
