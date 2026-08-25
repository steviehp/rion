---
type: reference
source: docs/math/model_math.md
---

# [[Rion]] Model Math: Hyperparameter Values & Architectural Rationale

This document houses the exact equations, hyperparameter values, and logical justifications behind [[Rion]]'s parametric models and vector memory subsystems.

> **Revision 2026-06-10**: parameter counts recomputed exactly (the 1B profile was
> previously misstated as 1.04B; it is **1.30B** with tied embeddings), the 500M
> profile added, and the Equation 3 entropy rationale corrected to match the
> implemented formula (it previously described the opposite direction).

---

## 1. Parametric Model Profiles (125M / 350M / 500M / 1B)

| Configuration Parameter | [[Rion]]-125M (Phase 1) | [[Rion]]-350M (Phase 2) | [[Rion]]-500M (v2 target) | [[Rion]]-1B (Phase 3) |
| :--- | :--- | :--- | :--- | :--- |
| **Body (blocks only)** | 113.26M | 308.33M | 475.85M | 1.233B |
| **Total (tied emb + final norm)** | **137.84M** | **341.10M** | **516.81M** | **1.299B** |
| **Number of Layers ($L$)** | 12 | 24 | 24 | 24 |
| **Attention Heads ($H$)** | 12 | 16 | 20 | 16 |
| **Hidden Dimension ($d_{\text{model}}$)** | 768 | 1024 | 1280 | 2048 |
| **FFN Dimension ($d_{\text{ff}}$)** | 3072 | 2816 | 3456 | 5632 |
| **Vocabulary Size ($V$)** | 32,000 | 32,000 | 32,000 | 32,000 |
| **Max Sequence Length ($T$)** | 1024 | 1024 | 1024 | 1024 |

### Mathematical Breakdown of Parameters
For a decoder-only transformer with weight-tied token embeddings and projection head (no biases):

1. **Embedding Layer** (shared with the LM head via weight tying — counted once):
   $$P_{\text{emb}} = V \cdot d_{\text{model}}$$
   *125M*: $32{,}000 \times 768 = 24{,}576{,}000$.
2. **Attention (per block)** — Q, K, V, and output projections:
   $$P_{\text{attn}} = 4 \cdot d_{\text{model}}^2$$
   *125M*: $4 \times 768^2 = 2{,}359{,}296$.
3. **[[Concept-SwiGLU|SwiGLU]] FFN (per block)** — $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$:
   $$P_{\text{FFN}} = 3 \cdot d_{\text{model}} \cdot d_{\text{ff}}$$
   *125M*: $3 \times 768 \times 3072 = 7{,}077{,}888$.
4. **RMSNorm (per block, two of them)**:
   $$P_{\text{norm}} = 2 \cdot d_{\text{model}}$$

**Per-block and totals** ($P_{\text{total}} = L \cdot P_{\text{block}} + P_{\text{emb}} + d_{\text{model}}$, the trailing term being the final RMSNorm):

| Profile | $P_{\text{block}}$ | Body ($L \cdot P_{\text{block}}$) | Total (tied) |
| :--- | :--- | :--- | :--- |
| 125M | 9,438,720 | 113,264,640 | **137,841,408** |
| 350M | 12,847,104 | 308,330,496 | **341,099,520** |
| 500M | 19,827,200 | 475,852,800 | **516,814,080** |
| 1B | 51,384,320 | 1,233,223,680 | **1,298,761,728** |

> Note: "350M" and "1B" are profile *names*, not exact counts. If a true 1.0B
> target matters, reduce to $L=20$ ($\approx 1.09$B) or $d_{\text{ff}}=4096$
> ($\approx 1.07$B).

---

## 2. Gated Discounting Constants (Equation 3 Values)

$$\lambda_i = \alpha_{\text{gate}} \cdot \exp\left(-\frac{d_{\min, i}^2}{\sigma_{\text{dist}}^2}\right) \cdot \frac{H(P_{\theta})_i}{\ln V}$$

### Calibrated Values & Rationale:
* **Gating Coefficient Limit ($\alpha_{\text{gate}} = 0.85$)**:
  * *Rationale*: maximum discount ceiling of $85\%$ rather than $100\%$, so even fully-covered tokens receive a residual $15\%$ gradient to keep representations from freezing or drifting out of path-dependent optimization basins.
* **Distance Scale ($\sigma_{\text{dist}}^2 = 0.6$)**:
  * *Rationale*: controls proximity sensitivity. With cosine distance $d_{\cos} = 1 - \text{sim}$: a strong database match ($\text{sim} = 0.9$, $d = 0.1$) keeps $98\%$ of the proximity gate; $\text{sim} = 0.8$ keeps $94\%$; an orthogonal state ($d = 1.0$) collapses it to $19\%$.
  * **Calibration caveat (corrected)**: $\sigma^2$ is *metric-dependent*. Cycle 21 calibrated $0.6$ against raw $L_2$ distances; if the metric is switched to cosine distance (Model_Rion.md §3B), $\sigma^2$ must be re-fit to the empirical distance distribution of true matches — do not carry the constant across metrics.
* **Entropy factor ($H(P_\theta)_i / \ln V$, with $\ln(32{,}000) \approx 10.37$)**:
  * Normalizes Shannon entropy to $[0, 1]$.
  * **Direction (corrected)**: as implemented, $\lambda_i$ is *proportional* to entropy — the gate fires hardest on tokens the model is **uncertain** about that the database already covers. This is the correct direction: the cross-entropy gradient magnitude is largest exactly on uncertain tokens, so these are the steps where the core would otherwise spend the most capacity memorizing the fact. Confident tokens contribute little gradient and need no gating. (The previous rationale text described the opposite — gating on *low* entropy — which contradicts both the formula and the implementation in `cycle21_ideal_model.py`.)
* **Curve shape (new, from Cycle 51)**: the toy-scale sweep found the smooth quadratic $1-w^2$ profile was *never optimal at any capacity*: hard-threshold gating won at small width (best fact firewall, leakage 0.04–0.07) while smooth linear won at large width under noisy retrieval confidence. Treat the curve exponent as a **capacity-dependent hyperparameter**, not a fixed design choice. Confirm at 125M+ with real kNN confidences.

---

## 3. Dynamic Lifecycle Thresholds ([[Concept-Breathe-Cycle|Breathe Cycle]] Constants)

* **Pruning trigger ($\tau_{\text{prune}}$)**:
  * *Trigger*: $\Delta L_{\text{val}} < 0.05$ nats over 200 steps (i.e. improvement rate below $2.5\times10^{-4}$ nats/step).
  * *Rationale*: plateau in validation loss indicates redundant FFN channels; triggers a structured FFN reduction of $50\%$.
* **Regrowth trigger ($\tau_{\text{grow}}$)**:
  * *Trigger*: $\text{Var}(L_{\text{val}}) \le 0.005$ over 300 steps.
  * *Rationale*: the pruned model has converged to its lower-capacity limit; FFN dimensions are restored to $75\%$ of the original wide state.
  * *Cross-ref*: per Cycle 40, regrown coordinates should be **rewound + noised** ($\alpha \in \{0.01, 0.2\}$ both beat pure rewinding and pure random regrowth).
* **Rewinding coordinate ($t_0$)**:
  * *Empirical record (Cycle 36, toy scale)*: $t_0 = 300$ steps $\approx 25\%$ of pre-pruning history.
  * **Reconciliation note (2026-06-10)**: the rewinding literature (linear mode connectivity) and our Q2.3 analysis place the viable band at **0.1–7% of training, tracking the LR warmup boundary** — the toy-scale 25% figure is an outlier, plausibly because toy runs are short enough that warmup occupies a large fraction of total steps. For the 500M run, checkpoints are saved at 0.5×/1×/2× warmup (steps 1k/2k/4k = 1–4%) to settle this directly (see RESEARCH_QUESTIONS.md Q2.3).
