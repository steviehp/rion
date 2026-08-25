---
type: reference
source: docs/math/Model_Rion.md
---

# Model: [[Rion]] (The Mathematical Foundations)

This document preserves the core hypotheses, mathematical blueprints, and optimization critiques of the [[Rion]] architecture. While the serving stack focuses on edge efficiency, this math represents the theoretical research engine built to optimize parameter allocation between parametric reasoning and non-parametric memory.

> **Revision 2026-06-10**: §3A's gate projection is now defined precisely (with a
> momentum-leakage caveat), §3C's Lagrangian gains its dual update and a
> stop-gradient, a **retrieval-alignment conflict** in §3C is flagged and
> resolved, and §4's Fisher term is corrected (the empirical-gradient form
> vanishes at minima, defeating its own purpose).

---

## 1. The Gated Parametric Hypothesis (Equation 3)

The central thesis of [[Rion]] is that factual memorization and reasoning logic should be separated. If a model tries to memorize facts that already exist in its external database, it wastes parameter capacity.

To enforce this, we introduce **Memory-Gated Gradient Discounting** during pre-training:

$$\lambda_i = 0.85 \cdot \exp\left(-\frac{d_{\min, i}^2}{\sigma^2}\right) \cdot \frac{H(P_{\theta})_i}{\ln V}$$

Where:
* $d_{\min, i}$ is the minimum distance from the model's hidden representation at token $i$ to the database keys:
  $$d_{\min, i} = \min_j \|H_i - H_{\text{train}, j}\|_2$$
* $H(P_{\theta})_i$ is the Shannon entropy of the model's vocabulary prediction distribution:
  $$H(P_{\theta})_i = -\sum_v p_{i, v} \ln(p_{i, v} + \epsilon)$$
* $\lambda_i \in [0, 0.85]$ is the gating coefficient. The backpropagated error is discounted:
  $$\delta_{\text{gated}} = \delta \cdot (1 - \lambda_i)$$

The gate fires hardest on tokens that are **close to the database** (small $d_{\min}$) and **uncertain under the model** (high entropy) — exactly the steps where the cross-entropy gradient is largest and capacity would otherwise be spent memorizing a retrievable fact. (See model_math.md §2 for the corrected direction rationale and the Cycle 51 curve-shape result.)

**Dual mechanism (Cycle 54)**: at realistic low fact-repetition the anti-memorization effect becomes moot (ungated leakage falls to chance by ~2 presentations/fact), but gating retains a ~0.1-nat core-quality benefit by filtering the large, unlearnable gradients that fact tokens emit — Eq. 3 acts as a token-quality filter, not just a memorization barrier.

---

## 2. Parameter Elasticity & The [[Concept-Breathe-Cycle|Breathe Cycle]]

[[Rion]] assumes that optimization in non-convex landscapes requires a high-dimensional footprint to escape local minima ($C_{\text{learn}}$), but the resulting circuits can be stored in a compressed footprint ($C_{\text{store}}$).

We formulate this via **Taylor Importance** pruning:

$$I_j = \sum_{\text{seq}} \left| a_j \cdot \frac{\partial L}{\partial a_j} \right|$$

Where $a_j$ is the activation of neuron $j$. During the **[[Concept-Breathe-Cycle|Breathe Cycle]]**, we apply structured pruning:

$$a'_j = a_j \cdot \text{mask}_j \quad (\text{mask}_j \in \{0, 1\})$$

Followed by weight rewinding along the learning trajectory to a sweet-spot coordinate $t_0$ (plus scaled Gaussian noise, per Cycle 40):

$$W_{j} \leftarrow W_{j}^{(t=t_0)} + \alpha \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, \text{std}(W^{(t_0)}))$$

This allows the model to regrow and adapt its capacity dynamically along the path of lowest optimization resistance.

---

## 3. Optimization Critiques & Mathematical Refinements

### A. The Adaptive Optimizer Barrier (Adam/AdamW Compatibility)
Adam keeps running first ($m_t$) and second ($v_t$) moment buffers to normalize step sizes:

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

If we discount raw gradients ($\delta_{\text{gated}} = \delta(1-\lambda_i)$), $v_t$ adapts to the lower variance and the $\sqrt{v_t}$ denominator rescales the step back up — neutralizing the gate.

**Empirical resolution (Cycle 53, 2026-06-10)** — tested on a structure+facts task with exact per-sample gradients; suppression retained vs. ungated baseline (chance-adjusted):

| Config | 800 steps | 2,400 steps | Verdict |
| :--- | :--- | :--- | :--- |
| Naive grad-gating + Adam | 81% | 41%, still falling | Neutralized *slowly* — erosion on the $v_t$ timescale ($\sim 1/(1-\beta_2)$ steps), not instantly as the scalar analysis implied |
| Parameter-level LR-gating + Adam | **9%** | — | **Fails immediately by dilution**: $\Lambda_p$ is averaged down by structure-token gradient mass, and scale-only suppression does not redirect the update direction |
| Strict (gated grads in moments **and** update-side gate) + Adam | 87% | 61% | Best Adam-compatible variant |
| Decoupled ($m_t$ gated, $v_t$ ungated) + Adam | — | 59% | No better than strict — $v_t$ adaptation is not the only leak |
| Naive + SGD (control) | 89% | 84% | Confirms the optimizer interaction is real |

Three corrected conclusions:

1. **Granularity beats placement.** What matters most is suppressing the gradient *direction* per token (which Adam's per-parameter scale normalization cannot undo in mixed batches), not where in the optimizer the gate is applied. Parameter-level LR-gating alone — previously presented here as "the fix" — is the worst option tested.
2. **The recommended implementation** is the *strict* combination: per-token discounting of the gradients entering $m_t, v_t$, **plus** the parameter-wise $(1-\Lambda_t)$ factor on the update, with
$$\Lambda_{t,p} = \frac{\sum_i \lambda_i \, |g_{i,p}|}{\sum_i |g_{i,p}| + \epsilon}$$
(row-exact for embedding/LM-head parameters; batch-mean approximation acceptable for the shared body).
3. **The $\alpha_{\text{gate}} = 0.85$ ceiling is itself a long-horizon leak.** Unlearned facts keep producing full-magnitude gradients indefinitely, so the intentional 15% residual compounds — even the SGD control leaks slowly (0.11 → 0.20). At pretrain scale this is mitigated naturally by low data repetition (the toy task re-presents the same 300 facts thousands of times — worst case), but if stronger suppression is ever needed, raise $\alpha$ toward 1.0 on high-confidence matches rather than re-engineering the optimizer.

Artifacts: `cycles/cycle53_adam_gating_interaction.py`, `data/cycle53_adam_gating_results.json`, `data/cycle53_adam_gating.png`.

### B. Representation Drift (CosAlign vs. L2)
Hidden states rotate and stretch during training, making absolute $L_2$ distances unstable across epochs.

#### The Fix: Cosine Alignment
$$d_{\cos, i} = 1 - \max_j \left( \frac{H_i \cdot H_{\text{train}, j}}{\|H_i\|_2 \|H_{\text{train}, j}\|_2} \right)$$

This bounds $d_{\cos, i} \in [0, 2]$ and is invariant to uniform scaling. **Recalibration requirement (new)**: $\sigma^2$ in Equation 3 was fitted to $L_2$ distances; switching metrics requires re-fitting $\sigma^2$ to the cosine-distance distribution of true matches (see model_math.md §2). Empirically (Cycle 44), drift at 125M scale under ≤5k fine-tuning steps is negligible anyway — re-measure at 500M before paying for alignment machinery.

### C. Gated Loss Function (Constrained Lagrangian Formulation)
Rather than altering gradients ad-hoc, formulate the capacity constraint directly. With $k_i^* = \arg\max_j \cos(H_i, H_{\text{train},j})$ the retrieved key for token $i$:

$$\min_{\theta} L(\theta) \quad \text{s.t.} \quad C(\theta) := \sum_{i} \text{sg}[\lambda_i] \cdot \cos(H_i, k_i^*) \le \epsilon$$

where $\text{sg}[\cdot]$ is stop-gradient — the gate weights the constraint but is not itself optimized through (otherwise the model can satisfy the constraint by *raising its own entropy*, a degenerate solution). The Lagrangian with **dual ascent** (corrected — the multiplier update was missing):

$$\mathcal{L}(\theta, \beta) = L(\theta) + \beta \left( C(\theta) - \epsilon \right), \qquad \beta \leftarrow \max\!\big(0,\; \beta + \rho\,(C(\theta) - \epsilon)\big)$$

$\beta \ge 0$ enforced by projection; $\rho$ is the dual step size.

> **⚠ Retrieval-alignment conflict (new, important)**: as written, this penalty pushes $H_i$ *away* from the database keys — but $H_i$ is also the **query vector** used for retrieval at inference time. Minimizing $\cos(H_i, k_i^*)$ directly degrades Recall@k and would undo what Cycle 44 verified. Two consistent resolutions:
> 1. **Penalize the head, not the query**: constrain the alignment between the *LM-head readout direction* for the factual target and $H_i$ (i.e., suppress $W_{\text{head}}[y_i] \cdot H_i$ for database-covered targets), leaving the retrieval geometry intact.
> 2. **Subspace split**: learn a projection $Q$ used only for retrieval queries; apply the repulsion penalty in the orthogonal complement of $\text{span}(Q)$.
>
> Until one of these is implemented, prefer the §3A LR-gating path — it suppresses *learning* without reshaping the representation space retrieval depends on.

---

## 4. Parameter Usefulness (Orthogonal Sensitivity)

To decide which neurons to retain, first-order Taylor importance alone is insufficient: it treats redundant, co-adapted copycat neurons as independently important. We define utility as a joint function of **Sensitivity**, **Uniqueness**, and **Curvature**:

$$U_j^* = \text{Sensitivity}_j \cdot \text{Uniqueness}_j \cdot \text{Curvature}_j$$

### A. Sensitivity (corrected — gradient restored)
The previous formulation reduced sensitivity to activation magnitude $\sum |a_j|$, which conflates "fires a lot" with "matters". Keep the Taylor form:

$$\text{Sensitivity}_j = \sum_{\text{seq}} \left| a_j \cdot \frac{\partial L}{\partial a_j} \right|$$

### B. Uniqueness (Redundancy Correction)
$$O_j = 1 - \max_{k \neq j} \cos(a_j, a_k)$$

> **⚠ Pair-deletion bug (new, important)**: a perfectly redundant *pair* gives **both** neurons $O \approx 0$ — naive bottom-$k$ pruning deletes both copies and destroys the circuit entirely. Uniqueness must be applied **greedily**: prune the single lowest-$U^*$ neuron, recompute $O$ for its correlates (cheap — only neurons whose max-similarity partner was pruned change), repeat. The survivor of a redundant pair recovers $O \to 1$ after its twin is removed.

### C. Curvature (Fisher Information — corrected)
The motivation was that first-order signals vanish at minima ($\partial L/\partial a_j \to 0$). But the previous formula,

$$F_j = \frac{1}{M} \sum_{m} \left( \frac{\partial L}{\partial a_{j,m}} \right)^2,$$

is the **empirical** Fisher — the square of the *same vanishing gradient*, so it also goes to zero at the minimum and fails for exactly the reason the section identifies. The corrected estimator samples labels from the **model's own predictive distribution**, which stays positive at convergence:

$$F_j = \frac{1}{M} \sum_{m=1}^{M} \mathbb{E}_{\hat{y} \sim p_\theta(\cdot \mid x_m)} \left[ \left( \frac{\partial \log p_\theta(\hat{y} \mid x_m)}{\partial a_{j,m}} \right)^2 \right]$$

(One Monte-Carlo sample $\hat{y}$ per position is sufficient in practice.)

### D. The Unified Formulation (corrected)
The three factors have incomparable scales, and a raw product lets any one factor zero out the metric. **Rank-normalize** each factor to $[0,1]$ across the layer ($\text{rk}[\cdot]$), then combine geometrically:

$$U_j^* = \Big( \text{rk}[\text{Sensitivity}_j] \cdot \text{rk}[O_j] \cdot \text{rk}[F_j] \Big)^{1/3}$$

applied under the greedy elimination loop from §4B. Neurons with the lowest $U_j^*$ are pruned first, ensuring $C_{\text{store}}$ is occupied by unique, high-curvature, non-redundant pathways — without the pair-deletion failure mode.
