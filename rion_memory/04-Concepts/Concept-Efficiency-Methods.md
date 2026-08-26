---
type: concept
description: What Unsloth, LoRA, QLoRA, BAdam, SOAP, quantization, layer streaming and MoE each actually change, and which ones apply to Rion.
domain: deep_learning, optimization, inference
confidence: 100
---

# Concept: Efficiency Methods

## Definition
The methods people reach for to make large models trainable or servable on small
hardware. They are usually listed as one bucket, which hides the thing that
matters: **what each one actually changes.**

| category | changes | examples |
|---|---|---|
| Execution | nothing — same math, fewer/faster memory trips | Unsloth kernels, FlashAttention, `torch.compile` |
| Memory-for-compute | nothing — recomputes instead of storing | gradient checkpointing |
| Approximation | the answer, slightly | LoRA, quantization |
| Optimization path | how you reach the weights | [[Concept-Muon-Optimizer]], SOAP, BAdam |
| Architecture | the model itself | GQA, MoE |

Only the last three can cost you accuracy. The first two are free in principle,
which is why they should be exhausted first.

## Execution — identical math

**Unsloth** rewrites the hot paths (RoPE, RMSNorm, MLP, cross-entropy) as fused
Triton kernels and hand-derives the backward passes rather than letting autograd
build the graph. Fusion means one kernel launch reading HBM once instead of four
kernels round-tripping through memory; since decode is memory-bandwidth-bound,
that is the whole win. Gradients are bit-comparable — this is **not** an
approximation. It only works on model classes it has kernels for, which is why
it cannot be applied to [[Rion]]'s custom `RionTransformer`.

**Gradient checkpointing** discards activations on the forward pass and
recomputes them during backward: ~33% more compute for a large drop in
activation memory. Measured in [[Rion]]'s block-depth cost model
`66 + 2*(66-i)` — the factor of 2 on the traversed blocks *is* the recompute.

## Approximation — a different answer, hopefully close

**LoRA** freezes `W` and learns `dW = BA` with inner rank `r << d`. Trainable
parameters fall from `d*k` to `r*(d+k)`. The bet is that adaptation updates are
intrinsically low-rank — usually true for style and format, less true for
teaching genuinely new capability, which is why grown layers need pretraining
rather than adapters.

**Quantization** (NF4/int4) stores weights in 4 bits and dequantizes in-register.
NF4 is quantile-based, spending codebook resolution where a normal distribution
actually has mass. It is the only lever that improves **both** axes at once: 4x
less VRAM *and* roughly 4x faster decode, because decode is bandwidth-bound and
there are literally fewer bytes to move.

## Optimization path — same model, different route

**BAdam** is block coordinate descent: one transformer block is trainable at a
time, so only it carries gradients and optimizer state. Memory goes from `18M`
to `2M + 16M/D`. For rion-4b that is **~51 GiB -> 8.6 GiB measured** — the
difference between training and not. Hidden cost discovered on this project:
backward only propagates to the deepest *trainable* parameter, so step time
depends on WHICH block is active (5.16 s at block 57, 12.05 s at block 5).

**SOAP** keeps gradient covariances `L = E[GG^T]` and `R = E[G^T G]`,
eigendecomposes them periodically, rotates the gradient into that basis where
coordinates are decorrelated, runs Adam there, and rotates back. Claims ~40%
fewer steps. Costs MORE memory than Adam, so on this project it was nested
inside BAdam. **The claimed win was never verified here** — measurement noise
swamped it.

## Architecture

**GQA** shares K/V across query heads, dividing the KV cache by exactly that
ratio. See the numbers below; this is the single biggest lever for long context.

**MoE** replaces one FFN with N experts plus a router picking top-k per token.
Parameters scale with N, FLOPs with k. This is the real mechanism for
"mega-big but fast" — it reduces bytes *touched* rather than moving bytes faster.

**Layer streaming** (AirLLM-style) is not architecture, just placement: weights
live on disk or host RAM and are pulled in per layer. Ceiling is
`tok/s <= bandwidth / model_bytes` at batch=1. It amortises across a batch,
which is why it suits offline bulk work and fails for interactive chat.

## Measured on this machine (2026-08-26)

Memory hierarchy: SSD->RAM **3.5 GiB/s**, RAM->VRAM pinned **26.8 GiB/s**
(pageable only 10.9), VRAM->VRAM **547 GiB/s**. So VRAM is **156x** the SSD and
**20x** PCIe. 27B int4 is 12.6 GiB and fits a 16 GiB card outright at ~43 tok/s,
versus 0.28 tok/s streamed — a big model here needs quantisation, not offloading.

KV cache for rion-4b (66 layers, bf16) is **528 KiB per context token**, and
overtakes the weights at ~12,800 tokens. The cause is that rion uses full MHA:

| scheme | KV heads | per token | @32k ctx | @128k ctx |
|---|---|---|---|---|
| MHA (rion today) | 32 | 528K | 16.5G | 66.0G |
| GQA 8:1 | 8 | 132K | 4.1G | 16.5G |
| GQA 4:1 | 4 | 66K | 2.1G | 8.2G |
| MQA | 1 | 16K | 0.5G | 2.1G |

**Long context is a GQA question before it is a `context_length` question.**

## Where Rion actually stands
Using BAdam (enabling) and gradient checkpointing (enabling); SOAP vendored but
unproven; quantization unexplored; streaming measured and rejected.

**Execution** is the least-exploited category, but the headroom is smaller than
it first appeared. Isolated decode measures **34-50 tok/s against an ~85 tok/s
bandwidth ceiling (40-59%)**, so roughly 2x remains -- not the 20x implied by an
earlier "4.2 tok/s" figure, which was an artifact of timing a ONE-token answer
and therefore measuring prefill, not decode.

Turn cost splits as **prefill 5-11% / decode 89-95%** (291-token prompt, 12-40
token answer). Two consequences:
- Compressing the INPUT is capped at ~11% and realistically buys ~3%. Shorter
  prompts, symbolic encodings and prompt compression all optimise the small half.
- Compressing the OUTPUT scales the large half directly. Fewer tokens to say the
  same thing means proportionally fewer decode steps, which is why **vocabulary
  size is a throughput parameter**, not just a tokenizer detail. Rion's 32k vocab
  against Qwen's 248k is the relevant gap; the cost is a larger embedding/softmax.

## Related
- [[Concept-Muon-Optimizer]]
- [[Rion]]
- [[Rion-Architecture]]
