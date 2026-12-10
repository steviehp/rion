"""
sampling.py -- one next-token sampler shared by run_rag, the cycle76 eval decoder and
RionTransformer.generate (futureplans.md Gem #21: Min-p + DRY).

Order of operations (matches the pre-existing samplers exactly when min_p=0 and dry=0):
    ban EOS  ->  repetition penalty  ->  DRY  ->  / temp  ->  top-k  ->  min-p  ->  multinomial

min-p   keeps tokens whose probability is >= min_p * p(top token). Unlike top-k it adapts:
        a confident step keeps 1-2 tokens, an uncertain one keeps many. 0 disables.

DRY     "Don't Repeat Yourself" (p-e-w, 2024). If the last L generated tokens already occurred
        earlier followed by token t, emitting t would extend a verbatim repeat, so t's logit
        is reduced by  multiplier * base ** (L - allowed_length)  for L >= allowed_length.
        Applied over GENERATED tokens only, never the prompt: in RAG, copying a span from
        the retrieved context is the desired behaviour; looping on its own output is not.
        multiplier 0 disables.

Self-test:  python -m src.sampling
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SamplerConfig:
    temp: float = 0.3
    top_k: int = 40
    repetition_penalty: float = 1.15
    min_p: float = 0.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_max_match: int = 50


def dry_penalties(generated, allowed_length=2, max_match=50):
    """{token_id: match_length} for tokens that would extend a repeat of length >= allowed_length."""
    n = len(generated)
    if n < 2:
        return {}
    last = generated[-1]
    out = {}
    for i in range(n - 1):
        if generated[i] != last:
            continue
        L = 0
        while L < max_match and i - L >= 0 and generated[i - L] == generated[n - 1 - L]:
            L += 1
        if L >= allowed_length:
            tok = generated[i + 1]
            if L > out.get(tok, 0):
                out[tok] = L
    return out


def apply_dry(logits_row, generated, cfg: SamplerConfig):
    """In-place DRY penalty on a (1, V) logits row."""
    if cfg.dry_multiplier <= 0:
        return logits_row
    pens = dry_penalties(generated, cfg.dry_allowed_length, cfg.dry_max_match)
    if not pens:
        return logits_row
    toks = torch.tensor(list(pens.keys()), device=logits_row.device)
    amt = torch.tensor([cfg.dry_multiplier * cfg.dry_base ** (L - cfg.dry_allowed_length)
                        for L in pens.values()], device=logits_row.device, dtype=logits_row.dtype)
    logits_row[0, toks] -= amt
    return logits_row


def apply_min_p(logits_row, min_p: float):
    """Mask tokens with prob < min_p * max prob. Expects already temperature-scaled logits."""
    if min_p <= 0:
        return logits_row
    probs = F.softmax(logits_row, dim=-1)
    keep = probs >= min_p * probs.max(dim=-1, keepdim=True).values
    return logits_row.masked_fill(~keep, float("-inf"))


def next_token_probs(logits, generated, cfg: SamplerConfig, ban_ids=()):
    """The distribution sample_next draws from, as (1, V) probabilities (one-hot when greedy).
    Used by prompt-lookup decoding to accept/reject draft tokens without changing the output law."""
    lg = logits[:, -1, :] if logits.dim() == 3 else logits
    if ban_ids:
        lg = lg.clone()
        lg[0, list(ban_ids)] = float("-inf")
    if cfg.temp <= 0:
        if cfg.dry_multiplier > 0 and generated:
            lg = apply_dry(lg.clone(), generated, cfg)
        return F.one_hot(lg.argmax(dim=-1), lg.size(-1)).to(torch.float32)
    return F.softmax(_processed(lg, generated, cfg), dim=-1)


def _processed(lg, generated, cfg):
    """repetition penalty -> DRY -> /temp -> top-k -> min-p, in place on a (1, V) row."""
    if cfg.repetition_penalty != 1.0 and generated:
        # vectorized: no per-token .item() GPU sync, no Python loop (that tanked tok/s)
        idx = torch.tensor(list(set(generated)), device=lg.device)
        vals = lg[0, idx]
        lg[0, idx] = torch.where(vals > 0, vals / cfg.repetition_penalty, vals * cfg.repetition_penalty)
    lg = apply_dry(lg, generated, cfg)
    lg = lg / cfg.temp
    if cfg.top_k and cfg.top_k > 0:
        v, _ = torch.topk(lg, min(cfg.top_k, lg.size(-1)))
        lg[lg < v[:, [-1]]] = float("-inf")
    return apply_min_p(lg, cfg.min_p)


def sample_next(logits, generated, cfg: SamplerConfig, ban_ids=()):
    """logits: (1, T, V) or (1, V). Returns a (1, 1) LongTensor of the next token."""
    lg = logits[:, -1, :] if logits.dim() == 3 else logits
    if ban_ids:
        lg = lg.clone()
        lg[0, list(ban_ids)] = float("-inf")
    if cfg.temp <= 0:
        if cfg.dry_multiplier > 0 and generated:
            lg = apply_dry(lg.clone(), generated, cfg)
        return lg.argmax(dim=-1, keepdim=True)
    return torch.multinomial(F.softmax(_processed(lg, generated, cfg), dim=-1), num_samples=1)


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        ok &= bool(cond)

    # DRY: "A B C A B" -> next "C" would repeat "A B C" (match length 2) -> penalised
    p = dry_penalties([1, 2, 3, 1, 2])
    check("dry finds repeat A B -> C", p == {3: 2})
    check("dry ignores short (L=1) matches", dry_penalties([1, 5, 1]) == {})
    check("dry picks longest match per token", dry_penalties([7, 1, 2, 3, 9, 7, 1, 2, 3, 7, 1, 2])[3] == 3)
    check("dry empty on fresh text", dry_penalties([1, 2, 3, 4]) == {})

    V = 10
    cfg = SamplerConfig(temp=0, dry_multiplier=10.0)
    lg = torch.zeros(1, V); lg[0, 3] = 5.0; lg[0, 4] = 4.0
    check("greedy + dry steers off the loop token", sample_next(lg.clone(), [1, 2, 3, 1, 2], cfg).item() == 4)
    check("greedy without dry keeps loop token",
          sample_next(lg.clone(), [1, 2, 3, 1, 2], SamplerConfig(temp=0)).item() == 3)

    # min-p: p(top)=~0.9 -> min_p 0.2 must drop everything below 0.18
    lg = torch.tensor([[5.0, 2.0, 1.0, 0.0]])
    out = apply_min_p(lg.clone(), 0.2)
    check("min-p keeps top token", torch.isfinite(out[0, 0]).item())
    check("min-p drops low-prob tail", (~torch.isfinite(out[0, 1:])).all().item())
    check("min-p 0 is a no-op", torch.equal(apply_min_p(lg.clone(), 0.0), lg))

    # defaults must reproduce the old sampler bit-for-bit (same RNG draw)
    torch.manual_seed(0); lg = torch.randn(1, 1, 500)
    def old(logits, generated, temp=0.3, top_k=40, rp=1.15):
        logits = logits[:, -1, :]
        idx = torch.tensor(list(set(generated)))
        vals = logits[0, idx]
        logits[0, idx] = torch.where(vals > 0, vals / rp, vals * rp)
        logits = logits / temp
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = float("-inf")
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
    gen = [5, 9, 77, 9]
    a = []; b = []
    for s in range(20):
        torch.manual_seed(s); a.append(old(lg.clone(), gen).item())
        torch.manual_seed(s); b.append(sample_next(lg.clone(), gen, SamplerConfig()).item())
    check("defaults identical to legacy sampler (20 seeds)", a == b)

    ban = sample_next(torch.tensor([[9.0, 1.0, 0.0]]), [], SamplerConfig(temp=0), ban_ids=(0,))
    check("ban_ids blocks a token", ban.item() == 1)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
