"""
prompt_lookup.py -- prompt-lookup decoding (futureplans.md Gem #12; apoorvumang/prompt-lookup-decoding).

RAG answers copy spans from the retrieved context ("Ferrari was founded in 1947 by Enzo Ferrari").
Instead of a draft model, take the last n generated tokens, find them earlier in prompt+output,
and propose the k tokens that followed as a draft. One forward pass over [pending] + draft scores
every draft position at once; accepted tokens cost no extra pass.

EXACT, not approximate. Acceptance is speculative sampling with a deterministic draft q = delta(t):
    accept t with probability p(t); on reject, sample from p with t removed (renormalised).
The emitted sequence has the same distribution as token-by-token sampling with the same
SamplerConfig (and is token-identical under greedy), because p is computed by the same
src.sampling pipeline, with the history extended by each accepted token.

Self-test:  python -m src.prompt_lookup
"""
import torch

from src.sampling import next_token_probs


def find_draft(seq, ngram_max=3, ngram_min=1, k=8):
    """Tokens that followed the most recent earlier occurrence of seq's last n-gram (longest n first)."""
    n = len(seq)
    for size in range(ngram_max, ngram_min - 1, -1):
        if n <= size:
            continue
        pat = seq[n - size:]
        for i in range(n - size - 1, -1, -1):
            if seq[i:i + size] == pat:
                cont = seq[i + size:i + size + k]
                if cont:
                    return cont
    return []


def _truncate(past, length):
    if getattr(past, "static", False):   # FastDecoder: stale entries are masked by position
        return past
    return [(k[:, :, :length], v[:, :, :length]) for k, v in past]


@torch.no_grad()
def pld_verify(model, pending, draft, past, pos, generated, cfg):
    """Score [pending] + draft in one pass and accept a prefix of the draft.

    pending:   (1, 1) token already emitted but not yet in the KV cache
    generated: emitted tokens so far (includes pending) -- the sampler's history
    Returns (accepted_tokens, new_pending (1, 1), past, pos).
    """
    dev = pending.device
    fed = torch.tensor([[int(pending.item())] + list(draft)], dtype=torch.long, device=dev)
    logits, _, past = model(fed, past_key_values=past, start_pos=pos, return_cache=True)
    hist = list(generated)
    for j, t in enumerate(draft):
        p = next_token_probs(logits[:, j, :], hist, cfg)
        if torch.rand(()).item() < p[0, t].item():
            hist.append(t)
            continue
        resid = p.clone()
        resid[0, t] = 0.0
        s = resid.sum()
        new = (torch.multinomial(resid / s, 1) if s > 0 else p.argmax(dim=-1, keepdim=True))
        keep = pos + 1 + j
        return list(draft[:j]), new, _truncate(past, keep), keep
    p = next_token_probs(logits[:, len(draft), :], hist, cfg)
    new = torch.multinomial(p, 1)
    return list(draft), new, past, pos + 1 + len(draft)


def _selftest():
    from src.sampling import SamplerConfig, sample_next
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        ok &= bool(cond)

    check("draft from most recent n-gram", find_draft([1, 2, 3, 9, 9, 1, 2, 3, 4, 5, 1, 2, 3], k=2) == [4, 5])
    check("falls back to shorter n-gram", find_draft([7, 8, 5, 6, 0, 5], ngram_max=3, k=1) == [6])
    check("no match -> empty", find_draft([1, 2, 3, 4]) == [])

    # Toy "model": next-token logits depend only on the previous token (a fixed bigram table),
    # with a fake KV cache whose length tracks the position. Lets us compare PLD against plain
    # decoding exactly (greedy) and in distribution (sampling).
    V = 6
    g = torch.Generator().manual_seed(0)
    table = torch.randn(V, V, generator=g) * 2

    class Toy:
        def __call__(self, x, past_key_values=None, start_pos=0, return_cache=True):
            L = start_pos + x.shape[1]
            past = [(torch.zeros(1, 1, L, 1), torch.zeros(1, 1, L, 1))]
            return table[x[0]].unsqueeze(0), None, past

    m = Toy()

    def plain(prompt, n, cfg):
        logits, _, past = m(torch.tensor([prompt]))
        pos, out = len(prompt), []
        nxt = sample_next(logits, out, cfg)
        while len(out) < n:
            out.append(int(nxt.item()))
            logits, _, past = m(nxt, past, pos); pos += 1
            nxt = sample_next(logits, out, cfg)
        return out

    def pld(prompt, n, cfg):
        logits, _, past = m(torch.tensor([prompt]))
        pos, out = len(prompt), []
        nxt = sample_next(logits, out, cfg)
        while len(out) < n:
            out.append(int(nxt.item()))
            draft = find_draft(prompt + out, k=4)[:n - len(out)]
            if draft:
                acc, nxt, past, pos = pld_verify(m, nxt, draft, past, pos, out, cfg)
                out.extend(acc)
                assert past[0][0].shape[2] == pos, "cache length must equal position"
            else:
                logits, _, past = m(nxt, past, pos); pos += 1
                nxt = sample_next(logits, out, cfg)
        return out[:n]

    prompt = [0, 1, 2, 3, 1, 2, 4, 5, 1, 2]
    greedy = SamplerConfig(temp=0, repetition_penalty=1.0, top_k=0)
    check("greedy PLD == greedy plain (token-identical)", pld(prompt, 30, greedy) == plain(prompt, 30, greedy))

    # distribution check on the 3rd emitted token (after drafts have been in play)
    cfg = SamplerConfig(temp=1.0, repetition_penalty=1.0, top_k=0)
    N = 4000
    cp, cq = torch.zeros(V), torch.zeros(V)
    for s in range(N):
        torch.manual_seed(s); cp[plain(prompt, 3, cfg)[2]] += 1
        torch.manual_seed(10_000 + s); cq[pld(prompt, 3, cfg)[2]] += 1
    tv = 0.5 * (cp / N - cq / N).abs().sum().item()
    check(f"sampled PLD matches plain in distribution (TV distance {tv:.3f} < 0.04)", tv < 0.04)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
