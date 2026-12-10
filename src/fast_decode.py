"""
fast_decode.py -- gpt-fast-style decoding for RionTransformer (futureplans.md Gem #22;
pytorch-labs/gpt-fast).

The eager decode path grows its KV cache with torch.cat every token and launches ~10 small kernels
per layer per token from Python, so at batch 1 the GPU mostly waits on the CPU. FastDecoder:
  * preallocates one static KV buffer per layer (context_length long) and writes new keys/values
    in place with index_copy_;
  * masks attention by position instead of slicing, so every single-token step inside a length
    bucket has identical shapes -- which lets the step be captured once per bucket (256 tokens) as a
    CUDA graph and replayed (one launch per token instead of hundreds). Attention only spans the
    current bucket, not the whole context: attending over all 1,024 slots made it slower than eager
    on a busy GPU (Cycle 93);
  * makes rollback free: prompt-lookup decoding's rejected drafts stay in the buffer but sit past
    the current position, so the mask hides them -- `_truncate` becomes a no-op.

It is a drop-in for the model at decode call sites:
    logits, _, past = fast(x, past_key_values=past, start_pos=pos, return_cache=True)
`past` is an opaque handle (the buffers live inside FastDecoder); everything else
(.config, .generate, .eval, ...) is forwarded to the wrapped model.

Not bit-identical to eager: masked full-length attention sums in a different order than
attention over the exact prefix (logit diffs ~1e-5 fp32). Greedy agreement is measured in Cycle 93.

Self-test:  python -m src.fast_decode
"""
import torch
import torch.nn.functional as F

from src.rion_transformer import apply_rope


class StaticKV:
    """Opaque `past_key_values` handle; the real buffers live in the owning FastDecoder."""
    static = True

    def __init__(self, owner):
        self.owner = owner


class FastDecoder:
    def __init__(self, model, max_len=None, use_graph=True, bucket=256):
        self.m = model
        cfg = model.config
        self.L = max_len or cfg.context_length
        p = next(model.parameters())
        dev, dt = p.device, p.dtype
        H, hd = cfg.n_heads, cfg.d_model // cfg.n_heads
        n = len(model.blocks)
        self.k = [torch.zeros(1, H, self.L, hd, device=dev, dtype=dt) for _ in range(n)]
        self.v = [torch.zeros(1, H, self.L, hd, device=dev, dtype=dt) for _ in range(n)]
        self.handle = StaticKV(self)
        self._ar = torch.arange(self.L, device=dev)
        self.use_graph = use_graph and dev.type == "cuda"
        self.bucket = bucket
        self.graphs = {}                  # bucket length -> (CUDAGraph, static logits)
        self.pool = None                  # one memory pool shared by every bucket's graph
        self.g_tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.g_pos = torch.zeros(1, dtype=torch.long, device=dev)

    def __getattr__(self, name):          # only called for attributes FastDecoder lacks
        return getattr(self.__dict__["m"], name)

    @torch.no_grad()
    def _forward(self, idx, positions, span):
        """idx (1, T) at absolute `positions` (T,) -> logits (1, T, V); writes K/V in place.
        Attention covers cache slots [0, span); span must exceed every position."""
        m = self.m
        T = idx.shape[1]
        x = m.tok_emb(idx)
        freqs = m.rope_freqs.index_select(0, positions)                   # (T, hd/2) complex
        mask = (self._ar[:span].unsqueeze(0) <= positions.unsqueeze(1))[None, None]   # (1,1,T,span)
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            q, k, v = a.qkv(blk.attn_norm(x)).split(a.d_model, dim=-1)
            q = q.view(1, T, a.n_heads, a.head_dim).transpose(1, 2)
            k = k.view(1, T, a.n_heads, a.head_dim).transpose(1, 2)
            v = v.view(1, T, a.n_heads, a.head_dim).transpose(1, 2)
            q = apply_rope(q, freqs, start_pos=0)
            k = apply_rope(k, freqs, start_pos=0)
            self.k[i].index_copy_(2, positions, k)
            self.v[i].index_copy_(2, positions, v)
            y = F.scaled_dot_product_attention(q, self.k[i][:, :, :span], self.v[i][:, :, :span],
                                               attn_mask=mask)
            x = x + a.out_proj(y.transpose(1, 2).reshape(1, T, a.d_model))
            x = x + blk.ffn(blk.ffn_norm(x))
        return m.lm_head(m.final_norm(x))

    @torch.no_grad()
    def _step_graph(self, idx, pos):
        self.g_tok.copy_(idx)
        self.g_pos.fill_(pos)
        span = min(self.L, (pos // self.bucket + 1) * self.bucket)
        if span not in self.graphs:
            # Warm up on a side stream (cuBLAS/SDPA workspaces), then capture. The warm-up writes
            # the REAL token's K/V at the REAL position, so it is a correct step, not garbage.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._forward(self.g_tok, self.g_pos, span)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(g, pool=self.pool):
                out = self._forward(self.g_tok, self.g_pos, span)
            self.graphs[span] = (g, out)
        g, out = self.graphs[span]
        g.replay()
        return out.clone()

    def __call__(self, idx, targets=None, past_key_values=None, start_pos=0,
                 return_cache=False, **_):
        assert targets is None, "FastDecoder is inference-only"
        assert idx.shape[0] == 1, "FastDecoder is batch-1"
        T = idx.shape[1]
        assert start_pos + T <= self.L, f"{start_pos + T} > static cache length {self.L}"
        if T == 1 and self.use_graph and past_key_values is not None:
            logits = self._step_graph(idx, start_pos)
        else:
            positions = torch.arange(start_pos, start_pos + T, device=idx.device)
            logits = self._forward(idx, positions, start_pos + T)     # eager: exact span
        return (logits, None, self.handle) if return_cache else (logits, None)


def _selftest():
    from src.rion_transformer import RionConfig, RionTransformer
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        ok &= bool(cond)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    cfg = RionConfig(vocab_size=512, d_model=128, n_heads=4, n_layers=3, d_ff=256, context_length=96)
    m = RionTransformer(cfg).to(dev).eval()
    prompt = torch.randint(0, 512, (1, 12), device=dev)

    def greedy(model, n=40, rollback_at=None):
        logits, _, past = model(prompt, return_cache=True)
        pos, out = prompt.shape[1], []
        nxt = logits[:, -1:].argmax(-1)
        for t in range(n):
            out.append(nxt.item())
            if rollback_at == t:   # feed 3 junk tokens then roll back, like a rejected PLD draft
                junk = torch.randint(0, 512, (1, 3), device=dev)
                _, _, past = model(torch.cat([nxt, junk], 1), past_key_values=past,
                                   start_pos=pos, return_cache=True)
                from src.prompt_lookup import _truncate
                past = _truncate(past, pos)
            logits, _, past = model(nxt, past_key_values=past, start_pos=pos, return_cache=True)
            pos += 1
            nxt = logits[:, -1:].argmax(-1)
        return out, logits

    ref, ref_l = greedy(m)
    for graph in ([False, True] if dev.type == "cuda" else [False]):
        f = FastDecoder(m, use_graph=graph, bucket=16)     # 12-token prompt + 40 steps crosses 3 buckets
        got, got_l = greedy(f)
        check(f"greedy identical to eager (graph={graph})", got == ref)
        check(f"last logits close (graph={graph}, max diff {(got_l - ref_l).abs().max():.1e})",
              torch.allclose(got_l, ref_l, atol=1e-4))
        got2, _ = greedy(FastDecoder(m, use_graph=graph, bucket=16), rollback_at=10)
        check(f"rejected-draft rollback is invisible (graph={graph})", got2 == ref)
    check("config forwarded to the wrapped model", FastDecoder(m).config is m.config)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
