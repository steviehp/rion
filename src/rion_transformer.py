"""
rion_transformer.py  --  Decoder-only Transformer (GPT-2 style) for Rion 1B

Built from scratch in PyTorch. This is the parametric core that replaces SeqRNN
for billion-scale training. The Rion philosophy (memory-gated gradients, kNN-LM
retrieval, self-sizing) lives in the training loop, not in this architecture.

Architecture choices:
  - RMSNorm (faster than LayerNorm, used in LLaMA/Gemma)
  - Rotary Positional Embeddings (RoPE) — no learned position embeddings
  - SwiGLU FFN (more parameter-efficient than ReLU, used in LLaMA)
  - Pre-norm residual connections
  - Optional gradient checkpointing for VRAM savings
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Model configuration — presets for 125M / 350M / 1B
# ---------------------------------------------------------------------------

@dataclass
class RionConfig:
    vocab_size: int = 32000
    context_length: int = 1024
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768
    d_ff: int = None  # defaults to 4 * d_model * 2/3 rounded to nearest 256 (SwiGLU)
    dropout: float = 0.0
    bias: bool = False
    use_gradient_checkpointing: bool = False
    checkpoint_every: int = 1  # when checkpointing, checkpoint every Nth block (1 = all, 2 = half)
    rope_theta: float = 10000.0
    # RMSNorm epsilon. Width-growth (cycles/grow_rion.py) must scale this by
    # d_old/d_new alongside the norm weights: rsqrt(mean(x^2)+eps) only stays
    # invariant under a change of d if eps shrinks with the mean's divisor.
    rms_eps: float = 1e-6

    def __post_init__(self):
        if self.d_ff is None:
            # SwiGLU uses 8/3 * d_model (≈ 2/3 of the 4x standard), rounded up
            self.d_ff = int(2 * (4 * self.d_model) / 3)
            # Round to nearest multiple of 256 for GPU efficiency
            self.d_ff = ((self.d_ff + 255) // 256) * 256

    @staticmethod
    def rion_125m(**overrides):
        """~125M params: GPT-2 Small equivalent."""
        cfg = RionConfig(
            n_layers=12, n_heads=12, d_model=768, d_ff=3072,
            context_length=1024, vocab_size=32000,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg

    @staticmethod
    def rion_350m(**overrides):
        """~350M params: GPT-2 Medium equivalent."""
        cfg = RionConfig(
            n_layers=24, n_heads=16, d_model=1024,
            context_length=1024, vocab_size=32000,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg

    @staticmethod
    def rion_500m(**overrides):
        """~500M params: between GPT-2 Medium and Large."""
        cfg = RionConfig(
            n_layers=24, n_heads=20, d_model=1280, d_ff=3456,
            context_length=1024, vocab_size=32000,
            use_gradient_checkpointing=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg

    @staticmethod
    def rion_1b(**overrides):
        """~1B params: target scale."""
        cfg = RionConfig(
            n_layers=24, n_heads=16, d_model=2048,
            context_length=1024, vocab_size=32000,
            use_gradient_checkpointing=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg

    @staticmethod
    def rion_4b(**overrides):
        """~3.4B params: rion-500m depth+width grown (66L x 2048, 32 heads).

        NOTE: 32 heads (head_dim 64), unlike rion_1b's 16 heads at the same
        width -- head_dim must match the 500m for RoPE carry-over in growth.
        (rion_8b below has head_dim 128, so it cannot be a growth target.)
        """
        cfg = RionConfig(
            n_layers=66, n_heads=32, d_model=2048, d_ff=5632,
            # 4096, not the 1024 every other preset uses. rion defers knowledge
            # to the vault, so the window does not need to hold documents -- but
            # it does need to hold the model THINKING before it defers. At 1024
            # the whole generation budget was 120 tokens (run_rag.py:630 leaves
            # ctx - max_new - 192, then halves it for retrieved chunks) and the
            # measured <thinking> traces were 12 words. That is not a small
            # window by design, it is no room to reason.
            #
            # Measured on the RTX PRO 2000 before switching (batch 1, BAdam one
            # block, gradient checkpointing):
            #     ctx 1024   0.336 s/step   3046 tok/s   1.00x    7.91 GiB
            #     ctx 2048   0.726 s/step   2821 tok/s   0.93x    9.27 GiB
            #     ctx 4096   1.714 s/step   2390 tok/s   0.78x   11.98 GiB
            # 22% throughput for 4x the room. KV at serve time is 2.1 GiB, so
            # MHA still fits -- GQA only starts mattering past 16k.
            context_length=4096, vocab_size=32000,
            use_gradient_checkpointing=True,
            # 1e-6 * (1280/2048): keeps RMSNorm exactly invariant to the
            # 1280 -> 2048 widening in cycles/grow_rion.py. Must stay in sync
            # with that tool's assertion.
            rms_eps=6.25e-7,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg

    @staticmethod
    def rion_8b(**overrides):
        """~8B params: 32L x 4096D, 32 heads, 14336 SwiGLU (7.916B total)."""
        cfg = RionConfig(
            n_layers=32, n_heads=32, d_model=4096, d_ff=14336,
            context_length=2048, vocab_size=32000,
            use_gradient_checkpointing=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg



# ---------------------------------------------------------------------------
# RMSNorm — simpler and faster than LayerNorm
# ---------------------------------------------------------------------------

def cast_params_(model: nn.Module, dtype: torch.dtype) -> nn.Module:
    """Cast a model's parameters to `dtype` in place, leaving buffers alone.

    Use this instead of `model.to(dtype)` for any low-precision cast. `.to()`
    also casts the complex64 `rope_freqs` buffer, which silently discards its
    imaginary part and destroys positional encoding -- measured on the 500M as
    val loss 0.945 -> 4.83 with generation collapsing to 'a.'. Activations are
    upcast to fp32 inside apply_rope anyway, so the buffer must stay complex.
    """
    for p in model.parameters():
        p.data = p.data.to(dtype)
    return model


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (RoPE)
# ---------------------------------------------------------------------------

def precompute_rope_frequencies(head_dim: int, max_seq_len: int, theta: float = 10000.0,
                                 device: torch.device = None) -> torch.Tensor:
    """Precompute complex exponentials for RoPE.

    NOTE (2026-06-12, Cycle 61): a real-arithmetic rewrite was built, verified
    equivalent (max logit diff 2e-5 on the 500M), and benched — compiled speed
    was IDENTICAL (383 vs 380 ms) and eager was 11% SLOWER, so the complex
    form stays. Inductor's complex-op fallback costs nothing measurable here;
    SDPA + matmuls dominate. Reference impl: scratch/test_rope_equiv.py.
    """
    assert head_dim % 2 == 0, "Head dim must be even for RoPE"
    # Frequencies: theta_i = 1 / (theta^(2i/d)) for i = 0, 1, ..., d/2-1
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    # Positions
    t = torch.arange(max_seq_len, device=device).float()
    # Outer product: (T, d/2)
    angles = torch.outer(t, freqs)
    # Complex exponentials
    return torch.polar(torch.ones_like(angles), angles)  # (T, d/2) complex


def apply_rope(x: torch.Tensor, freqs: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    """Apply rotary embeddings to query or key tensor.

    Args:
        x: (B, n_heads, T, head_dim) real tensor
        freqs: (max_seq_len, head_dim//2) complex tensor
        start_pos: start position offset in the frequency tensor
    """
    B, H, T, D = x.shape
    # Reshape to pairs: (B, H, T, D//2, 2) -> view as complex
    x_complex = torch.view_as_complex(x.float().reshape(B, H, T, D // 2, 2))
    # freqs shape: (max_seq_len, D//2) -> slice from start_pos to start_pos + T
    freqs = freqs[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
    # Multiply and convert back to real
    x_rotated = torch.view_as_real(x_complex * freqs).reshape(B, H, T, D)
    return x_rotated.type_as(x)


# ---------------------------------------------------------------------------
# Causal Self-Attention with RoPE
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Rotary Positional Embeddings."""

    def __init__(self, config: RionConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model = config.d_model

        # Q, K, V projections (fused into one for efficiency)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        # Output projection
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, rope_freqs: torch.Tensor,
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                start_pos: int = 0) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x)  # (B, T, 3*D)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K
        q = apply_rope(q, rope_freqs, start_pos=start_pos)
        k = apply_rope(k, rope_freqs, start_pos=start_pos)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_past = (k.detach(), v.detach())

        # Determine attention mask
        T_q = T
        T_kv = k.shape[2]
        
        if self.training:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p,
                is_causal=True,
            )
        else:
            if T_q == T_kv:
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=True,
                )
            elif T_q == 1:
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
            else:
                P = T_kv - T_q
                row_index = torch.arange(T_q, device=x.device).unsqueeze(1)
                col_index = torch.arange(T_kv, device=x.device).unsqueeze(0)
                custom_mask = col_index - row_index <= P
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=custom_mask.unsqueeze(0).unsqueeze(0),
                    dropout_p=0.0,
                    is_causal=False,
                )

        # Reshape back: (B, n_heads, T, head_dim) -> (B, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, D)

        return self.resid_dropout(self.out_proj(y)), new_past


# ---------------------------------------------------------------------------
# SwiGLU Feed-Forward Network
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    """SwiGLU FFN (Shazeer, 2020): gate(x) * up(x), then down projection.

    More parameter-efficient than standard ReLU FFN at the same width.
    """

    def __init__(self, config: RionConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


# ---------------------------------------------------------------------------
# Transformer Block (pre-norm)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: RMSNorm -> Attention -> Residual -> RMSNorm -> FFN -> Residual."""

    def __init__(self, config: RionConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, getattr(config, "rms_eps", 1e-6))
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, getattr(config, "rms_eps", 1e-6))
        self.ffn = SwiGLU(config)

    def forward(self, x: torch.Tensor, rope_freqs: torch.Tensor,
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                start_pos: int = 0) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Pre-norm attention with residual
        attn_out, new_past = self.attn(self.attn_norm(x), rope_freqs, past_key_value=past_key_value, start_pos=start_pos)
        x = x + attn_out
        # Pre-norm FFN with residual
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_past


# ---------------------------------------------------------------------------
# Full Transformer Model
# ---------------------------------------------------------------------------

class RionTransformer(nn.Module):
    """Decoder-only Transformer language model.

    Token embedding + N Transformer blocks + RMSNorm + output head.
    Output head shares weights with token embedding (weight tying).
    """

    def __init__(self, config: RionConfig):
        super().__init__()
        self.config = config

        # Token embedding (no learned position embedding — RoPE handles position)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)

        # Embedding dropout
        self.emb_dropout = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Final norm
        self.final_norm = RMSNorm(config.d_model, getattr(config, "rms_eps", 1e-6))

        # Output head (weight-tied with embedding)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        # Precompute RoPE frequencies (not a parameter, just a buffer)
        head_dim = config.d_model // config.n_heads
        rope_freqs = precompute_rope_frequencies(head_dim, config.context_length, config.rope_theta)
        self.register_buffer("rope_freqs", rope_freqs, persistent=False)

        # Initialize weights
        self._init_weights()

        # Gradient checkpointing flags
        self.use_gradient_checkpointing = config.use_gradient_checkpointing
        self.checkpoint_every = max(1, int(getattr(config, "checkpoint_every", 1)))

        # Count parameters
        n_params = sum(p.numel() for p in self.parameters())
        # Subtract the tied lm_head weight (counted twice)
        n_params -= self.lm_head.weight.numel()
        print(f"RionTransformer: {n_params / 1e6:.1f}M parameters "
              f"({config.n_layers}L, {config.d_model}D, {config.n_heads}H, {config.d_ff}FFN)")

    def _init_weights(self):
        """Initialize weights following GPT-2 conventions."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale residual projections by 1/sqrt(2*n_layers) to prevent
        # activation magnitude explosion in deep networks
        for block in self.blocks:
            torch.nn.init.normal_(
                block.attn.out_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * self.config.n_layers),
            )
            torch.nn.init.normal_(
                block.ffn.down_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * self.config.n_layers),
            )

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                past_key_values: Optional[list] = None,
                start_pos: int = 0,
                return_cache: bool = False,
                return_logits: bool = True,
                loss_chunk_tokens: int = 512):
        """Forward pass.

        Args:
            idx: (B, T) token indices
            targets: (B, T) target token indices (for loss computation)
            past_key_values: list of (k_cache, v_cache) for each layer
            start_pos: offset for RoPE calculation
            return_cache: if True, returns logits, loss, and new past_key_values
            return_logits: if False (when targets is given), computes cross-entropy
                in token chunks without materializing the full (B, T, V) logits tensor
            loss_chunk_tokens: token chunk size for memory-efficient cross-entropy

        Returns:
            logits: (B, T, V) raw logits (or None when return_logits=False and targets is given)
            loss: scalar cross-entropy loss (if targets provided)
            new_past_key_values: list of (k_cache, v_cache) (only if return_cache is True)
        """
        B, T = idx.shape
        assert T + start_pos <= self.config.context_length, \
            f"Sequence length {T + start_pos} exceeds context length {self.config.context_length}"

        # Token embeddings
        x = self.emb_dropout(self.tok_emb(idx))  # (B, T, D)

        # Transformer blocks
        ckpt_every = getattr(self, "checkpoint_every", 1)
        new_past_key_values = []
        for i, block in enumerate(self.blocks):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            if self.use_gradient_checkpointing and self.training and (i % ckpt_every == 0):
                x, new_past = torch.utils.checkpoint.checkpoint(
                    block, x, self.rope_freqs, None, 0,
                    use_reentrant=False,
                )
            else:
                x, new_past = block(x, self.rope_freqs, past_key_value=past_key_value, start_pos=start_pos)
            new_past_key_values.append(new_past)

        # Final norm + output head
        x = self.final_norm(x)

        loss = None
        if targets is not None and not return_logits:
            logits = None
            flat_x = x.reshape(-1, x.size(-1))
            flat_t = targets.reshape(-1)
            if flat_x.size(0) <= loss_chunk_tokens:
                loss = F.cross_entropy(self.lm_head(flat_x), flat_t, ignore_index=-1)
            else:
                valid = (flat_t != -1).sum().clamp_min(1)
                total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
                for s in range(0, flat_x.size(0), loss_chunk_tokens):
                    c_logits = self.lm_head(flat_x[s : s + loss_chunk_tokens])
                    c_targets = flat_t[s : s + loss_chunk_tokens]
                    total_loss = total_loss + F.cross_entropy(
                        c_logits.float(), c_targets, ignore_index=-1, reduction="sum"
                    )
                loss = total_loss / valid
        else:
            logits = self.lm_head(x)  # (B, T, V)
            if targets is not None:
                # Flatten for cross-entropy: (B*T, V) vs (B*T,)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                    ignore_index=-1,  # padding token
                )

        if return_cache:
            return logits, loss, new_past_key_values
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 0.8, top_k: int = 50,
                 past_key_values: Optional[list] = None,
                 return_cache: bool = False, min_p: float = 0.0):
        """Autoregressive text generation with top-k (+ optional min-p) sampling and KV-cache.

        Args:
            idx: (B, T) conditioning token indices
            max_new_tokens: number of tokens to generate
            temperature: sampling temperature
            top_k: keep only top-k logits
            past_key_values: optional starting KV-cache
            return_cache: if True, returns (generated_tokens, final_kv_cache)

        Returns:
            generated token indices (or tuple of indices and final KV-cache)
        """
        current_past = past_key_values
        
        # If we have a past cache, start_pos is the length of that cache
        # Otherwise, start_pos is 0 and we run the initial prefill on the entire idx.
        if current_past is not None:
            start_pos = current_past[0][0].shape[2]
            # Prefill the suffix query idx
            logits, _, current_past = self(
                idx, 
                past_key_values=current_past, 
                start_pos=start_pos, 
                return_cache=True
            )
            # The next step starts after the suffix tokens are appended to the cache
            start_pos += idx.shape[1]
        else:
            # Prefill from scratch
            start_pos = 0
            logits, _, current_past = self(
                idx, 
                past_key_values=None, 
                start_pos=start_pos, 
                return_cache=True
            )
            start_pos += idx.shape[1]

        # Extract last logit to sample the first new token
        logits = logits[:, -1, :] / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')
        if min_p > 0:
            from src.sampling import apply_min_p
            logits = apply_min_p(logits, min_p)
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx_seq = torch.cat([idx, idx_next], dim=1)

        # Autoregressive generation of remaining tokens
        for _ in range(max_new_tokens - 1):
            # Run forward pass for only the last generated token
            logits, _, current_past = self(
                idx_next, 
                past_key_values=current_past, 
                start_pos=start_pos, 
                return_cache=True
            )
            start_pos += 1
            
            # Sample
            logits = logits[:, -1, :] / temperature
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            if min_p > 0:
                from src.sampling import apply_min_p
                logits = apply_min_p(logits, min_p)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx_seq = torch.cat([idx_seq, idx_next], dim=1)

        if return_cache:
            return idx_seq, current_past
        return idx_seq

    def count_parameters(self) -> int:
        """Count trainable parameters (excluding tied weights)."""
        n = sum(p.numel() for p in self.parameters())
        n -= self.lm_head.weight.numel()  # tied
        return n


def load_for_inference(config: RionConfig, ckpt_path: str, dtype: torch.dtype,
                       device: torch.device) -> "RionTransformer":
    """Build + load a model without ever holding an fp32 copy in RAM.

    The naive path (RionTransformer(cfg) then load_state_dict) materialises random fp32 weights
    and the checkpoint side by side: ~20 GB of host RAM for rion-4b, enough to OOM-kill a 23 GB
    desktop. Here the model is built on the meta device (no memory), the checkpoint is
    memory-mapped (file-backed pages, not copied), and its tensors are assigned straight in.
    rope_freqs is not saved in checkpoints, so it is recomputed -- complex64, never cast.
    """
    with torch.device("meta"):
        model = RionTransformer(config)
    ck = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd, assign=True)
    model.lm_head.weight = model.tok_emb.weight          # assign=True can untie; re-tie
    head_dim = config.d_model // config.n_heads
    model.register_buffer("rope_freqs", precompute_rope_frequencies(
        head_dim, config.context_length, config.rope_theta), persistent=False)
    if next(model.parameters()).dtype != dtype:
        cast_params_(model, dtype)
    return model.eval().to(device)
