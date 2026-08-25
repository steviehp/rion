"""
rion_inference.py — Load the trained Rion-500M model and run inference.

Lazy-loads the model + tokenizer on first call and keeps them cached.
Optionally queries the FAISS vault index to inject retrieved context.

Usage:
    from src.rion_inference import generate

    response = generate("Once upon a time there was a robot who")
    response = generate("What is memory gated training?", use_retrieval=True)
"""

from __future__ import annotations
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

CHECKPOINT  = PROJECT_DIR / "checkpoints" / "rion-500m" / "best.pt"
TOKENIZER   = PROJECT_DIR / "data" / "tokenizer_v2" / "tokenizer.model"

# ── Module-level cache ────────────────────────────────────────────────────────

_model     = None
_tokenizer = None
_device    = None


def _load_model():
    global _model, _tokenizer, _device
    import torch
    from src.rion_transformer import RionTransformer, RionConfig

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[rion_inference] Loading model on {_device}...")

    ckpt = torch.load(str(CHECKPOINT), map_location=_device, weights_only=False)
    # 500M checkpoints store only {model, step, val_loss} (no embedded config), so rebuild
    # the architecture from the factory. Falls back to an embedded config if one is present.
    cfg  = ckpt.get("config") or RionConfig.rion_500m(vocab_size=32000, use_gradient_checkpointing=False)
    _model = RionTransformer(cfg).to(_device)
    _model.load_state_dict(ckpt["model"])
    _model.eval()

    step     = ckpt.get("step", "?")
    val_loss = ckpt.get("val_loss", float("nan"))
    print(f"[rion_inference] Model ready — step {step}, val_loss {val_loss:.4f}")

    # Load SentencePiece tokenizer used during training
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(str(TOKENIZER))
    _tokenizer = sp
    print(f"[rion_inference] Tokenizer loaded (vocab={sp.vocab_size()})")


def _ensure_loaded():
    if _model is None:
        _load_model()


# ── Public API ────────────────────────────────────────────────────────────────

def generate(
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    use_retrieval: bool = True,
) -> str:
    """Generate a completion for the given prompt.

    Args:
        prompt:          Raw user query or prompt string.
        max_new_tokens:  Max tokens to generate.
        temperature:     Sampling temperature (higher = more random).
        top_k:           Top-k nucleus truncation.
        use_retrieval:   If True, prepend relevant vault context before generating.

    Returns:
        Generated text string (prompt not included).
    """
    import torch
    _ensure_loaded()

    # Optionally inject retrieved vault context
    if use_retrieval:
        try:
            from src.retrieval_gate import build_prompt
            full_prompt = build_prompt(prompt, k=3)
        except FileNotFoundError:
            # Index not built yet — fall back to raw prompt
            full_prompt = prompt
    else:
        full_prompt = prompt

    # Tokenize
    ids = _tokenizer.Encode(full_prompt, out_type=int)

    # Clamp to context window — keep the last (context_length - max_new_tokens) tokens
    ctx = _model.config.context_length
    max_input = ctx - max_new_tokens
    if len(ids) > max_input:
        ids = ids[-max_input:]

    idx = torch.tensor([ids], dtype=torch.long, device=_device)

    # Generate
    with torch.no_grad():
        out = _model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    # Decode only the newly generated tokens
    new_ids = out[0, len(ids):].tolist()
    return _tokenizer.Decode(new_ids)


def warmup():
    """Pre-load model so the first real request is fast."""
    _ensure_loaded()
