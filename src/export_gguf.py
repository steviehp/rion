"""Export a RionTransformer checkpoint to GGUF for llama.cpp (Gem #23).

Rion is architecturally Llama: RMSNorm + RoPE + SwiGLU + tied embeddings, no biases,
full multi-head attention (n_kv_heads == n_heads). So it maps onto llama.cpp's `llama`
arch with only these adjustments:

  * fused `qkv` is split into attn_q / attn_k / attn_v (rows [0:D], [D:2D], [2D:3D]).
  * RoPE: Rion rotates ADJACENT pairs (view_as_complex on reshape(..., D/2, 2)), which is
    the original Meta layout llama.cpp's `llama` arch expects (rope type NORM). So no
    q/k row permutation is needed (HF->GGUF permutes only because HF uses NeoX halves).
  * tied lm_head: output.weight is omitted; llama.cpp falls back to token_embd.

Tokenizer: SentencePiece BPE with byte fallback -> tokenizer.ggml.model = "llama".
Rion prompts are encoded WITHOUT a BOS token, so add_bos_token = False.
IMPORTANT: Rion's SentencePiece model NORMALISES text before tokenizing (nmt_nfkc +
remove_extra_whitespaces): newlines/tabs become spaces, runs of spaces collapse, leading and
trailing whitespace is dropped. So Rion has never seen a newline token. llama.cpp's SPM
tokenizer does not normalise, so any llama.cpp front end MUST pass text through
`normalize_text()` below first; with it, tokenization is identical (Cycle 94).

Usage:
  python -m src.export_gguf --ckpt checkpoints/rion-500m-rag-mt2/best.pt \
      --tokenizer data/tokenizer_v2/tokenizer.model --out exports/rion-500m-rag-mt2-f16.gguf
  llama-quantize exports/rion-500m-rag-mt2-f16.gguf exports/rion-500m-rag-mt2-q4_k_m.gguf Q4_K_M
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


_NORM = None


def normalize_text(text: str) -> str:
    """Apply Rion's SentencePiece normaliser (nmt_nfkc + whitespace collapse) to raw text,
    returning plain text that llama.cpp then tokenizes exactly like `sp.Encode(text)`."""
    global _NORM
    if _NORM is None:
        import sentencepiece as spm
        _NORM = spm.SentencePieceNormalizer(rule_name="nmt_nfkc", add_dummy_prefix=False,
                                            escape_whitespaces=False, remove_extra_whitespaces=True)
    return _NORM.Normalize(text)


def _tokenizer_tables(sp_path):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(sp_path)
    tokens, scores, types = [], [], []
    for i in range(sp.GetPieceSize()):
        tokens.append(sp.IdToPiece(i).encode("utf-8"))
        scores.append(sp.GetScore(i))
        if sp.IsUnknown(i):
            t = 2      # UNKNOWN
        elif sp.IsControl(i):
            t = 3      # CONTROL
        elif sp.IsByte(i):
            t = 6      # BYTE
        elif sp.IsUnused(i):
            t = 5      # UNUSED
        else:
            t = 1      # NORMAL
        types.append(t)
    return sp, tokens, scores, types


def export(ckpt_path, sp_path, out_path, dtype="f16", name=None, model=None, ctx=None, rope_theta=None):
    import gguf

    ck = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    sd = ck.get("model") or ck.get("model_state_dict") or ck
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    cfg = ck.get("config")
    if cfg is None:      # older pretrain checkpoints carry no config: use the preset
        if not model:
            raise SystemExit("checkpoint has no config; pass --model (e.g. 500m)")
        from src.rion_transformer import RionConfig
        cfg = getattr(RionConfig, f"rion_{model}")(vocab_size=sd["tok_emb.weight"].shape[0])
    if ctx:              # long-context runs (Stage 1: 8192, theta 40000) save no config: say it here
        cfg.context_length = ctx
    if rope_theta:
        cfg.rope_theta = rope_theta
    n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    vocab, d = sd["tok_emb.weight"].shape
    d_ff = sd["blocks.0.ffn.gate_proj.weight"].shape[0]
    n_heads = cfg.n_heads
    assert d % n_heads == 0 and cfg.d_model == d
    assert not any(k.endswith(".bias") for k in sd), "biases not supported by this mapping"

    sp, tokens, scores, types = _tokenizer_tables(sp_path)
    assert sp.GetPieceSize() == vocab, f"tokenizer {sp.GetPieceSize()} != emb rows {vocab}"

    w = gguf.GGUFWriter(out_path, "llama")
    w.add_name(name or os.path.basename(os.path.dirname(os.path.abspath(ckpt_path))))
    w.add_context_length(cfg.context_length)
    w.add_embedding_length(d)
    w.add_block_count(n_layers)
    w.add_feed_forward_length(d_ff)
    w.add_head_count(n_heads)
    w.add_head_count_kv(n_heads)
    w.add_layer_norm_rms_eps(float(getattr(cfg, "rms_eps", 1e-6)))
    w.add_rope_freq_base(float(cfg.rope_theta))
    w.add_rope_dimension_count(d // n_heads)
    w.add_vocab_size(vocab)
    ftype = {"f16": gguf.LlamaFileType.MOSTLY_F16, "f32": gguf.LlamaFileType.ALL_F32}[dtype]
    w.add_file_type(ftype)

    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(sp.bos_id())
    w.add_eos_token_id(sp.eos_id())
    w.add_unk_token_id(sp.unk_id())
    if sp.pad_id() >= 0:
        w.add_pad_token_id(sp.pad_id())
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    np_dt = np.float16 if dtype == "f16" else np.float32

    def put(name, t, keep_f32=False):
        a = t.detach().float().numpy()
        w.add_tensor(name, a if keep_f32 else a.astype(np_dt))

    put("token_embd.weight", sd["tok_emb.weight"])
    put("output_norm.weight", sd["final_norm.weight"], keep_f32=True)
    if "lm_head.weight" in sd and not torch.equal(sd["lm_head.weight"], sd["tok_emb.weight"]):
        put("output.weight", sd["lm_head.weight"])     # untied checkpoint (none so far)
    for i in range(n_layers):
        p = f"blocks.{i}."
        q, k, v = sd[p + "attn.qkv.weight"].split(d, dim=0)
        put(f"blk.{i}.attn_norm.weight", sd[p + "attn_norm.weight"], keep_f32=True)
        put(f"blk.{i}.attn_q.weight", q)
        put(f"blk.{i}.attn_k.weight", k)
        put(f"blk.{i}.attn_v.weight", v)
        put(f"blk.{i}.attn_output.weight", sd[p + "attn.out_proj.weight"])
        put(f"blk.{i}.ffn_norm.weight", sd[p + "ffn_norm.weight"], keep_f32=True)
        put(f"blk.{i}.ffn_gate.weight", sd[p + "ffn.gate_proj.weight"])
        put(f"blk.{i}.ffn_up.weight", sd[p + "ffn.up_proj.weight"])
        put(f"blk.{i}.ffn_down.weight", sd[p + "ffn.down_proj.weight"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1e9:.2f} GB, {n_layers}L d{d} "
          f"h{n_heads} ff{d_ff} vocab{vocab})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--name", default=None)
    ap.add_argument("--model", default=None, help="config preset if the ckpt has none, e.g. 500m")
    ap.add_argument("--ctx", type=int, default=None, help="context length to write (default: the config's)")
    ap.add_argument("--rope-theta", type=float, default=None, help="RoPE base to write (default: the config's)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    export(a.ckpt, a.tokenizer, a.out, a.dtype, a.name, a.model, a.ctx, a.rope_theta)


if __name__ == "__main__":
    main()
