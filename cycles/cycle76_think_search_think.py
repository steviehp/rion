"""
cycle76_think_search_think.py -- Rion Think-Search-Think (TST) Reasoning Loop

Splits the generation of a small model (500M Rion) into three stages:
1. Think (Call 1): Generate thoughts and search queries.
2. Search (Tool call): Retrieve matching chunks from the vault index based on extracted queries.
3. Think Again/Answer (Call 2): Generate final answer with injected context and thoughts prefilled.

Runs an interactive, premium terminal GUI with ANSI color themes and token metrics.
Usage:
  python cycles/cycle76_think_search_think.py --model 500m --ckpt checkpoints/rion-500m-rag/best.pt
"""

import os
import sys
import time
import argparse
import re
import torch
import torch.nn.functional as F

# Ensure project root is in path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

from src.rion_transformer import RionTransformer, RionConfig
from src.rion_text import sanitize

# ANSI codes for premium terminal formatting
C_RESET = "\033[0m"
C_THOUGHT = "\033[90m"     # Dim Gray for thoughts
C_SEARCH = "\033[36m"      # Cyan for search actions
C_ANSWER = "\033[92m"      # Bright Green for final answer
C_BOLD = "\033[1m"
C_METRIC = "\033[94m"      # Blue for performance metrics
C_USER = "\033[95m"        # Magenta for user prompt

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
class VaultRetriever:
    """Cosine-similarity retrieval over the vault index (torch, CPU/GPU)."""
    def __init__(self, index_path: str, device: torch.device):
        from sentence_transformers import SentenceTransformer
        index = torch.load(index_path, map_location="cpu", weights_only=False)
        emb = index["embeddings"].float()
        self.metadata = index["metadata"]
        for m in self.metadata:  # indexes built on Windows store '\' paths; basename() on Linux won't split them
            m["file"] = m["file"].replace("\\", "/")
        emb = emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-12)
        self.embeddings = emb.to(device)
        self.device = device
        from src.encoders import load_encoder, index_encoder
        self.encoder_name = index_encoder(index)
        self.encoder = load_encoder(self.encoder_name, device)
        print(f"{C_SEARCH}[retrieval] Loaded {emb.shape[0]} vault chunks into index.{C_RESET}")

    def search(self, query: str, k: int = 3, types=None, exclude_types=None):
        """Cosine retrieval, optionally filtered by frontmatter `type`.

        Cycle 85: this retriever was type-blind while run_rag's was not, so the
        benchmark could not see what serving does. It mattered the moment the
        vault gained person/place notes -- they crowd the top-k for company
        questions ("founded first" retrieving a founder note that has no year),
        costing 9.4pp on cycle79. Chunks with no `type` are always kept, so an
        older index still behaves exactly as before.
        """
        q = self.encoder.encode([query], convert_to_numpy=True)
        q = torch.from_numpy(q).float().to(self.device)
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
        scores = (q @ self.embeddings.T)[0]

        inc = set(t.lower() for t in types) if types else None
        exc = set(t.lower() for t in exclude_types) if exclude_types else set()
        if inc is not None or exc:
            mask = torch.tensor(
                [(not m.get("type"))
                 or (((inc is None) or (m.get("type", "").lower() in inc))
                     and (m.get("type", "").lower() not in exc))
                 for m in self.metadata],
                dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(~mask, float("-inf"))

        k = min(k, int((scores > float("-inf")).sum().item()))
        if k <= 0:
            return []
        graph = getattr(self, "graph", None)
        rank = graph.boost(scores, **self.ppr_kw) if graph is not None else scores
        top = torch.topk(rank, k)
        # rank by the PPR-boosted score, but report raw cosine so --min-score keeps its meaning
        return [(self.metadata[i]["text"], self.metadata[i]["file"], s)
                for i, s in zip(top.indices.tolist(), scores[top.indices].tolist())]

    def enable_ppr(self, weight=0.1, seeds=5, damping=0.5, vault_root="rion_memory"):
        """Personalized PageRank over [[wikilinks]] (src/vault_graph.py). weight 0 disables."""
        from src.vault_graph import VaultGraph
        if weight <= 0:
            self.graph = None
            return self
        self.graph = VaultGraph.from_index(self.metadata, vault_root).to(self.device)
        self.ppr_kw = dict(weight=weight, seeds=seeds, damping=damping)
        return self

def fit_context(sp, results, token_budget: int) -> str:
    """Join retrieved chunks (sanitized), keeping within the token budget."""
    parts, used = [], 0
    for text, _file, _score in results:
        text = sanitize(text)
        n = len(sp.Encode(text))
        if used + n > token_budget:
            if not parts:
                ids = sp.Encode(text)[:token_budget]
                parts.append(sp.Decode(ids))
            break
        parts.append(text)
        used += n
    return "\n\n".join(parts)

# ---------------------------------------------------------------------------
# Prompt Builders
# ---------------------------------------------------------------------------
def build_think_prompt(question: str, history: list = None) -> str:
    system = (
        "You are Rion, a helpful local AI assistant. "
        "Before answering, you must write out your step-by-step thoughts. "
        "If you need to look up facts from your memory/vault, formulate search queries "
        "enclosed in <search>query</search> tags. You can write multiple search tags."
    )
    parts = ["### System:\n" + system.strip() + "\n"]
    for q, a in (history or []):
        parts.append("### User:\n" + q.strip() + "\n")
        parts.append("### Assistant:\n" + a.strip() + "\n")
    parts.append("### User:\n" + question.strip() + "\n")
    parts.append("### Assistant:\n### Thoughts:\n")
    return "".join(parts)

def build_answer_prompt(question: str, context: str, thoughts: str, history: list = None) -> str:
    system = (
        "You are Rion, a helpful local AI assistant. Answer the user's question "
        "based on the retrieved context. Be concise and direct, and never invent facts."
    )
    parts = ["### System:\n" + system.strip() + "\n"]
    if context:
        parts.append("### Context:\n" + context.strip() + "\n")
    for q, a in (history or []):
        parts.append("### User:\n" + q.strip() + "\n")
        parts.append("### Assistant:\n" + a.strip() + "\n")
    parts.append("### User:\n" + question.strip() + "\n")
    parts.append("### Assistant:\n### Thoughts:\n" + thoughts.strip() + "\n\n### Answer:\n")
    return "".join(parts)

# ---------------------------------------------------------------------------
# Streaming Decoder
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_stream(model, sp, prompt: str, device, max_new=300,
                    temp=0.3, top_k=40, repetition_penalty=1.15,
                    stop_strings=None, stream_color=None, min_p=0.0, dry=0.0):
    """KV-cached streaming generation."""
    EOS_ID = 2
    ids = sp.Encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    from src.sampling import SamplerConfig, sample_next
    cfg = SamplerConfig(temp=temp, top_k=top_k, repetition_penalty=repetition_penalty,
                        min_p=min_p, dry_multiplier=dry)

    def sample(logits, generated_tokens):
        return sample_next(logits, generated_tokens, cfg)

    logits, _, past = model(x, return_cache=True)
    pos = x.shape[1]
    out_ids = []
    nxt = sample(logits, out_ids)

    printed = ""
    t0 = time.time()
    
    if stream_color:
        sys.stdout.write(stream_color)
        sys.stdout.flush()

    for _ in range(max_new):
        tok = nxt.item()
        if tok == EOS_ID:
            break
        out_ids.append(tok)
        text = sp.Decode(out_ids)

        # Stop conditions
        cut = -1
        if stop_strings:
            cut = min((text.find(s) for s in stop_strings if s in text), default=-1)
        if cut != -1:
            text = text[:cut]
            sys.stdout.write(text[len(printed):])
            printed = text
            break

        stable = text[: max(len(printed), len(text) - 8)]
        if len(stable) > len(printed):
            sys.stdout.write(stable[len(printed):])
            sys.stdout.flush()
            printed = stable

        logits, _, past = model(nxt, past_key_values=past, start_pos=pos, return_cache=True)
        pos += 1
        nxt = sample(logits, out_ids)

    final = sp.Decode(out_ids)
    if stop_strings:
        cut = min((final.find(s) for s in stop_strings if s in final), default=-1)
        if cut != -1:
            final = final[:cut]
            
    sys.stdout.write(final[len(printed):])
    if stream_color:
        sys.stdout.write(C_RESET)
    sys.stdout.flush()
    
    dt = time.time() - t0
    return final.strip(), len(out_ids), dt

# ---------------------------------------------------------------------------
# Interactive Chat Loop
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Rion Think-Search-Think reasoning loop")
    parser.add_argument("--ckpt", default="checkpoints/rion-500m-rag/best.pt")
    parser.add_argument("--model", default="500m", choices=["125m", "350m", "500m", "1b"])
    parser.add_argument("--tokenizer", default="data/tokenizer_v2/tokenizer.model")
    parser.add_argument("--index", default="data/vault_index.pt")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.30)
    parser.add_argument("--max-new", type=int, default=250)
    parser.add_argument("--temp", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{C_BOLD}Starting Rion TST CLI on {device}...{C_RESET}")

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    if not os.path.exists(args.tokenizer):
        sys.exit(f"Tokenizer not found at {args.tokenizer}")
    sp.Load(args.tokenizer)

    cfg = getattr(RionConfig, f"rion_{args.model}")(vocab_size=sp.GetPieceSize())
    model = RionTransformer(cfg)
    if not os.path.exists(args.ckpt):
        sys.exit(f"Model checkpoint not found at {args.ckpt}")
    print(f"Loading model: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval().to(device)

    retriever = None
    if os.path.exists(args.index):
        retriever = VaultRetriever(args.index, device)
    else:
        print(f"{C_SEARCH}WARNING: No vault index found at {args.index}. Running in plan-only mode.{C_RESET}")

    history = []
    
    print(f"\n{C_BOLD}=== Rion Think-Search-Think Chat CLI ==={C_RESET}")
    print("Commands: /clear (reset history), exit")
    print("=========================================\n")

    while True:
        try:
            q = input(f"\n{C_USER}{C_BOLD}you>{C_RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        if q == "/clear":
            history = []
            print("(history cleared)")
            continue

        print(f"\n{C_BOLD}rion>{C_RESET}")
        
        # --- CALL 1: THINK (Thinking & Query Generation) ---
        print(f"{C_THOUGHT}*Thinking:*")
        think_prompt = build_think_prompt(q, history)
        
        # Stop thinking when the model attempts to generate standard markers or Answer
        stop_marks = ("### User:", "### System:", "### Context:", "### Assistant:", "### Answer:", "### Thoughts:")
        thoughts, think_toks, think_dt = generate_stream(
            model, sp, think_prompt, device,
            max_new=150, temp=args.temp, stop_strings=stop_marks,
            stream_color=C_THOUGHT
        )
        print(f"\n  {C_METRIC}(Thoughts: {think_toks} tokens, {think_toks / max(0.01, think_dt):.1f} tok/s){C_RESET}")

        # --- EXTRACT SEARCH QUERIES ---
        queries = re.findall(r"<search>(.*?)</search>", thoughts, re.DOTALL)
        
        # --- RETRIEVAL PHASE ---
        context = ""
        if queries and retriever:
            print(f"\n{C_SEARCH}🔍 Searching Memory Vault...{C_RESET}")
            retrieved_chunks = []
            for query in queries:
                query_clean = query.strip()
                if not query_clean:
                    continue
                print(f"{C_SEARCH}  -> Search query: \"{query_clean}\"{C_RESET}")
                results = retriever.search(query_clean, k=args.k)
                for txt, file, score in results:
                    if score >= args.min_score:
                        retrieved_chunks.append((txt, file, score))
                        print(f"{C_SEARCH}     [Match] {os.path.basename(file)} (similarity: {score:.3f}){C_RESET}")
            
            if retrieved_chunks:
                # Deduplicate matching chunks
                unique_chunks = {}
                for txt, file, score in retrieved_chunks:
                    key = (file, txt[:100])
                    if key not in unique_chunks or score > unique_chunks[key][2]:
                        unique_chunks[key] = (txt, file, score)
                
                # Format retrieved context
                sorted_chunks = sorted(unique_chunks.values(), key=lambda x: x[2], reverse=True)
                budget = cfg.context_length - args.max_new - len(sp.Encode(think_prompt)) - 100
                context = fit_context(sp, sorted_chunks, max(budget // 2, 128))
            else:
                print(f"{C_SEARCH}  -> No highly relevant memories found.{C_RESET}")
        elif queries:
            print(f"\n{C_SEARCH}🔍 Plan included searches, but index is offline.{C_RESET}")

        # --- CALL 2: THINK AGAIN / ANSWER (Synthesis) ---
        print(f"\n{C_ANSWER}{C_BOLD}*Response:*{C_RESET}")
        answer_prompt = build_answer_prompt(q, context, thoughts, history)
        
        answer, ans_toks, ans_dt = generate_stream(
            model, sp, answer_prompt, device,
            max_new=args.max_new, temp=0.1, stop_strings=stop_marks,
            stream_color=C_ANSWER
        )
        print(f"\n\n  {C_METRIC}(Answer: {ans_toks} tokens, {ans_toks / max(0.01, ans_dt):.1f} tok/s){C_RESET}")
        print(f"  {C_METRIC}(Total TST Turn Time: {think_dt + ans_dt:.2f}s){C_RESET}")

        # Save to conversation history (excluding intermediate thought process for compactness)
        if answer.strip():
            history.append((q, answer))

if __name__ == "__main__":
    main()
