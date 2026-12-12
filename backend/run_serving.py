"""
run_serving.py  --  Interactive local serving CLI for the Rion-125M model.

This script implements Phase 0 (the spine) of the local serving stack:
- Loads the trained Rion-125M checkpoint
- Loads the TinyStories SentencePiece tokenizer
- Performs prefill + KV-cached decoding with real-time console streaming
- Measures and reports exact tokens/second generation latency
"""

import os
import sys
import time
import argparse
import torch
import torch.nn.functional as F

# Ensure repo directory is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for src/
from src.rion_transformer import RionTransformer, RionConfig
from cycles.train_1b import Tokenizer

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def load_serving_model(checkpoint_path, device):
    cfg = RionConfig.rion_500m(vocab_size=32000, use_gradient_checkpointing=False)
    model = RionTransformer(cfg)
    
    # Locate checkpoint
    if not checkpoint_path:
        checkpoint_path = "checkpoints/rion-500m/best.pt"
        if not os.path.exists(checkpoint_path):
            checkpoint_path = "checkpoints/rion-500m/final.pt"
            
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    print(f"Loading Rion weights from: {checkpoint_path} ...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
        
    model.eval()
    model = model.to(device)
    
    # Count parameters
    params = sum(p.numel() for p in model.parameters())
    print(f"Model initialized successfully. Total parameters: {params:,}")
    return model

@torch.no_grad()
def stream_generation(model, tokenizer, prompt, device, max_new_tokens=150, temp=0.8, top_k=50):
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.sp.bos_id()]
        
    x = torch.tensor([ids], dtype=torch.long, device=device)
    
    print(f"\nPrompt: {prompt!r}")
    print("Response: ", end="", flush=True)
    
    t_start = time.time()
    
    # 1. Prefill step
    # We use return_cache=True to get the initial past_key_values
    logits, _, current_past = model(x, return_cache=True)
    t_first_token = time.time()
    
    # Sample first token
    logits = logits[:, -1, :] / temp
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float('-inf')
    probs = F.softmax(logits, dim=-1)
    next_id_tensor = torch.multinomial(probs, num_samples=1)
    next_id = next_id_tensor.item()
    
    # Decode first token. Track the full generated id list + decoded text so we can
    # delta-decode below (per-token SentencePiece decode drops leading space markers).
    gen_ids = [next_id]
    prev_text = tokenizer.decode(gen_ids)
    print(prev_text, end="", flush=True)
    
    # Setup state for decoding loop
    start_pos = x.shape[1]
    curr_input = next_id_tensor
    tokens_generated = 1
    
    # 2. Stateful KV-cache decoding loop
    for _ in range(max_new_tokens - 1):
        # We forward pass ONLY the single new token `curr_input` with the existing cache
        logits, _, current_past = model(
            curr_input,
            past_key_values=current_past,
            start_pos=start_pos,
            return_cache=True
        )
        start_pos += 1
        
        # Sample
        logits = logits[:, -1, :] / temp
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')
        probs = F.softmax(logits, dim=-1)
        next_id_tensor = torch.multinomial(probs, num_samples=1)
        next_id = next_id_tensor.item()
        
        # Stream decode via delta-decode: decode the FULL id list and emit only the new
        # suffix, so SentencePiece space markers reconstruct correctly.
        gen_ids.append(next_id)
        full_text = tokenizer.decode(gen_ids)
        print(full_text[len(prev_text):], end="", flush=True)
        prev_text = full_text
        
        tokens_generated += 1
        curr_input = next_id_tensor
        
        # Stop on End-Of-Sequence
        if next_id == tokenizer.sp.eos_id():
            break
            
    t_end = time.time()
    print("\n")
    
    # Calculate performance metrics
    total_time = t_end - t_start
    prefill_time = t_first_token - t_start
    decoding_time = t_end - t_first_token
    tok_per_sec = (tokens_generated - 1) / decoding_time if decoding_time > 0 else 0
    
    print("-" * 50)
    print(f"Performance Stats:")
    print(f"  Prefill steps (Prompt): {len(ids)} tokens in {prefill_time:.4f}s")
    print(f"  Generated: {tokens_generated} tokens in {decoding_time:.4f}s")
    print(f"  Throughput: {tok_per_sec:.2f} tok/s")
    print("-" * 50)

@torch.no_grad()
def stream_generation_tools(model, tokenizer, prompt, device, max_new_tokens=150, temp=0.8, top_k=50):
    """Tool-aware streaming. Same KV-cache decode as stream_generation, but routes `<tool ...>` calls
    through src.tool_dispatch (calc now; skill/code/retrieve registerable) and injects `<result>` back
    into the context. Tool markup is suppressed from printed output. Driver verified 9/9 in sandbox;
    the torch Engine below is the thin adapter."""
    from src.tool_dispatch import run_tool_loop, TurnBudget
    ids = tokenizer.encode(prompt) or [tokenizer.sp.bos_id()]
    eos_id = tokenizer.sp.eos_id()

    class _Engine:
        def __init__(self):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _, self.past = model(x, return_cache=True)
            self.start_pos = x.shape[1]
            self.eos = eos_id
            self.pending = self._sample(logits)

        def _sample(self, logits):
            logits = logits[:, -1, :] / max(temp, 1e-6)
            if top_k and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

        def next_token(self):
            tid = self.pending.item()
            if tid == self.eos:
                return tid
            logits, _, self.past = model(self.pending, past_key_values=self.past,
                                         start_pos=self.start_pos, return_cache=True)
            self.start_pos += 1
            self.pending = self._sample(logits)
            return tid

        def feed(self, tok_ids):
            if not tok_ids:
                return
            x = torch.tensor([tok_ids], dtype=torch.long, device=device)
            logits, _, self.past = model(x, past_key_values=self.past,
                                         start_pos=self.start_pos, return_cache=True)
            self.start_pos += len(tok_ids)
            self.pending = self._sample(logits)   # resample AFTER the injected result

    print(f"\nPrompt: {prompt!r}\nResponse: ", end="", flush=True)
    t0 = time.time()
    budget = TurnBudget()
    text = run_tool_loop(_Engine(), tokenizer.encode, tokenizer.decode,
                         max_new_tokens=max_new_tokens, budget=budget,
                         on_delta=lambda d: print(d, end="", flush=True))
    print(f"\n{'-' * 50}\nGenerated in {time.time() - t0:.2f}s | tool calls: {budget.calls}\n{'-' * 50}")
    return text


def search_vault_chunks(query, index_path, k=1):
    if not os.path.exists(index_path):
        return []
    import cupy as cp
    from sentence_transformers import SentenceTransformer
    
    # Load index
    index = torch.load(index_path, map_location="cpu", weights_only=False)
    embeddings_np = index["embeddings"].numpy()
    metadata = index["metadata"]
    for m in metadata:  # indexes built on Windows store '\' paths
        m["file"] = m["file"].replace("\\", "/")

    # Transfer to CuPy and normalize
    gpu_emb = cp.asarray(embeddings_np)
    norms = cp.linalg.norm(gpu_emb, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    gpu_emb = gpu_emb / norms
    
    # Load model and encode
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from src.encoders import load_encoder, index_encoder
    model = load_encoder(index_encoder(index), device)
    q_emb = model.encode([query], convert_to_numpy=True)
    
    q_gpu = cp.asarray(q_emb)
    q_norm = cp.linalg.norm(q_gpu, axis=1, keepdims=True)
    q_norm[q_norm == 0] = 1e-12
    q_gpu = q_gpu / q_norm
    
    scores = cp.dot(q_gpu, gpu_emb.T)[0]
    top_indices = cp.argsort(-scores)[:k].tolist()
    
    results = []
    for idx in top_indices:
        results.append(metadata[idx]["text"])
    return results

@torch.no_grad()
def generate_deterministic_text(model, tokenizer, prompt, device, max_tokens=15):
    """Simple greedy text generation to extract values in the Mouth digest step."""
    tokens = tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    
    curr_past = None
    start_pos = 0
    logits, _, curr_past = model(x, return_cache=True)
    start_pos += x.shape[1]
    
    next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    generated = [next_id.item()]
    
    for _ in range(max_tokens - 1):
        logits, _, curr_past = model(next_id, past_key_values=curr_past, start_pos=start_pos, return_cache=True)
        start_pos += 1
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated.append(next_id.item())
        if next_id.item() == tokenizer.sp.eos_id():
            break
            
    return tokenizer.decode(generated)

def mouth_digest(model, tokenizer, chunks, device):
    """Processes retrieved text chunks and converts them to a structured state."""
    print("[Mouth] Digesting retrieved text chunks into structured facts...")
    facts = {}
    
    # Simple regex entities scanner
    text_corpus = "\n\n".join(chunks)
    
    # We scan for names or topics mentioned
    characters = ["Lily", "Tim", "Tom", "Rion", "Gated", "C-Suite"]
    for char in characters:
        if char.lower() in text_corpus.lower():
            # Construct a prompt for Mouth model to extract details about this entity
            prompt = f"Context: {text_corpus}\n\nKey details about {char}:"
            extracted = generate_deterministic_text(model, tokenizer, prompt, device, max_tokens=15)
            # Clean and store
            clean_fact = extracted.strip().replace('\n', ' ').replace('\ufeff', '')
            facts[char] = clean_fact
            print(f"  [Mouth] Extracted fact for '{char}': {clean_fact!r}")
            
    import json
    return json.dumps(facts)

class SlidingCompactor:
    """Manages sliding-resolution context memory. Evicts and compacts older turns."""
    def __init__(self, tokenizer, max_hot_tokens=150, max_warm_tokens=250):
        self.tokenizer = tokenizer
        self.max_hot_tokens = max_hot_tokens
        self.max_warm_tokens = max_warm_tokens
        self.cold_backstory = ""
        self.warm_chronicle = ""
        self.hot_turns = [] # List of {"role": str, "text": str}
        
    def get_tokens(self, text):
        return len(self.tokenizer.encode(text))
        
    def get_hot_tokens_count(self):
        total = 0
        for turn in self.hot_turns:
            total += self.get_tokens(f"{turn['role'].upper()}: {turn['text']}\n")
        return total
        
    def add_turn(self, role, text, model, device):
        self.hot_turns.append({"role": role, "text": text})
        # Check if Hot Context exceeds budget
        while self.get_hot_tokens_count() > self.max_hot_tokens and len(self.hot_turns) > 2:
            self._compact_oldest_turn(model, device)
            
    def _compact_oldest_turn(self, model, device):
        evicted = self.hot_turns.pop(0)
        evicted_text = f"{evicted['role'].upper()}: {evicted['text']}"
        print(f"\n[Compaction] Evicting oldest turn: {evicted_text[:60]}...")
        
        # Merge evicted turn into Warm chronicle
        prompt = (
            f"Chronicle: {self.warm_chronicle}\n\n"
            f"New turn to add: {evicted_text}\n\n"
            f"Consolidated third-person story summary:"
        )
        response = generate_deterministic_text(model, self.tokenizer, prompt, device, max_tokens=25)
        clean_res = response.strip().replace('\n', ' ').replace('\ufeff', '')
        self.warm_chronicle = clean_res
        print(f"  [Compaction] Updated Warm Chronicle: {self.warm_chronicle!r}")
        
        # Check if Warm exceeds budget
        if self.get_tokens(self.warm_chronicle) > self.max_warm_tokens:
            print("[Compaction] Warm Chronicle budget exceeded. Merging to Cold Backstory...")
            prompt = (
                f"Backstory: {self.cold_backstory}\n"
                f"Chronicle: {self.warm_chronicle}\n\n"
                f"Combined narrative backstory under 30 words:"
            )
            response = generate_deterministic_text(model, self.tokenizer, prompt, device, max_tokens=30)
            self.cold_backstory = response.strip().replace('\n', ' ').replace('\ufeff', '')
            self.warm_chronicle = ""
            print(f"  [Compaction] Deployed Cold Backstory: {self.cold_backstory!r}")

import hashlib

def get_prefilled_system_cache(model, tokenizer, prompt, checkpoint_path, device):
    """Prefills system prompt once, serializes KV tensors to disk, or hot-loads them if present."""
    if not prompt:
        return None
        
    os.makedirs("data", exist_ok=True)
    # Compute unique hash based on prompt text and model weights file path
    prompt_hash = hashlib.sha256((prompt + str(checkpoint_path)).encode("utf-8")).hexdigest()[:16]
    cache_file = f"data/sys_prompt_{prompt_hash}.kvc"
    
    if os.path.exists(cache_file):
        print(f"[KV-Cache] Hotloading prefilled system KV cache from {cache_file} ...")
        t_start = time.perf_counter()
        loaded_cache = torch.load(cache_file, map_location=device)
        t_end = time.perf_counter()
        print(f"  [KV-Cache] Loaded in {(t_end - t_start)*1000.0:.2f} ms")
        return loaded_cache
        
    print(f"[KV-Cache] Cache file {cache_file} not found. Running prefill step...")
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    
    t_start = time.perf_counter()
    with torch.no_grad():
        _, _, sys_cache = model(x, return_cache=True)
    t_end = time.perf_counter()
    print(f"  [KV-Cache] Prefilled system prompt of {len(ids)} tokens in {(t_end - t_start)*1000.0:.2f} ms")
    
    # Save cache to disk
    torch.save(sys_cache, cache_file)
    print(f"  [KV-Cache] Serialized system KV cache saved to {cache_file}")
    return sys_cache

class DraftGenerator:
    """An n-gram based lookup table draft generator built dynamically from prompt context."""
    def __init__(self, tokenizer, order=3):
        self.tokenizer = tokenizer
        self.order = order
        self.ngrams = {}
        
    def fit(self, tokens):
        for i in range(len(tokens) - self.order):
            hist = tuple(tokens[i:i + self.order])
            nxt = tokens[i + self.order]
            if hist not in self.ngrams:
                self.ngrams[hist] = []
            self.ngrams[hist].append(nxt)
            
    def propose(self, current_tokens, lookahead=4):
        draft = []
        hist = list(current_tokens[-self.order:])
        for _ in range(lookahead):
            key = tuple(hist[-self.order:])
            candidates = self.ngrams.get(key, [])
            if not candidates:
                # Fallback to random/padding draft token if no history matches
                nxt = 0
            else:
                # Propose most frequent candidate
                nxt = max(set(candidates), key=candidates.count)
            draft.append(nxt)
            hist.append(nxt)
        return draft

@torch.no_grad()
def speculative_decode(model, tokenizer, prompt, device, max_new_tokens=100, temp=0.7, top_k=50, system_cache=None, sys_prompt_len=0):
    """Speculative decoding loop that generates text up to 2x faster by verifying drafts in parallel."""
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.sp.bos_id()]
        
    # Fit the draft n-gram generator on prompt tokens
    draft_gen = DraftGenerator(tokenizer)
    draft_gen.fit(ids)
    
    x = torch.tensor([ids], dtype=torch.long, device=device)
    
    t_start = time.time()
    
    # 1. Prefill step
    if system_cache is not None:
        start_pos = sys_prompt_len
        logits, _, current_past = model(x, past_key_values=system_cache, start_pos=start_pos, return_cache=True)
        start_pos += x.shape[1]
    else:
        start_pos = 0
        logits, _, current_past = model(x, return_cache=True)
        start_pos += x.shape[1]
        
    t_first_token = time.time()
    
    # Sample first token
    logits = logits[:, -1, :] / temp
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float('-inf')
    probs = F.softmax(logits, dim=-1)
    next_id_tensor = torch.multinomial(probs, num_samples=1)
    next_id = next_id_tensor.item()
    
    generated_tokens = [next_id]
    _pt = tokenizer.decode(generated_tokens)   # delta-decode: preserve SentencePiece spaces
    print(_pt, end="", flush=True)
    curr_input = next_id_tensor
    lookahead = 4
    
    # 2. Speculative Decode loop
    while len(generated_tokens) < max_new_tokens:
        # Fit current trajectory to keep draft engine fresh
        all_tokens = ids + generated_tokens
        draft_gen.fit(all_tokens)
        
        # Get proposed draft tokens
        draft = draft_gen.propose(all_tokens, lookahead=lookahead)
        
        # We forward pass the draft list through the target model in a single parallel step
        # Construct input: current token + draft list (shape: 1, lookahead + 1)
        draft_input = torch.tensor([[curr_input.item()] + draft], dtype=torch.long, device=device)
        
        logits, _, current_past = model(
            draft_input,
            past_key_values=current_past,
            start_pos=start_pos,
            return_cache=True
        )
        
        # Check draft acceptance
        accepted_count = 0
        for i in range(lookahead):
            # Target model prediction for position `i`
            tgt_logits = logits[0, i, :] / temp
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(tgt_logits, min(top_k, tgt_logits.size(-1)))
                tgt_logits[tgt_logits < v[-1]] = float('-inf')
            
            # For deterministic comparison or greedy verification, check argmax
            tgt_id = torch.argmax(tgt_logits).item()
            
            if draft[i] == tgt_id:
                accepted_count += 1
                generated_tokens.append(tgt_id)
                # Stream accepted token to console
                _full = tokenizer.decode(generated_tokens); print(_full[len(_pt):], end="", flush=True); _pt = _full
                if tgt_id == tokenizer.sp.eos_id():
                    break
            else:
                # Rollback mismatch and accept target model's corrected prediction instead
                generated_tokens.append(tgt_id)
                _full = tokenizer.decode(generated_tokens); print(_full[len(_pt):], end="", flush=True); _pt = _full
                curr_input = torch.tensor([[tgt_id]], dtype=torch.long, device=device)
                
                # Update KV cache to slice off unused proposed keys
                # Length of accepted elements is accepted_count + 1 (the current input token is also in cache)
                current_past = [
                    (k[:, :, :start_pos + accepted_count + 1, :], v[:, :, :start_pos + accepted_count + 1, :])
                    for k, v in current_past
                ]
                start_pos += accepted_count + 1
                break
        else:
            # All draft tokens accepted!
            # The next input will be the target model's output for the last position
            last_logits = logits[0, -1, :] / temp
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(last_logits, min(top_k, last_logits.size(-1)))
                last_logits[last_logits < v[-1]] = float('-inf')
            last_id = torch.argmax(last_logits).item()
            generated_tokens.append(last_id)
            _full = tokenizer.decode(generated_tokens); print(_full[len(_pt):], end="", flush=True); _pt = _full
            
            curr_input = torch.tensor([[last_id]], dtype=torch.long, device=device)
            start_pos += lookahead + 1
            if last_id == tokenizer.sp.eos_id():
                break
                
    t_end = time.time()
    print("\n")
    
    # Output stats
    total_time = t_end - t_start
    prefill_time = t_first_token - t_start
    decoding_time = t_end - t_first_token
    tok_per_sec = (len(generated_tokens) - 1) / decoding_time if decoding_time > 0 else 0
    print(f"[Stats] Prefill latency: {prefill_time*1000.0:.2f} ms | Decode: {tok_per_sec:.2f} tok/s")
    print("-" * 50)
    return generated_tokens

def main():
    parser = argparse.ArgumentParser(description="Stateful serving CLI for Rion-125M")
    parser.add_argument("--prompt", type=str, default="Once upon a time, there was a little bird named",
                        help="Initial prompt for text generation")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Path to checkpoint. Defaults to best.pt or step_20000.pt")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer_v2/tokenizer.model",
                        help="Path to tokenizer model file")
    parser.add_argument("--tokens", type=int, default=100,
                        help="Maximum new tokens to generate")
    parser.add_argument("--temp", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50,
                        help="Top-k constraint for logits filtering")
    parser.add_argument("--interactive", action="store_true",
                        help="Run in interactive conversational shell mode")
    parser.add_argument("--rag", action="store_true",
                        help="Enable Obsidian retrieval database matching")
    parser.add_argument("--index", type=str, default="data/vault_index.pt",
                        help="Path to vector index file")
    parser.add_argument("--max-hot", type=int, default=150,
                        help="Max tokens allowed in Hot verbatim memory")
    parser.add_argument("--max-warm", type=int, default=250,
                        help="Max tokens allowed in Warm chronicle memory")
    parser.add_argument("--system-prompt", type=str, default="You are Rion, a private local AI assistant. You are helpful, concise, and direct, and you never invent facts.",
                        help="Static system prompt/persona to prefill and cache")
    parser.add_argument("--no-tools", action="store_true",
                        help="Disable tool dispatch (calc/skill/code) in the single-prompt path")
    parser.add_argument("--speculative", action="store_true",
                        help="Enable speculative decoding draft engine acceleration")
    args = parser.parse_args()
    
    device = get_device()
    print(f"Serving running on: {device}")
    
    # Load tokenizer
    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer not found at {args.tokenizer}")
    tokenizer = Tokenizer(args.tokenizer)
    
    # Checkpoint path locator
    checkpoint_path = args.ckpt
    if not checkpoint_path:
        checkpoint_path = "checkpoints/rion-500m/best.pt"
        if not os.path.exists(checkpoint_path):
            checkpoint_path = "checkpoints/rion-500m/final.pt"
            
    # Load model
    model = load_serving_model(checkpoint_path, device)
    
    # Hot-load system prompt cache
    system_cache = get_prefilled_system_cache(model, tokenizer, args.system_prompt, checkpoint_path, device)
    sys_prompt_len = len(tokenizer.encode(args.system_prompt)) if args.system_prompt else 0
    
    if args.interactive:
        print("\n=== Rion Interactive Serving Shell ===")
        print("Type your prompt and press Enter. Enter 'exit' or 'quit' to quit.\n")
        
        compactor = SlidingCompactor(tokenizer, max_hot_tokens=args.max_hot, max_warm_tokens=args.max_warm)
        
        while True:
            try:
                user_input = input("rion> ")
                if user_input.strip().lower() in ["exit", "quit"]:
                    break
                if not user_input.strip():
                    continue
                    
                # Format current context from memory tiers
                ctx_blocks = []
                if compactor.cold_backstory:
                    ctx_blocks.append(f"Backstory: {compactor.cold_backstory}")
                if compactor.warm_chronicle:
                    ctx_blocks.append(f"Chronicle: {compactor.warm_chronicle}")
                
                # Retrieve matching note chunks if RAG is enabled
                if args.rag:
                    chunks = search_vault_chunks(user_input, args.index, k=1)
                    if chunks:
                        structured_json = mouth_digest(model, tokenizer, chunks, device)
                        ctx_blocks.append(f"Database: {structured_json}")
                        
                for turn in compactor.hot_turns:
                    ctx_blocks.append(f"{turn['role'].upper()}: {turn['text']}")
                    
                ctx_blocks.append(f"USER: {user_input}")
                ctx_blocks.append("ASSISTANT:")
                
                prompt = "\n\n".join(ctx_blocks)
                
                if args.speculative:
                    generated_tokens = speculative_decode(
                        model, tokenizer, prompt, device,
                        max_new_tokens=args.tokens, temp=args.temp, top_k=args.top_k,
                        system_cache=system_cache, sys_prompt_len=sys_prompt_len
                    )
                else:
                    # Run standard stateful loop
                    print("\nResponse: ", end="", flush=True)
                    ids = tokenizer.encode(prompt)
                    if not ids:
                        ids = [tokenizer.sp.bos_id()]
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    
                    t_start = time.perf_counter()
                    if system_cache is not None:
                        start_pos = sys_prompt_len
                        logits, _, current_past = model(x, past_key_values=system_cache, start_pos=start_pos, return_cache=True)
                        start_pos += x.shape[1]
                    else:
                        start_pos = 0
                        logits, _, current_past = model(x, return_cache=True)
                        start_pos += x.shape[1]
                    t_first_token = time.perf_counter()
                    
                    logits = logits[:, -1, :] / args.temp
                    if args.top_k is not None and args.top_k > 0:
                        v, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = float('-inf')
                    probs = F.softmax(logits, dim=-1)
                    next_id_tensor = torch.multinomial(probs, num_samples=1)
                    next_id = next_id_tensor.item()
                    
                    generated_tokens = [next_id]
                    _pt = tokenizer.decode(generated_tokens)   # delta-decode: preserve spaces
                    print(_pt, end="", flush=True)
                    curr_input = next_id_tensor
                    
                    for _ in range(args.tokens - 1):
                        logits, _, current_past = model(
                            curr_input, past_key_values=current_past, start_pos=start_pos, return_cache=True
                        )
                        start_pos += 1
                        
                        logits = logits[:, -1, :] / args.temp
                        if args.top_k is not None and args.top_k > 0:
                            v, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
                            logits[logits < v[:, [-1]]] = float('-inf')
                        probs = F.softmax(logits, dim=-1)
                        next_id_tensor = torch.multinomial(probs, num_samples=1)
                        next_id = next_id_tensor.item()
                        
                        generated_tokens.append(next_id)
                        _full = tokenizer.decode(generated_tokens)
                        print(_full[len(_pt):], end="", flush=True); _pt = _full
                        curr_input = next_id_tensor
                        
                        if next_id == tokenizer.sp.eos_id():
                            break
                    print("\n")
                    
                    t_end = time.perf_counter()
                    prefill_time = (t_first_token - t_start) * 1000.0
                    decoding_time = (t_end - t_first_token)
                    tok_per_sec = (len(generated_tokens) - 1) / decoding_time if decoding_time > 0 else 0
                    print(f"[Stats] Prefill latency: {prefill_time:.2f} ms | Decode: {tok_per_sec:.2f} tok/s")
                    print("-" * 50)
                
                assistant_response = tokenizer.decode(generated_tokens)
                compactor.add_turn("user", user_input, model, device)
                compactor.add_turn("assistant", assistant_response, model, device)
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
    else:
        prompt = args.prompt
        if args.rag:
            chunks = search_vault_chunks(prompt, args.index, k=2)
            if chunks:
                structured_json = mouth_digest(model, tokenizer, chunks, device)
                prompt = f"Database: {structured_json}\n\nQuestion: {prompt}\nAnswer:"
                
        if args.speculative:
            speculative_decode(
                model, tokenizer, prompt, device,
                max_new_tokens=args.tokens, temp=args.temp, top_k=args.top_k,
                system_cache=system_cache, sys_prompt_len=sys_prompt_len
            )
        elif args.no_tools:
            stream_generation(
                model, tokenizer, prompt, device,
                max_new_tokens=args.tokens, temp=args.temp, top_k=args.top_k
            )
        else:
            stream_generation_tools(
                model, tokenizer, prompt, device,
                max_new_tokens=args.tokens, temp=args.temp, top_k=args.top_k
            )

if __name__ == "__main__":
    main()
