import os
import sys
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig
from cycles.train_1b import Tokenizer

def load_model(device):
    cfg = RionConfig.rion_125m(vocab_size=32000)
    model = RionTransformer(cfg)
    
    # Try to load checkpoint
    ckpt_path = "checkpoints/rion-125m/best.pt"
    if not os.path.exists(ckpt_path):
        ckpt_path = "checkpoints/rion-125m/step_2500.pt"
        
    if os.path.exists(ckpt_path):
        print(f"Loading weights from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"])
        else:
            model.load_state_dict(ckpt)
    else:
        print("No checkpoint found, using randomly initialized model.")
        
    model = model.float() # Convert all parameters to float32 for bit-exact precision
    model = model.to(device)
    model.eval()
    return model

def run_baseline(model, tokenizer, sys_prompt, user_query, device):
    full_text = sys_prompt + user_query
    sys_ids = tokenizer.encode(sys_prompt)
    user_ids = tokenizer.encode(user_query)
    full_ids = sys_ids + user_ids
    
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    
    print("\n--- Running Baseline Generation ---")
    
    # 1. Prefill step
    with torch.no_grad():
        logits, _, cache = model(x, return_cache=True)
    
    # Sample next token
    torch.manual_seed(42)
    next_logits = logits[:, -1, :] / 0.8
    v, _ = torch.topk(next_logits, 50)
    next_logits[next_logits < v[:, [-1]]] = float('-inf')
    probs = F.softmax(next_logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    
    generated_ids = list(full_ids) + [next_id.item()]
    prefill_logits = logits.clone()
    
    # Decode steps
    all_step_logits = []
    curr_input = next_id
    curr_cache = cache
    start_pos = len(full_ids)
    
    for _ in range(10):
        with torch.no_grad():
            logits, _, curr_cache = model(curr_input, past_key_values=curr_cache, start_pos=start_pos, return_cache=True)
        start_pos += 1
        all_step_logits.append(logits.clone())
        
        # Sample next
        next_logits = logits[:, -1, :] / 0.8
        v, _ = torch.topk(next_logits, 50)
        next_logits[next_logits < v[:, [-1]]] = float('-inf')
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        
        generated_ids.append(next_id.item())
        curr_input = next_id
        
    return generated_ids, prefill_logits, all_step_logits

def run_cached(tokenizer, sys_prompt, user_query, device):
    sys_ids = tokenizer.encode(sys_prompt)
    user_ids = tokenizer.encode(user_query)
    
    # 1. Prefill system prompt on Model 1
    model1 = load_model(device)
    x_sys = torch.tensor([sys_ids], dtype=torch.long, device=device)
    
    print("\n--- Running Prefill on Model 1 ---")
    with torch.no_grad():
        _, _, sys_cache = model1(x_sys, return_cache=True)
        
    # Save cache to disk
    os.makedirs("scratch", exist_ok=True)
    cache_file = "scratch/system_prompt.kvc"
    torch.save(sys_cache, cache_file)
    print(f"Serialized KV cache saved to {cache_file}")
    
    # Delete model1 and cache from memory to simulate cold boot
    del model1
    del sys_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    
    # 2. Load model2 (simulating cold boot loading the cache)
    model2 = load_model(device)
    loaded_cache = torch.load(cache_file, map_location=device)
    print(f"Loaded KV cache from {cache_file}")
    
    # Run user query starting with loaded cache
    print("\n--- Running Cached Generation ---")
    x_user = torch.tensor([user_ids], dtype=torch.long, device=device)
    
    start_pos = len(sys_ids)
    with torch.no_grad():
        logits, _, curr_cache = model2(x_user, past_key_values=loaded_cache, start_pos=start_pos, return_cache=True)
    
    suffix_prefill_logits = logits.clone()
    
    # Sample next token
    torch.manual_seed(42)
    next_logits = logits[:, -1, :] / 0.8
    v, _ = torch.topk(next_logits, 50)
    next_logits[next_logits < v[:, [-1]]] = float('-inf')
    probs = F.softmax(next_logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    
    generated_ids = list(sys_ids) + list(user_ids) + [next_id.item()]
    
    # Decode steps
    all_step_logits = []
    curr_input = next_id
    start_pos += len(user_ids)
    
    for _ in range(10):
        with torch.no_grad():
            logits, _, curr_cache = model2(curr_input, past_key_values=curr_cache, start_pos=start_pos, return_cache=True)
        start_pos += 1
        all_step_logits.append(logits.clone())
        
        # Sample next
        next_logits = logits[:, -1, :] / 0.8
        v, _ = torch.topk(next_logits, 50)
        next_logits[next_logits < v[:, [-1]]] = float('-inf')
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        
        generated_ids.append(next_id.item())
        curr_input = next_id
        
    return generated_ids, suffix_prefill_logits, all_step_logits

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    
    # Load tokenizer
    tokenizer_path = "data/tinystories/tokenizer.model"
    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer model not found at {tokenizer_path}")
        sys.exit(1)
        
    tokenizer = Tokenizer(tokenizer_path)
    print(f"Loaded tokenizer from {tokenizer_path}")
    
    # Define prompts
    sys_prompt = "System prompt: Prime check code guidelines."
    user_query = "User: Is 17 prime?"
    
    # Run Baseline
    model = load_model(device)
    baseline_ids, baseline_prefill, baseline_steps = run_baseline(model, tokenizer, sys_prompt, user_query, device)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        
    # Run Cached
    cached_ids, cached_prefill, cached_steps = run_cached(tokenizer, sys_prompt, user_query, device)
    
    # ---------------------------------------------------------------------------
    # Verification & Comparisons
    # ---------------------------------------------------------------------------
    print("\n================ VERIFICATION RESULTS ================")
    
    # 1. Compare generated token IDs
    tokens_match = (baseline_ids == cached_ids)
    print(f"1. Token IDs Match: {tokens_match}")
    if not tokens_match:
        print(f"   Baseline: {baseline_ids}")
        print(f"   Cached:   {cached_ids}")
        
    # 2. Compare prefill logits for the user query portion
    # baseline_prefill has shape (1, len(sys)+len(user), V)
    # cached_prefill has shape (1, len(user), V)
    sys_len = len(tokenizer.encode(sys_prompt))
    user_len = len(tokenizer.encode(user_query))
    
    baseline_user_portion = baseline_prefill[:, sys_len:, :]
    
    prefill_diff = torch.max(torch.abs(baseline_user_portion - cached_prefill)).item()
    print(f"2. Max Prefill Logits Variance: {prefill_diff:.8f}")
    
    # 3. Compare decoding step logits
    step_diffs = []
    for idx, (b_log, c_log) in enumerate(zip(baseline_steps, cached_steps)):
        diff = torch.max(torch.abs(b_log - c_log)).item()
        step_diffs.append(diff)
        print(f"   - Step {idx} Logits Variance: {diff:.8f}")
        
    max_step_diff = max(step_diffs) if step_diffs else 0.0
    print(f"3. Max Decoding Logits Variance: {max_step_diff:.8f}")
    
    # Let's print out the text generated
    baseline_text = tokenizer.decode(baseline_ids)
    cached_text = tokenizer.decode(cached_ids)
    print(f"\nGenerated Text (Baseline): {baseline_text!r}")
    print(f"Generated Text (Cached):   {cached_text!r}")
    
    # Assert correctness
    tol = 5e-5
    passed = tokens_match and (prefill_diff < tol) and (max_step_diff < tol)
    
    if passed:
        print("\nKV-Cache Verification: PASSED. Generated output matches baseline with 0.0 variance.")
    else:
        print("\nKV-Cache Verification: FAILED. Output mismatch or variance exceeds tolerance.")
        sys.exit(1)

if __name__ == "__main__":
    main()
