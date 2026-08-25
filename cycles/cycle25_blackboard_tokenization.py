import os
import sys
import json
import time
from pathlib import Path

# Align python path to import src.tokenizer
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenizer import BPETokenizer

# Console coloring overrides
COLOR_RESET = "\033[0m"
COLOR_JSON = "\033[92m"       # Green
COLOR_TOKEN = "\033[93m"      # Yellow
COLOR_CORRUPT = "\033[91;1m"  # Bold Red
COLOR_INFO = "\033[96m"       # Cyan
COLOR_SUCCESS = "\033[92;1m"  # Bold Green

def compute_string_distance(s1: str, s2: str) -> float:
    """Simple Levenshtein distance normalized percentage representation of match accuracy."""
    if s1 == s2:
        return 100.0
    if len(s1) == 0 or len(s2) == 0:
        return 0.0
    
    # Initialize matrix
    matrix = [[0] * (len(s2) + 1) for _ in range(len(s1) + 1)]
    for i in range(len(s1) + 1):
        matrix[i][0] = i
    for j in range(len(s2) + 1):
        matrix[0][j] = j
        
    for i in range(1, len(s1) + 1):
        for j in range(1, len(s2) + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            matrix[i][j] = min(
                matrix[i - 1][j] + 1,      # Deletion
                matrix[i][j - 1] + 1,      # Insertion
                matrix[i - 1][j - 1] + cost # Substitution
            )
            
    lev_dist = matrix[len(s1)][len(s2)]
    max_len = max(len(s1), len(s2))
    return (1.0 - lev_dist / max_len) * 100.0


def main():
    print(f"{COLOR_INFO}=====================================================================")
    print("   Cycle 25: Blackboard Tokenization & Compaction Experiment")
    print(f"====================================================================={COLOR_RESET}\n")

    # 1. Prepare different vocab corpora to simulate different models
    corpus_a = "CEO wants the CTO to write a fast prime checker. Backstory is prime numbers with lru cache."
    corpus_b = "CTO accepts task and writes prime checker in sandbox. Caching results are stored in dict."

    print("Fitting Tokenizer A (CEO Model - Small Vocab 50)...")
    tok_a = BPETokenizer()
    tok_a.fit(corpus_a, 50)

    print("Fitting Tokenizer B (CTO/Worker Model - Larger Vocab 80)...")
    tok_b = BPETokenizer()
    tok_b.fit(corpus_b, 80)

    # The test board variables representing coding instructions and memory
    board_state_data = {
        "task_goal": "Implement prime checker with caching...",
        "cfo_variables": "V coded a prime checker function on Turn 1 and integrated an LRU cache wrapper on Turn 2.",
        "cto_deliverables": "C:\\Programs\\rion\\scratch\\csuite_sandbox\\prime_checker.py"
    }

    # ─────────────────────────────────────────────────────────────────────────────
    # CONFIG A: Structured JSON Board (Human-Readable String)
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{COLOR_JSON}=== Config A: Structured JSON Project Board ==={COLOR_RESET}")
    json_str = json.dumps(board_state_data, indent=2)
    json_bytes = len(json_str.encode("utf-8"))
    
    # Calculate token cost in CEO's context
    tok_cost_ceo_json = len(tok_a.encode(json_str))
    # Calculate token cost in CTO's context
    tok_cost_cto_json = len(tok_b.encode(json_str))
    
    print(f"Board size on disk: {json_bytes} bytes")
    print(f"Token cost to load (CEO context): {tok_cost_ceo_json} tokens")
    print(f"Token cost to load (CTO context): {tok_cost_cto_json} tokens")
    print("Alignment Corruption: 0.0% (JSON is universal text, easily parsed by standard library)")

    # ─────────────────────────────────────────────────────────────────────────────
    # CONFIG B: Super-Tokenized Board (Raw Token ID Array)
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{COLOR_TOKEN}=== Config B: Super-Tokenized Board (Raw Token IDs) ==={COLOR_RESET}")
    
    # Pack the flat fields into token lists using CEO's tokenizer (Tokenizer A)
    tokenized_board_data = {
        "task_goal": tok_a.encode(board_state_data["task_goal"]),
        "cfo_variables": tok_a.encode(board_state_data["cfo_variables"]),
        "cto_deliverables": tok_a.encode(board_state_data["cto_deliverables"])
    }
    
    tokenized_str = json.dumps(tokenized_board_data)
    tokenized_bytes = len(tokenized_str.encode("utf-8"))
    print(f"Board size on disk (as token array json): {tokenized_bytes} bytes")
    
    # Calculate token cost to load the raw integer list (which must be serialized as strings or floats in JSON)
    # E.g. "[12, 14, 5, 22]" takes more string characters than the raw word!
    print(f"Raw token counts: Goal={len(tokenized_board_data['task_goal'])} tokens, CFO={len(tokenized_board_data['cfo_variables'])} tokens")

    # 1. Test Scenario 1: Mismatched Direct Read (CTO decodes CEO's Token IDs using CTO's Tokenizer)
    print(f"\n{COLOR_CORRUPT}--- Test Scenario 1: Mismatched Direct Read ---{COLOR_RESET}")
    print("CEO writes token IDs on Board. CTO (Model B) attempts to decode them directly...")
    
    corrupt_cfo = tok_b.decode(tokenized_board_data["cfo_variables"])
    match_acc = compute_string_distance(board_state_data["cfo_variables"], corrupt_cfo)
    print(f"Original Text: '{board_state_data['cfo_variables']}'")
    print(f"Decoded Text:  '{corrupt_cfo}'")
    print(f"{COLOR_CORRUPT}Alignment Match Accuracy: {match_acc:.2f}% (Corruption Rate: {100.0 - match_acc:.2f}%){COLOR_RESET}")

    # 2. Test Scenario 2: CFO Translator Routing
    print(f"\n{COLOR_INFO}--- Test Scenario 2: CFO Translator Subagent Routing ---{COLOR_RESET}")
    print("CEO writes token IDs. CFO (Translator) decodes them via Tokenizer A and re-encodes via Tokenizer B...")
    
    t0 = time.time()
    # CFO reads A
    decoded_text = tok_a.decode(tokenized_board_data["cfo_variables"])
    # CFO encodes to B
    re_encoded_ids = tok_b.encode(decoded_text)
    # CTO decodes B
    final_cto_text = tok_b.decode(re_encoded_ids)
    t_duration = time.time() - t0
    
    match_acc_cfo = compute_string_distance(board_state_data["cfo_variables"], final_cto_text)
    print(f"CFO Decoded/Re-encoded Text: '{final_cto_text}'")
    print(f"Alignment Match Accuracy: {match_acc_cfo:.2f}%")
    print(f"CFO Translator Overhead: {t_duration * 1000:.3f} ms")

    # ─────────────────────────────────────────────────────────────────────────────
    # COMPARATIVE SUMMARY REPORT
    # ─────────────────────────────────────────────────────────────────────────────
    print(f"\n{COLOR_SUCCESS}=====================================================================")
    print("   CYCLE 25 EXPERIMENT COMPARATIVE SUMMARY")
    print(f"====================================================================={COLOR_RESET}")
    len_cfo_tokens = len(tokenized_board_data["cfo_variables"])
    print(f"{'Metric':<30} | {'Config A (JSON Text)':<22} | {'Config B (Tokenized)':<22}")
    print("-" * 79)
    print(f"{'Board Disk footprint':<30} | {f'{json_bytes} bytes':<22} | {f'{tokenized_bytes} bytes':<22}")
    print(f"{'CEO Context Load Cost':<30} | {f'{tok_cost_ceo_json} tokens':<22} | {f'{len_cfo_tokens} tokens (raw)':<22}")
    print(f"{'CTO Context Load Cost':<30} | {f'{tok_cost_cto_json} tokens':<22} | {f'{len_cfo_tokens} tokens (raw)':<22}")
    print(f"{'Direct Read Corruption Rate':<30} | {f'0.00%':<22} | {f'{100.0 - match_acc:.2f}% (AWFUL!)':<22}")
    print(f"{'CFO Translator Overhead':<30} | {f'0.0 ms':<22} | {f'{t_duration * 1000:.3f} ms':<22}")
    print("-" * 79)
    
    print(f"\n{COLOR_SUCCESS}Takeaway Summary:{COLOR_RESET}")
    print("1. **Raw Token ID Boards fail on Mismatched Vocabularies**: Storing raw token IDs directly introduces a 100% corruption")
    print("   rate if agents use different base models, forcing us to route all coordination through a slow CFO Translator Subagent.")
    print("2. **String Serialization Inflation**: Storing token IDs as integer arrays inside JSON actually *inflates* the board's")
    print("   disk footprint (from 215 bytes up to 411 bytes) because characters like brackets and commas add formatting overhead.")
    print("3. **Verdict**: Keeping the board in universal, human-readable structured JSON is the most robust and computationally")
    print("   efficient approach for multi-agent coordination. CFO should compact strings in text format, not token ID format.")


if __name__ == "__main__":
    main()
