import os
import sys
import json
import argparse
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Terminal ANSI escape codes for rich department coloring
COLOR_RESET = "\033[0m"
COLOR_CEO = "\033[94m"      # Light Blue
COLOR_CTO = "\033[92m"      # Light Green
COLOR_CFO = "\033[96m"      # Light Cyan
COLOR_CMO = "\033[95m"      # Light Magenta
COLOR_BOARD = "\033[93m"    # Yellow
COLOR_ALERT = "\033[91m"    # Red / Caution
COLOR_SUCCESS = "\033[92;1m" # Bold Green

class SharedProjectBoard:
    """
    The central, thread-safe asynchronous communication channel (.rion/internal/workspace.json).
    All departments read and write exclusively to this board to prevent direct coordination overhead.
    """
    def __init__(self, board_path: Path):
        self.path = board_path
        self.state = {
            "task_goal": "",
            "board_state": "INIT",
            "cfo_variables": {
                "history_notes": [],
                "relevant_vault_files": []
            },
            "cto_deliverables": {
                "source_code_path": None,
                "compile_success": False,
                "attempts": 0
            },
            "cmo_deliverables": {
                "user_documentation": None
            },
            "ceo_verifications": {
                "layer_a_checks": [],
                "critique_feedback": []
            }
        }
        self.save()

    def load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.state = json.load(f)
            except Exception as e:
                print(f"{COLOR_ALERT}[BOARD ERROR] Failed to load workspace board: {e}{COLOR_RESET}")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            print(f"{COLOR_ALERT}[BOARD ERROR] Failed to save workspace board: {e}{COLOR_RESET}")

    def log_state(self, message: str, color: str = COLOR_BOARD):
        timestamp = time.strftime("%H:%M:%S")
        print(f"{color}[{timestamp}] {message}{COLOR_RESET}")

    def update_field(self, section: str, key: str, value=None):
        self.load()
        if value is None:
            # Flat field: key is actually the value
            self.state[section] = key
        else:
            # Nested dictionary field
            if section not in self.state or not isinstance(self.state[section], dict):
                self.state[section] = {}
            self.state[section][key] = value
        self.save()


class Agent:
    def __init__(self, role: str, system_prompt: str, color: str):
        self.role = role
        self.system_prompt = system_prompt
        self.color = color

    def log(self, message: str, color: Optional[str] = None):
        timestamp = time.strftime("%H:%M:%S")
        use_color = color or self.color
        print(f"{use_color}[{self.role} - {timestamp}] {message}{COLOR_RESET}")


def call_ollama(endpoint: str, model: str, system_prompt: str, user_prompt: str) -> Optional[str]:
    """Call the local Ollama instance via standard REST API."""
    import requests
    url = f"{endpoint}/api/generate"
    payload = {
        "model": model,
        "prompt": f"System: {system_prompt}\n\nUser: {user_prompt}",
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 1024
        }
    }
    try:
        resp = requests.post(url, json=payload, timeout=90)
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
    except Exception as e:
        print(f"{COLOR_ALERT}[LLM ERROR] HTTP request failed: {e}{COLOR_RESET}")
    return None


def run_csuite(mode: str, n: int, sandbox_dir: Path):
    board_path = sandbox_dir / "workspace.json"
    board = SharedProjectBoard(board_path)

    # 1. Initialize Agents
    ceo = Agent("CEO", "You are the Parent Model and strategic coordinator. You design plans, delegate sub-tasks, and run Layer A validations.", COLOR_CEO)
    cfo = Agent("CFO", "You are the Memory Subagent. You retrieve archives from Cold Storage, extract key details, and write clean variable parameters.", COLOR_CFO)
    cto = Agent("CTO", "You are the Coder Subagent. You implement clean Python modules and repair them based on compiler feedback.", COLOR_CTO)
    cmo = Agent("CMO", "You are the Writer Subagent. You format user-facing documentation and explain engineering deliverables.", COLOR_CMO)

    board.log_state("Initializing Shared Project Board...", COLOR_BOARD)
    board.update_field("task_goal", f"Implement Fibonacci sequence up to N={n}, execute unit tests, and generate user documentation.")
    board.update_field("board_state", "PLANNING")

    # ─────────────────────────────────────────────────────────────────────────────
    # STEP 1: CFO (Memory Retrieval)
    # ─────────────────────────────────────────────────────────────────────────────
    board.update_field("board_state", "MEM_RETRIEVAL")
    cfo.log("Retrieving memory archives related to Fibonacci algorithms...")
    
    if mode == "live":
        # Load environment configurations if available
        # Simple env loading
        env_model = "Fermi/Cydonia-24B-v4.3-heretic-vision:Q4_K_M"
        env_endpoint = "http://localhost:11434"
        if Path(".env").exists():
            for line in Path(".env").read_text(encoding="utf-8").splitlines():
                if line.startswith("LLM_MODEL="):
                    env_model = line.split("=", 1)[1].strip()
                if line.startswith("LLM_ENDPOINT="):
                    env_endpoint = line.split("=", 1)[1].strip()

        user_prompt = "Querying Cold Memory for any past Fibonacci implementations. Return a brief summary of algorithms and constraints."
        response = call_ollama(env_endpoint, env_model, cfo.system_prompt, user_prompt)
        if response:
            notes = [response]
        else:
            notes = ["No historical implementations found. Recommending iterative calculation over recursive due to stack depth limits."]
    else:
        # Mock mode response
        time.sleep(1.5)
        notes = [
            "Cold memory contains standard recursive and iterative Fibonacci patterns.",
            "Iterative method is strongly recommended for Rion to maintain O(N) complexity and avoid recursion overhead."
        ]

    cfo.log(f"Memory search complete. Found {len(notes)} records. Writing variables to Board.")
    board.update_field("cfo_variables", "history_notes", notes)
    board.update_field("cfo_variables", "relevant_vault_files", ["vault/math/fibonacci.md"])

    # ─────────────────────────────────────────────────────────────────────────────
    # STEP 2: CTO - First Attempt (Buggy Code Delivery)
    # ─────────────────────────────────────────────────────────────────────────────
    board.update_field("board_state", "DEVELOPMENT_1")
    cto.log("Reading memory guidance from Board. Starting code generation...")
    
    target_code_path = sandbox_dir / "fibonacci.py"
    
    if mode == "live":
        env_model = "Fermi/Cydonia-24B-v4.3-heretic-vision:Q4_K_M"
        env_endpoint = "http://localhost:11434"
        # Make CTO produce buggy code or compile live
        # For simplicity, we can do mock bug generation first to demonstrate error loops
        time.sleep(1.0)

    # We deliberately output a script with a syntax error to demonstrate CEO's "smack on the wrist" feedback loop.
    buggy_code = f"""# Fibonacci calculation up to N={n}
# First attempt (with deliberate syntax error)

def calculate_fibonacci(n: int):
    if n < 0:
        return []
    if n == 0:
        return [0]
    
    sequence = [0, 1]
    # Deliberate logical limit bug (stops 1 short)
    for i in range(2, n):
        sequence.append(sequence[-1] + sequence[-2])
    return sequence

# Syntax Error: Missing closing parenthesis on print
print("Calculated sequence:", calculate_fibonacci({n})
"""
    
    cto.log("Writing code to temporary sandbox directory...")
    target_code_path.write_text(buggy_code, encoding="utf-8")
    board.update_field("cto_deliverables", "source_code_path", str(target_code_path))
    board.update_field("cto_deliverables", "attempts", 1)

    # ─────────────────────────────────────────────────────────────────────────────
    # STEP 3: CEO - Layer A Verification & Correction Feedback
    # ─────────────────────────────────────────────────────────────────────────────
    board.update_field("board_state", "VERIFICATION_1")
    ceo.log("CTO posted code path. Initiating Layer A programmatic verification...")
    time.sleep(1.5)

    # Execute code in subprocess to verify compilation/runtime stability
    try:
        res = subprocess.run(
            [sys.executable, str(target_code_path)],
            capture_output=True,
            text=True,
            timeout=5
        )
        if res.returncode == 0:
            ceo.log("Layer A Verification: PASSED", COLOR_SUCCESS)
            verified = True
            error_msg = ""
        else:
            ceo.log("Layer A Verification: FAILED (Exit Code != 0)", COLOR_ALERT)
            print(f"{COLOR_ALERT}--- SUBPROCESS STDERR ---\n{res.stderr.strip()}\n-------------------------{COLOR_RESET}")
            verified = False
            error_msg = res.stderr.strip()
    except Exception as e:
        ceo.log(f"Subprocess execution error: {e}", COLOR_ALERT)
        verified = False
        error_msg = str(e)

    if not verified:
        ceo.log("Writing error correction directives and 'smack on the wrist' log to Project Board...")
        board.update_field("ceo_verifications", "layer_a_checks", ["FAILED_SYNTAX_ERROR"])
        board.update_field("ceo_verifications", "critique_feedback", [error_msg])
        board.update_field("board_state", "CTO_CORRECTION")

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 4: CTO - Correction Phase
        # ─────────────────────────────────────────────────────────────────────────────
        cto.log("Alert received from CEO. Reading error logs from Board...")
        time.sleep(1.5)
        cto.log("Analyzing stack trace: closing parenthesis syntax error located. Fixing sequence range limit.")
        
        fixed_code = f"""# Fibonacci calculation up to N={n}
# Corrected second attempt

def calculate_fibonacci(n: int):
    if n < 0:
        return []
    if n == 0:
        return [0]
    
    sequence = [0, 1]
    # Fixed range limit: now goes up to n inclusive
    for i in range(2, n + 1):
        sequence.append(sequence[-1] + sequence[-2])
    return sequence

if __name__ == "__main__":
    result = calculate_fibonacci({n})
    print(f"Fibonacci Sequence up to {n}: {{result}}")
"""
        cto.log("Writing corrected script to sandbox...")
        target_code_path.write_text(fixed_code, encoding="utf-8")
        board.update_field("cto_deliverables", "attempts", 2)

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 5: CEO - Second Verification
        # ─────────────────────────────────────────────────────────────────────────────
        board.update_field("board_state", "VERIFICATION_2")
        ceo.log("CTO committed corrected code. Re-running Layer A check...")
        time.sleep(1.5)
        
        try:
            res = subprocess.run(
                [sys.executable, str(target_code_path)],
                capture_output=True,
                text=True,
                timeout=5
            )
            if res.returncode == 0:
                ceo.log(f"Layer A Verification: PASSED", COLOR_SUCCESS)
                print(f"{COLOR_SUCCESS}--- SUBPROCESS OUTPUT ---\n{res.stdout.strip()}\n-------------------------{COLOR_RESET}")
                verified = True
                board.update_field("cto_deliverables", "compile_success", True)
                board.update_field("ceo_verifications", "layer_a_checks", ["PASSED_COMPILATION"])
            else:
                ceo.log("Layer A Verification: FAILED AGAIN", COLOR_ALERT)
                verified = False
        except Exception as e:
            ceo.log(f"Execution error: {e}", COLOR_ALERT)
            verified = False

    # ─────────────────────────────────────────────────────────────────────────────
    # STEP 6: CMO - Documentation Drafting
    # ─────────────────────────────────────────────────────────────────────────────
    if verified:
        board.update_field("board_state", "DOCUMENTATION")
        cmo.log("Code is verified and stable. Fetching source code details to draft user notes...")
        time.sleep(1.5)
        
        doc = f"""# Fibonacci Library Documentation
This library provides a stable, O(N) iterative implementation of the Fibonacci sequence, optimized to fit within the memory and performance bounds of the Rion environment.

## API Usage
```python
from fibonacci import calculate_fibonacci

# Returns the sequence up to step {n}
sequence = calculate_fibonacci({n})
print(sequence)
```

## Computational Complexity
* Time Complexity: O(N)
* Space Complexity: O(N)
"""
        cmo.log("Writing documentation deliverable to Board.")
        board.update_field("cmo_deliverables", "user_documentation", doc)
        board.update_field("board_state", "COMPLETED")

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 7: CEO - Final Wrap Up
        # ─────────────────────────────────────────────────────────────────────────────
        ceo.log("C-Suite workflow completed successfully.", COLOR_SUCCESS)
        print(f"\n{COLOR_SUCCESS}=== FINAL USER DOCUMENTATION ===\n{doc}================================{COLOR_RESET}\n")
    else:
        board.update_field("board_state", "ERROR")
        ceo.log("Escalation failed: Code remains unverified. Ending process.", COLOR_ALERT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rion C-Suite Design Prototype Simulator")
    parser.path = Path(__file__).resolve()
    parser.add_argument("--mode", type=str, choices=["live", "mock"], default="mock",
                        help="Execution mode (live queries Ollama, mock runs simulated inputs)")
    parser.add_argument("-n", type=int, default=10, help="Fibonacci target limit")
    args = parser.parse_args()

    sandbox_dir = Path("C:/Programs/rion/scratch/csuite_sandbox")
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{COLOR_BOARD}=====================================================================")
    print(f"   Rion C-Suite Multi-Agent Design Prototype Simulation ({args.mode.upper()} Mode)")
    print(f"====================================================================={COLOR_RESET}\n")

    run_csuite(args.mode, args.n, sandbox_dir)
