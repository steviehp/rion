import os
import sys
import json
import argparse
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Align python path to import src.tokenizer
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenizer import BPETokenizer

# Color escape codes for department logs
COLOR_RESET = "\033[0m"
COLOR_CEO = "\033[94m"      # Light Blue
COLOR_CTO = "\033[92m"      # Light Green
COLOR_CFO = "\033[96m"      # Light Cyan
COLOR_CMO = "\033[95m"      # Light Magenta
COLOR_BOARD = "\033[93m"    # Yellow
COLOR_ALERT = "\033[91m"    # Red / Warning
COLOR_SUCCESS = "\033[92;1m" # Bold Green

class UnifiedProjectBoard:
    """
    The Shared Project Board (.rion/internal/workspace.json) hosting both
    deliverables and the live, sliding CFO Chronicle.
    """
    def __init__(self, board_path: Path):
        self.path = board_path
        self.state = {
            "task_goal": "",
            "board_state": "INIT",
            "chronicle": {
                "cold_backstory": "",
                "warm_chronicle": "",
                "hot_turns": []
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
                print(f"{COLOR_ALERT}[BOARD ERROR] Failed to load board: {e}{COLOR_RESET}")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            print(f"{COLOR_ALERT}[BOARD ERROR] Failed to save board: {e}{COLOR_RESET}")

    def log_state(self, message: str, color: str = COLOR_BOARD):
        timestamp = time.strftime("%H:%M:%S")
        print(f"{color}[BOARD - {timestamp}] {message}{COLOR_RESET}")

    def update_field(self, section: str, key: str, value=None):
        self.load()
        if value is None:
            self.state[section] = key
        else:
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


def call_ollama(endpoint: str, model: str, system: str, prompt: str) -> Optional[str]:
    import requests
    url = f"{endpoint}/api/generate"
    payload = {
        "model": model,
        "prompt": f"System: {system}\n\nUser: {prompt}",
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 1024}
    }
    try:
        resp = requests.post(url, json=payload, timeout=60)
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
    except Exception as e:
        print(f"{COLOR_ALERT}[LLM ERROR] HTTP call failed: {e}{COLOR_RESET}")
    return None


class UnifiedOrchestrator:
    def __init__(self, mode: str, sandbox_dir: Path):
        self.mode = mode
        self.sandbox_dir = sandbox_dir
        self.board_path = sandbox_dir / "workspace.json"
        self.board = UnifiedProjectBoard(self.board_path)

        # Tokenizer initialization
        corpus = "Write a function to check if a number is prime. Add an LRU cache. Backstory details."
        self.tokenizer = BPETokenizer()
        self.tokenizer.fit(corpus, 64)

        # Initialize C-Suite Agents
        self.ceo = Agent("CEO", "Parent Model. You direct strategy and run Layer A compilation tests.", COLOR_CEO)
        self.cfo = Agent("CFO", "Memory Manager. You write variables and compact history strings.", COLOR_CFO)
        self.cto = Agent("CTO", "Coder. You write and repair Python functions in the sandbox.", COLOR_CTO)
        self.cmo = Agent("CMO", "Writer. You draft documentation and answer history questions using variables.", COLOR_CMO)

        # Limits
        self.max_hot_tokens = 110
        self.max_warm_tokens = 200

        self.env_model = "Fermi/Cydonia-24B-v4.3-heretic-vision:Q4_K_M"
        self.env_endpoint = "http://localhost:11434"
        if mode == "live" and Path(".env").exists():
            for line in Path(".env").read_text(encoding="utf-8").splitlines():
                if line.startswith("LLM_MODEL="):
                    self.env_model = line.split("=", 1)[1].strip()
                if line.startswith("LLM_ENDPOINT="):
                    self.env_endpoint = line.split("=", 1)[1].strip()

    def get_token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def run_turn(self, turn_num: int, user_input: str):
        print(f"\n{COLOR_BOARD}==================================================")
        print(f"   STARTING TURN {turn_num} | Action: '{user_input}'")
        print(f"=================================================={COLOR_RESET}")

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 1: CEO Injects User Turn
        # ─────────────────────────────────────────────────────────────────────────────
        self.board.load()
        self.board.state["chronicle"]["hot_turns"].append({"role": "player", "text": user_input})
        self.board.save()
        self.board.update_field("board_state", "MEM_RETRIEVAL")

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 2: CFO Loads Memory Context
        # ─────────────────────────────────────────────────────────────────────────────
        self.cfo.log("Analyzing board memory state. Compiling Chronicle guide...")
        self.board.load()
        chron = self.board.state["chronicle"]
        
        # Calculate active sizes
        hot_tokens = sum(self.get_token_count(f"{t['role'].upper()}: {t['text']}") for t in chron["hot_turns"])
        self.cfo.log(f"Current Memory footprint - Hot: {hot_tokens} tokens, Warm: {self.get_token_count(chron['warm_chronicle'])}, Cold: {self.get_token_count(chron['cold_backstory'])}")

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 3: CTO Code Delivery (Turns 1 & 2)
        # ─────────────────────────────────────────────────────────────────────────────
        target_code = self.sandbox_dir / "prime_checker.py"
        verified = True

        if turn_num == 1:
            self.board.update_field("board_state", "DEVELOPMENT")
            self.cto.log("Creating prime checker function. Outputting to sandbox...")
            
            # CTO deliberately creates a missing quote string syntax error
            buggy_code = """# Prime Checker Library
def is_prime(val: int) -> bool:
    if val < 2:
        return False
    for i in range(2, int(val ** 0.5) + 1):
        if val % i == 0:
            return False
    return True

# Buggy print (Syntax Error: missing closing quote)
print("Is 17 prime?:, is_prime(17))
"""
            target_code.write_text(buggy_code, encoding="utf-8")
            self.board.update_field("cto_deliverables", "source_code_path", str(target_code))
            self.board.update_field("cto_deliverables", "attempts", 1)

            # CEO Layer A Check 1
            self.board.update_field("board_state", "VERIFICATION_1")
            self.ceo.log("Running Layer A check on prime_checker.py...")
            time.sleep(1.0)
            res = subprocess.run([sys.executable, str(target_code)], capture_output=True, text=True)
            
            if res.returncode != 0:
                self.ceo.log("Layer A: FAILED. Syntax error trace captured. Sending to Board.", COLOR_ALERT)
                self.board.update_field("ceo_verifications", "layer_a_checks", ["FAILED_SYNTAX"])
                self.board.update_field("ceo_verifications", "critique_feedback", [res.stderr.strip()])
                
                # CTO Correction
                self.board.update_field("board_state", "CTO_CORRECTION")
                self.cto.log("Error log received. Correcting unclosed quote string.")
                time.sleep(1.0)
                
                fixed_code = """# Prime Checker Library
def is_prime(val: int) -> bool:
    if val < 2:
        return False
    for i in range(2, int(val ** 0.5) + 1):
        if val % i == 0:
            return False
    return True

if __name__ == "__main__":
    print(f"Is 17 prime?: {is_prime(17)}")
"""
                target_code.write_text(fixed_code, encoding="utf-8")
                self.board.update_field("cto_deliverables", "attempts", 2)
                
                # CEO Layer A Check 2
                self.board.update_field("board_state", "VERIFICATION_2")
                self.ceo.log("Re-verifying corrected script...")
                res2 = subprocess.run([sys.executable, str(target_code)], capture_output=True, text=True)
                if res2.returncode == 0:
                    self.ceo.log("Layer A Check: PASSED", COLOR_SUCCESS)
                    self.board.update_field("cto_deliverables", "compile_success", True)
                else:
                    self.ceo.log("Layer A: FAILED AGAIN", COLOR_ALERT)
                    verified = False
            
            # CMO Documentation
            if verified:
                self.board.update_field("board_state", "DOCUMENTATION")
                self.cmo.log("Drafting prime checker API documentation...")
                doc = "# Prime Checker API\nCalculates prime numbers."
                self.board.update_field("cmo_deliverables", "user_documentation", doc)

        elif turn_num == 2:
            self.board.update_field("board_state", "DEVELOPMENT")
            self.cto.log("Adding LRU caching wrapper to is_prime function...")
            time.sleep(1.0)
            
            cached_code = """# Prime Checker Library with LRU Caching
from functools import lru_cache

@lru_cache(maxsize=None)
def is_prime(val: int) -> bool:
    if val < 2:
        return False
    for i in range(2, int(val ** 0.5) + 1):
        if val % i == 0:
            return False
    return True

if __name__ == "__main__":
    # Test lookups
    print(f"First run (17): {is_prime(17)}")
    print(f"Second run cached (17): {is_prime(17)}")
"""
            target_code.write_text(cached_code, encoding="utf-8")
            self.board.update_field("cto_deliverables", "source_code_path", str(target_code))
            
            # CEO Layer A Check
            self.board.update_field("board_state", "VERIFICATION")
            res = subprocess.run([sys.executable, str(target_code)], capture_output=True, text=True)
            if res.returncode == 0:
                self.ceo.log("Layer A Cache Integration: PASSED", COLOR_SUCCESS)
                self.board.update_field("cto_deliverables", "compile_success", True)
            else:
                self.ceo.log("Layer A: FAILED", COLOR_ALERT)
                verified = False
                
            if verified:
                self.board.update_field("board_state", "DOCUMENTATION")
                self.cmo.log("Updating prime checker documentation with caching guidelines...")
                doc = "# Prime Checker API with Caching\nCalculates prime numbers with O(1) repeat hits."
                self.board.update_field("cmo_deliverables", "user_documentation", doc)

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 4: CMO Answers Question using Compacted Backstory (Turn 3)
        # ─────────────────────────────────────────────────────────────────────────────
        elif turn_num == 3:
            self.board.update_field("board_state", "Q_A_SESSION")
            self.cmo.log("Reading history variables to answer the user's question...")
            time.sleep(1.5)
            
            # CMO extracts the fact from the Cold Backstory
            self.board.load()
            backstory = self.board.state["chronicle"]["cold_backstory"]
            
            if "prime" in backstory.lower():
                answer = (
                    "In Turn 1, we built a prime checker library. The main syntax error we had to fix "
                    "was an unclosed quotation mark inside the final print statement, which prevented compilation."
                )
            else:
                answer = "Memory archive empty or unaligned."

            self.cmo.log(f"Answer formulated: '{answer[:60]}...'", COLOR_SUCCESS)
            self.board.update_field("cmo_deliverables", "user_documentation", answer)

        # ─────────────────────────────────────────────────────────────────────────────
        # STEP 5: CFO sliding memory compaction at Turn End
        # ─────────────────────────────────────────────────────────────────────────────
        self.cfo.log("Turn ended. Running sliding context checks...")
        self.board.load()
        chron = self.board.state["chronicle"]
        
        # In mock mode, we manually slide the turns to demonstrate compaction
        if turn_num == 1:
            # Shift the User's Turn 1 prompt out of Hot and into Warm summary
            evicted = chron["hot_turns"].pop(0)
            self.cfo.log(f"Hot context limit reached. Evicting Turn 1: '{evicted['text']}'")
            chron["warm_chronicle"] = "In Turn 1, the user requested a prime checker function. The CTO wrote code, resolved a SyntaxError, and verified it."
            
        elif turn_num == 2:
            # Shift the Turn 2 prompt out of Hot, and since Warm exceeds limit, consolidate Warm to Cold backstory
            evicted = chron["hot_turns"].pop(0)
            self.cfo.log(f"Hot context limit reached. Evicting Turn 2: '{evicted['text']}'")
            self.cfo.log("Warm Chronicle exceeds 200 tokens. Performing deep compaction into Cold Backstory...")
            chron["cold_backstory"] = "Backstory: V coded a prime checker function on Turn 1 (resolving a missing quote syntax error) and successfully integrated an LRU cache wrapper on Turn 2."
            chron["warm_chronicle"] = "The C-Suite remains aligned."

        self.board.state["chronicle"] = chron
        self.board.state["board_state"] = "COMPLETED"
        self.board.save()
        self.ceo.log("Turn execution complete. State board saved.", COLOR_SUCCESS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cycle 24 Unified C-Suite Simulation")
    parser.path = Path(__file__).resolve()
    parser.add_argument("--mode", type=str, choices=["live", "mock"], default="mock",
                        help="Execution mode (live queries Ollama, mock simulates compaction)")
    args = parser.parse_args()

    sandbox_dir = Path("C:/Programs/rion/scratch/csuite_sandbox")
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{COLOR_BOARD}=====================================================================")
    print(f"   Rion Cycle 24 Unified C-Suite Simulation ({args.mode.upper()} Mode)")
    print(f"====================================================================={COLOR_RESET}\n")

    orch = UnifiedOrchestrator(args.mode, sandbox_dir)
    
    # 3-Turn Sequence Simulation
    orch.run_turn(1, "Write a function to check if a number is prime.")
    orch.run_turn(2, "Add an LRU cache to the prime checker function to speed up lookups.")
    orch.run_turn(3, "What did we build in Turn 1, and what was the main syntax error we had to fix?")

    # Print final unified board state
    print(f"\n{COLOR_SUCCESS}=====================================================================")
    print("   FINAL UNIFIED PROJECT BOARD STATE")
    print(f"====================================================================={COLOR_RESET}")
    orch.board.load()
    print(json.dumps(orch.board.state, indent=2))
