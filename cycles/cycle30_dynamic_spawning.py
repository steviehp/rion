"""
cycle30_dynamic_spawning.py  --  Cycle 30: Dynamic Subagent Spawning & Hiring Engine

Simulates a labor-market-style multi-agent environment where roles and prompt
parameters are generated dynamically on-the-fly, verified, and saved to a local
employee directory for future re-hiring.
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path

# Color escape codes for logs
COLOR_RESET = "\033[0m"
COLOR_PARENT = "\033[94m"   # Blue (Rion Parent/CEO)
COLOR_AGENT = "\033[92m"    # Green (Spawned Subagent)
COLOR_BOARD = "\033[93m"    # Yellow (Hiring Board)
COLOR_ALERT = "\033[91m"    # Red (Warning/Error)
COLOR_SUCCESS = "\033[92;1m" # Bold Green (Passed)

class HiringManager:
    """Manages the employee directory, task matching, and card serialization."""
    def __init__(self, employees_dir: Path):
        self.employees_dir = employees_dir
        self.employees_dir.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str):
        timestamp = time.strftime("%H:%M:%S")
        print(f"{COLOR_BOARD}[HIRING BOARD - {timestamp}] {msg}{COLOR_RESET}")

    def find_best_employee(self, task_description: str, threshold: float = 0.3) -> tuple[dict, float]:
        """Scans the directory and matches task description to keywords (Jaccard similarity)."""
        stop_words = {"the", "of", "and", "a", "it", "to", "in", "is", "for", "with", "name", "use", "write", "code", "it"}
        task_words = set(task_description.lower().replace(".", "").replace(",", "").split())
        task_words = task_words.difference(stop_words)
        
        best_card = None
        best_score = 0.0

        for filepath in self.employees_dir.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    card = json.load(f)
                keywords = set(card.get("keywords", []))
                keywords = keywords.difference(stop_words)
                
                # Compute Jaccard Similarity: Intersection / Union
                intersection = task_words.intersection(keywords)
                union = task_words.union(keywords)
                score = len(intersection) / len(union) if union else 0.0
                
                if score > best_score:
                    best_score = score
                    best_card = card
            except Exception as e:
                self.log(f"Error reading card {filepath.name}: {e}")

        if best_card and best_score >= threshold:
            return best_card, best_score
        return None, best_score

    def create_employee_profile(self, role_name: str, system_prompt: str, keywords: list[str], assertions: dict) -> dict:
        """Constructs a new employee profile card."""
        card = {
            "role": role_name,
            "system_prompt": system_prompt,
            "keywords": keywords,
            "assertions": assertions,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hires_count": 0
        }
        return card

    def save_employee_card(self, card: dict):
        filename = f"{card['role'].lower().replace(' ', '_')}.json"
        filepath = self.employees_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(card, f, indent=2)
        self.log(f"New employee profile card registered & saved to: {filepath.name}")


class ParentModelOrchestrator:
    """The Parent Model (Rion) managing task coordination and validation."""
    def __init__(self, sandbox_dir: Path):
        self.sandbox_dir = sandbox_dir
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.manager = HiringManager(sandbox_dir / "employees")

    def log(self, msg: str, color: str = COLOR_PARENT):
        timestamp = time.strftime("%H:%M:%S")
        print(f"{color}[PARENT CORE - {timestamp}] {msg}{COLOR_RESET}")

    def run_turn(self, turn_num: int, user_request: str):
        print(f"\n{COLOR_BOARD}=====================================================================")
        print(f"   STARTING TURN {turn_num} | Request: '{user_request}'")
        print(f"====================================================================={COLOR_RESET}")

        # 1. Check if employee already exists in archives
        self.manager.log("Searching employee archives for suitable candidate...")
        time.sleep(0.5)
        card, score = self.manager.find_best_employee(user_request)

        if card:
            self.manager.log(f"Match found! Re-hiring '{card['role']}' (Keyword match score: {score:.2f})")
            card["hires_count"] += 1
            self.manager.save_employee_card(card) # increment count
        else:
            self.manager.log(f"No active profiles matched. (Highest score: {score:.2f}). Drafting new role specifications...")
            time.sleep(1.0)
            
            # Dynamically formulate system prompt & assertions (Simulating Rion's backward design)
            if "factors" in user_request.lower() or "prime" in user_request.lower():
                role_name = "PrimeFactorSpecialist"
                system_prompt = (
                    "You are the PrimeFactorSpecialist. Write a Python function named compute_prime_factors "
                    "that accepts an integer val and returns a list of its prime factors. "
                    "Include type annotations and a docstring."
                )
                keywords = ["factor", "factors", "prime", "math", "division", "compute"]
                assertions = {
                    "function_name": "compute_prime_factors",
                    "verify_value": 42,
                    "expected_output": [2, 3, 7]
                }
                card = self.manager.create_employee_profile(role_name, system_prompt, keywords, assertions)
                self.log(f"Dynamic Role formulated: '{role_name}'")
                self.log(f"Verification assertions set: return compute_prime_factors({assertions['verify_value']}) == {assertions['expected_output']}")
            else:
                self.log("Unknown task domain.")
                sys.exit(1)

        # 2. Spawn Subagent & Execute
        script_path = self.sandbox_dir / "factor_script.py"
        
        # Turn 1: Simulating writing a buggy script first, then fixing it
        if turn_num == 1:
            self.log(f"Spawning '{card['role']}' worker thread. Running execution...")
            time.sleep(0.5)
            
            # Subagent writes buggy script on Attempt 1 (unclosed parenthesis on print)
            print(f"{COLOR_AGENT}[{card['role']} - {time.strftime('%H:%M:%S')}] Writing script to sandbox...")
            buggy_code = """# Dynamic factoring library
def compute_prime_factors(val: int) -> list[int]:
    \"\"\"Calculate prime factors of an integer.\"\"\"
    factors = []
    d = 2
    while val > 1:
        while val % d == 0:
            factors.append(d)
            val //= d
        d += 1
        if d * d > val:
            if val > 1:
                factors.append(val)
                break
    return factors

print("Factors of 42:", compute_prime_factors(42) # Buggy missing closing parenthesis
"""
            script_path.write_text(buggy_code, encoding="utf-8")
            
            # Parent checks code in subprocess (Layer A validation)
            self.log("Running compilation check on factor_script.py...")
            res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
            
            if res.returncode != 0:
                self.log(f"Compilation Check: FAILED (Exit Code {res.returncode}). Writing error trace back to agent.", COLOR_ALERT)
                print(f"{COLOR_ALERT}--- ERROR TRACE ---{res.stderr.strip()}{COLOR_RESET}")
                time.sleep(1.0)
                
                # Subagent corrects error based on feedback
                print(f"{COLOR_AGENT}[{card['role']} - {time.strftime('%H:%M:%S')}] Alert received. Adjusting unclosed parenthesis...")
                fixed_code = """# Dynamic factoring library
def compute_prime_factors(val: int) -> list[int]:
    \"\"\"Calculate prime factors of an integer.\"\"\"
    factors = []
    d = 2
    while val > 1:
        while val % d == 0:
            factors.append(d)
            val //= d
        d += 1
        if d * d > val:
            if val > 1:
                factors.append(val)
                break
    return factors

if __name__ == "__main__":
    print(f"Factors: {compute_prime_factors(42)}")
"""
                script_path.write_text(fixed_code, encoding="utf-8")
                time.sleep(0.5)

            # Re-running verification
            self.log("Re-verifying corrected script...")
            res2 = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
            if res2.returncode == 0:
                self.log("Compilation Check: PASSED", COLOR_SUCCESS)
                
                # Import dynamically to verify assertions
                sys.path.append(str(self.sandbox_dir))
                try:
                    import factor_script
                    import importlib
                    importlib.reload(factor_script)
                    
                    # Run functional test
                    func = getattr(factor_script, card["assertions"]["function_name"])
                    out_val = func(card["assertions"]["verify_value"])
                    
                    if out_val == card["assertions"]["expected_output"]:
                        self.log(f"Semantic Check: PASSED | Function returned correct factors: {out_val}", COLOR_SUCCESS)
                        # Save card to archives
                        self.manager.save_employee_card(card)
                        self.log("Turn 1 execution: SUCCESS", COLOR_SUCCESS)
                    else:
                        self.log(f"Semantic Check: FAILED (expected {card['assertions']['expected_output']}, got {out_val})", COLOR_ALERT)
                        sys.exit(1)
                except Exception as e:
                    self.log(f"Validation import error: {e}", COLOR_ALERT)
                    sys.exit(1)

        # Turn 2: Re-hired agent runs cleanly first time on a new input
        elif turn_num == 2:
            self.log(f"Spawning re-hired '{card['role']}' worker thread. Processing factoring 105...")
            time.sleep(0.5)
            
            # The re-hired agent generates the script for 105
            print(f"{COLOR_AGENT}[{card['role']} - {time.strftime('%H:%M:%S')}] Executing with loaded parameters...")
            code_105 = """# Dynamic factoring library - Re-hired run
def compute_prime_factors(val: int) -> list[int]:
    \"\"\"Calculate prime factors of an integer.\"\"\"
    factors = []
    d = 2
    while val > 1:
        while val % d == 0:
            factors.append(d)
            val //= d
        d += 1
        if d * d > val:
            if val > 1:
                factors.append(val)
                break
    return factors

if __name__ == "__main__":
    print(f"Factors of 105: {compute_prime_factors(105)}")
"""
            script_path.write_text(code_105, encoding="utf-8")
            
            # Run checks
            self.log("Running compilation check on factor_script.py...")
            res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
            if res.returncode == 0:
                self.log("Compilation Check: PASSED", COLOR_SUCCESS)
                
                # Verify output programmatically
                sys.path.append(str(self.sandbox_dir))
                import factor_script
                import importlib
                importlib.reload(factor_script)
                
                func = getattr(factor_script, card["assertions"]["function_name"])
                out_val = func(105)
                
                if out_val == [3, 5, 7]:
                    self.log(f"Semantic Check: PASSED | Function returned correct factors for 105: {out_val}", COLOR_SUCCESS)
                    self.log("Turn 2 execution: SUCCESS", COLOR_SUCCESS)
                else:
                    self.log(f"Semantic Check: FAILED (expected [3, 5, 7], got {out_val})", COLOR_ALERT)
                    sys.exit(1)


def main():
    sandbox_dir = Path("C:/Programs/rion/scratch/dynamic_sandbox")
    
    # Clean old registry cards to test from scratch
    reg_card = sandbox_dir / "employees" / "primefactorspecialist.json"
    if reg_card.exists():
        reg_card.unlink()
        
    print(f"\n{COLOR_BOARD}=====================================================================")
    print("   Rion Cycle 30: Dynamic Subagent Spawning & Hiring Engine Simulation")
    print(f"====================================================================={COLOR_RESET}\n")

    orch = ParentModelOrchestrator(sandbox_dir)
    
    # Turn 1: User requests factoring 42. Expect dynamic hiring and card compilation.
    orch.run_turn(1, "Compute the prime factors of 42. Name it compute_prime_factors. Use type annotations and docstring.")
    
    # Turn 2: User requests factoring 105. Expect card search and agent re-hiring.
    orch.run_turn(2, "Compute the prime factors of 105. Write the code.")

    # Verification final check
    reg_exists = reg_card.exists()
    if reg_exists:
        try:
            with open(reg_card, "r") as f:
                card_data = json.load(f)
            hired_twice = card_data.get("hires_count") == 1
        except Exception:
            hired_twice = False
    else:
        hired_twice = False

    passed = reg_exists and hired_twice
    print(f"\n{COLOR_SUCCESS}=====================================================================")
    print("   FINAL VERIFICATION RESULTS")
    print(f"====================================================================={COLOR_RESET}")
    print(f"  - Card registered in registry: {reg_exists}")
    print(f"  - Re-hired log counter incremented: {hired_twice}")
    
    if passed:
        print(f"\n{COLOR_SUCCESS}Cycle 30 Dynamic Subagent Spawning: PASSED.{COLOR_RESET}\n")
    else:
        print(f"\n{COLOR_ALERT}Cycle 30 Dynamic Subagent Spawning: FAILED.{COLOR_RESET}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
