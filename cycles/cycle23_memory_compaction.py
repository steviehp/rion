import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Align python path to import src.tokenizer
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenizer import BPETokenizer

# Console color escape codes
COLOR_RESET = "\033[0m"
COLOR_HOT = "\033[91;1m"      # Bold Red (verbatim active)
COLOR_WARM = "\033[93m"       # Yellow (dense summary)
COLOR_COLD = "\033[94m"       # Blue (archived backstory)
COLOR_INFO = "\033[96m"       # Cyan
COLOR_ALERT = "\033[91m"      # Red Alert
COLOR_SUCCESS = "\033[92;1m"  # Bold Green

# Pre-authored mock turns of a Cyberpunk RPG game for the simulation
SIMULATED_TURNS = [
    {"role": "player", "text": "I wake up in my messy apartment in Kabuki and check my burner phone for jobs."},
    {"role": "gm", "text": "Your phone displays a message from a fixer named Dexter DeShawn. He needs a decker for a heist at the Konpeki Plaza. Reward is 5000 eddies. [QUEST_UPDATE: The Heist]"},
    {"role": "player", "text": "I accept Dexter's job and grab my Unity pistol and neural link adapter from the desk."},
    {"role": "gm", "text": "You slide the Unity pistol [ITEM_ADD: Unity Pistol] into your holster and pack the adapter. You head down to the street where a black cab is waiting. [EDDIES: -10]"},
    {"role": "player", "text": "I get into the cab and tell the AI driver to take me to the Afterlife club to meet Dexter."},
    {"role": "gm", "text": "The cab navigates through the neon rain of Night City. You arrive at the Afterlife club. Inside, Dexter is sitting in a dark booth smoking a cigar. [LOCATION: Afterlife]"},
    {"role": "player", "text": "I sit down with Dexter, order a Johnny Silverhand drink, and ask about the details of the heist."},
    {"role": "gm", "text": "Dexter slides a datashard across the table. 'We are stealing the Relic from Yorinobu Arasaka's penthouse,' he says. 'It is corporate grade tech.'"},
    {"role": "player", "text": "I slot the datashard into my neural link to scan the security layout of Yorinobu's suite."},
    {"role": "gm", "text": "The shard uploads blueprints. You see high-security turrets and a penthouse vault. Your neural link spikes [HP_SUB: 5] due to heavy encryption, but you decrypt it. [XP: +100]"},
    {"role": "player", "text": "I tell Dexter I can disable the vault lock remotely if he gets me close enough to the server room."},
    {"role": "gm", "text": "Dexter grins, puffing smoke. 'That's what I wanted to hear. We move tonight. Buy whatever implants you need.' He advances you money. [EDDIES: +1000]"},
    {"role": "player", "text": "I visit a local ripperdoc named Viktor Vector to install a Bioscanner implant."},
    {"role": "gm", "text": "Viktor works on your eyes. You now have a Bioscanner [ITEM_ADD: Bioscanner] showing target health and vitals in your HUD. [EDDIES: -800]"},
    {"role": "player", "text": "I test the Bioscanner on a street thug outside the clinic to see if it works."},
    {"role": "gm", "text": "The scanner HUD lights up, displaying: 'Threat Level: Medium | HP 80/80 | Neural implants: None'. The thug notices you staring and growls."},
]


class SlidingCompactor:
    """
    Manages sliding-resolution context memory.
    Compacts older verbatim turns into a single Warm summary string,
    and compacts Warm summaries into a single Cold backstory string.
    """
    def __init__(self, tokenizer: BPETokenizer, max_hot_tokens: int = 150, max_warm_tokens: int = 250):
        self.tokenizer = tokenizer
        self.max_hot_tokens = max_hot_tokens
        self.max_warm_tokens = max_warm_tokens
        
        # Memory tiers
        self.cold_backstory: str = ""       # Consolidated oldest history
        self.warm_chronicle: str = ""       # Consolidated middle history
        self.hot_turns: List[Dict[str, str]] = []  # Verbatim recent turns

    def get_tokens_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def get_hot_tokens_count(self) -> int:
        total = 0
        for turn in self.hot_turns:
            total += self.get_tokens_count(f"{turn['role'].upper()}: {turn['text']}\n")
        return total

    def add_turn(self, role: str, text: str, mode: str, env_endpoint: str = "", env_model: str = ""):
        self.hot_turns.append({"role": role, "text": text})
        print(f"{COLOR_HOT}[HOT TURN ADDED] {role.upper()}: {text[:80]}... ({self.get_tokens_count(text)} tokens){COLOR_RESET}")
        
        # Check if Hot Context exceeds budget
        while self.get_hot_tokens_count() > self.max_hot_tokens and len(self.hot_turns) > 2:
            self._compact_oldest_turn(mode, env_endpoint, env_model)

    def _call_ollama_summarizer(self, endpoint: str, model: str, system: str, prompt: str) -> str:
        import requests
        url = f"{endpoint}/api/generate"
        payload = {
            "model": model,
            "prompt": f"System: {system}\n\nUser: {prompt}",
            "stream": False,
            "options": {"temperature": 0.2}
        }
        try:
            resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 200:
                return resp.json().get("response", "").strip()
        except Exception as e:
            print(f"{COLOR_ALERT}[LLM ERROR] Compaction API call failed: {e}{COLOR_RESET}")
        return ""

    def _compact_oldest_turn(self, mode: str, env_endpoint: str = "", env_model: str = ""):
        # Evict oldest turn
        evicted = self.hot_turns.pop(0)
        evicted_text = f"{evicted['role'].upper()}: {evicted['text']}"
        
        print(f"\n{COLOR_INFO}[COMPACTION TRIGGERED] Hot context exceeds {self.max_hot_tokens} tokens. Evicting oldest turn: '{evicted_text[:50]}...'{COLOR_RESET}")
        
        # 1. Merge Evicted Turn into Warm Chronicle
        if mode == "live":
            system_prompt = (
                "You are the CFO Memory Compaction subagent. Your job is to merge a new evicted turn into the existing "
                "Warm Chronicle string. Output a single consolidated, chronological third-person narrative paragraph. "
                "Preserve all specific names, quest flags, stats, and item additions exactly. Do NOT add preamble or meta-commentary."
            )
            user_prompt = f"Existing Chronicle:\n{self.warm_chronicle}\n\nNew Evicted Turn:\n{evicted_text}\n\nGenerate the updated Chronicle:"
            response = self._call_ollama_summarizer(env_endpoint, env_model, system_prompt, user_prompt)
            if response:
                self.warm_chronicle = response
            else:
                self.warm_chronicle += f"\n- {evicted_text}"
        else:
            # Mock mode: simulate incremental narration merging
            time.sleep(1.0)
            # Create a simple concatenated narrative representation for mock simulation
            if not self.warm_chronicle:
                self.warm_chronicle = f"The story began when the player character woke up in Kabuki."
            else:
                self.warm_chronicle += f" Soon after, the player character made a move: {evicted['text']}"
        
        print(f"{COLOR_WARM}[WARM CHRONICLE UPDATED] Size: {self.get_tokens_count(self.warm_chronicle)} tokens.{COLOR_RESET}")
        print(f"{COLOR_WARM}Chronicle: {self.warm_chronicle[:140]}...{COLOR_RESET}")

        # 2. Check if Warm Chronicle exceeds its budget
        if self.get_tokens_count(self.warm_chronicle) > self.max_warm_tokens:
            self._compact_warm_to_cold(mode, env_endpoint, env_model)

    def _compact_warm_to_cold(self, mode: str, env_endpoint: str = "", env_model: str = ""):
        print(f"\n{COLOR_ALERT}[DEEP COMPACTION] Warm Chronicle exceeds {self.max_warm_tokens} tokens. Consolidating into Cold Backstory...{COLOR_RESET}")
        
        if mode == "live":
            system_prompt = (
                "You are the CFO Memory Compaction subagent. Your job is to condense the detailed Warm Chronicle "
                "and merge it with the existing Cold Backstory. Output a single highly compressed backstory paragraph "
                "detailing the sequence of events. Retain all crucial character names, items acquired, and quest statuses. "
                "Keep the word count under 100 words."
            )
            user_prompt = f"Existing Backstory:\n{self.cold_backstory}\n\nWarm Chronicle to Compactor:\n{self.warm_chronicle}\n\nGenerate the new consolidated Backstory:"
            response = self._call_ollama_summarizer(env_endpoint, env_model, system_prompt, user_prompt)
            if response:
                self.cold_backstory = response
            else:
                self.cold_backstory = f"Backstory consolidated: {self.warm_chronicle[:150]}"
        else:
            # Mock consolidation
            time.sleep(1.0)
            self.cold_backstory = (
                "Backstory: V accepted Dexter DeShawn's 5000-eddie heist at Konpeki Plaza, acquired a Unity Pistol, "
                "and traveled to the Afterlife club to meet Dexter."
            )
        
        # Clear/reset Warm Chronicle to start fresh
        self.warm_chronicle = "The story progresses in Night City."
        print(f"{COLOR_COLD}[COLD BACKSTORY DEPLOYED] Size: {self.get_tokens_count(self.cold_backstory)} tokens.{COLOR_RESET}")
        print(f"{COLOR_COLD}Backstory: {self.cold_backstory}{COLOR_RESET}")


def main():
    parser = argparse.ArgumentParser(description="Cycle 23 Hardcore Memory Compaction Simulator")
    parser.add_argument("--mode", type=str, choices=["live", "mock"], default="mock",
                        help="Execution mode (live queries Ollama, mock simulates compaction)")
    parser.add_argument("--max-hot", type=int, default=120, help="Max tokens allowed in Hot verbatim memory")
    parser.add_argument("--max-warm", type=int, default=220, help="Max tokens allowed in Warm chronicle memory")
    args = parser.parse_args()

    # Fit a BPE Tokenizer on the simulated text corpus to get realistic token boundaries
    print("Fitting Byte Pair Encoding Tokenizer on text corpus...")
    corpus = "\n".join(t["text"] for t in SIMULATED_TURNS) + " "
    tokenizer = BPETokenizer()
    tokenizer.fit(corpus, 64) # Vocabulary size 64 for testing

    compactor = SlidingCompactor(tokenizer, max_hot_tokens=args.max_hot, max_warm_tokens=args.max_warm)

    env_model = "Fermi/Cydonia-24B-v4.3-heretic-vision:Q4_K_M"
    env_endpoint = "http://localhost:11434"
    if args.mode == "live" and Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("LLM_MODEL="):
                env_model = line.split("=", 1)[1].strip()
            if line.startswith("LLM_ENDPOINT="):
                env_endpoint = line.split("=", 1)[1].strip()

    print(f"\n{COLOR_INFO}=====================================================================")
    print(f"   Cycle 23 Hardcore Memory Compaction Simulation ({args.mode.upper()} Mode)")
    print(f"   Max Hot: {args.max_hot} tokens | Max Warm: {args.max_warm} tokens")
    print(f"====================================================================={COLOR_RESET}\n")

    # Run simulated dialogue turns
    for idx, turn in enumerate(SIMULATED_TURNS):
        print(f"\n--- Turn {idx + 1} ---")
        compactor.add_turn(
            role=turn["role"],
            text=turn["text"],
            mode=args.mode,
            env_endpoint=env_endpoint,
            env_model=env_model
        )
        # Visual spacer
        time.sleep(0.3)

    # Print final state
    print(f"\n{COLOR_SUCCESS}=====================================================================")
    print("   FINAL COMPACTED CHRONICLE STATE")
    print(f"====================================================================={COLOR_RESET}")
    print(f"{COLOR_COLD}COLD BACKSTORY ({compactor.get_tokens_count(compactor.cold_backstory)} tokens):{COLOR_RESET}")
    print(f"  {compactor.cold_backstory or '(None)'}\n")
    print(f"{COLOR_WARM}WARM CHRONICLE ({compactor.get_tokens_count(compactor.warm_chronicle)} tokens):{COLOR_RESET}")
    print(f"  {compactor.warm_chronicle or '(None)'}\n")
    
    hot_text_blocks = []
    for turn in compactor.hot_turns:
        hot_text_blocks.append(f"  - {turn['role'].upper()}: {turn['text']}")
    hot_str = "\n".join(hot_text_blocks)
    print(f"{COLOR_HOT}HOT VERBATIM CONTEXT ({compactor.get_hot_tokens_count()} tokens):{COLOR_RESET}")
    print(f"{hot_str}\n")


if __name__ == "__main__":
    main()
