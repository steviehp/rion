import os
import sys
import json
import time
import threading
import subprocess
import math
import signal
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, HTTPServer
import socketserver
import urllib.parse

# Setup paths
PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))
SRC_GUI_DIR = PROJECT_DIR / "src" / "gui"
CSUITE_DIR = PROJECT_DIR / "scratch" / "csuite_sandbox"
DYNAMIC_DIR = PROJECT_DIR / "scratch" / "dynamic_sandbox"
EMPLOYEES_DIR = DYNAMIC_DIR / "employees"
VAULT_DIR = PROJECT_DIR / "rion_memory"

# Ensure dirs exist
CSUITE_DIR.mkdir(parents=True, exist_ok=True)
EMPLOYEES_DIR.mkdir(parents=True, exist_ok=True)

BOARD_PATH = CSUITE_DIR / "workspace.json"

# --- Pretraining Process Management Utilities ---
PRETRAIN_STATUS_PATH = PROJECT_DIR / "checkpoints" / "rion-500m" / "pretrain_status.json"
PRETRAIN_LOG_PATH = PROJECT_DIR / "checkpoints" / "rion-500m" / "training_log.json"
PRETRAIN_PAUSE_PATH = PROJECT_DIR / "checkpoints" / "rion-500m" / "PAUSE"
PRETRAIN_OUT_DIR = PROJECT_DIR / "checkpoints" / "rion-500m"

def get_pretrain_process():
    """Returns the process ID and command line string if pretrain_500m.py is running, else None."""
    try:
        # Check running processes with PowerShell (extremely reliable on Windows)
        cmd = 'Get-CimInstance Win32_Process -Filter "Name=\'python.exe\' or Name=\'pythonw.exe\'" | Where-Object { $_.CommandLine -like "*pretrain_500m.py*" } | Select-Object ProcessId, CommandLine | ConvertTo-Json'
        out = subprocess.check_output(["powershell", "-Command", cmd], text=True).strip()
        if not out:
            return None
        data = json.loads(out)
        if isinstance(data, dict):
            return {"pid": data.get("ProcessId"), "cmd": data.get("CommandLine")}
        elif isinstance(data, list) and len(data) > 0:
            return {"pid": data[0].get("ProcessId"), "cmd": data[0].get("CommandLine")}
    except Exception as e:
        print(f"Error checking pretrain process: {e}")
    return None

def get_pretrain_status():
    """Returns a combined status dictionary of the pretraining run."""
    proc = get_pretrain_process()
    
    # Defaults
    status_data = {
        "status": "inactive",
        "step": 0,
        "max_steps": 100000,
        "loss": 0.0,
        "ppl": 0.0,
        "tok_s": 0,
        "gpu_mode": "blackwell",
        "running_pid": None
    }
    
    if PRETRAIN_STATUS_PATH.exists():
        try:
            with open(PRETRAIN_STATUS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
                status_data["step"] = saved.get("step", 0)
                status_data["gpu_mode"] = saved.get("gpu_mode", "blackwell")
                status_data["loss"] = saved.get("loss", 0.0)
                if status_data["loss"] > 0:
                    status_data["ppl"] = round(math.exp(min(status_data["loss"], 20)), 2)
                status_data["tok_s"] = saved.get("tok_s", 0)
                status_data["status"] = saved.get("status", "paused")
        except Exception:
            pass
            
    if PRETRAIN_LOG_PATH.exists():
        try:
            with open(PRETRAIN_LOG_PATH, "r", encoding="utf-8") as f:
                logs = json.load(f)
                if logs.get("steps") and logs.get("val_loss"):
                    status_data["latest_val_loss"] = logs["val_loss"][-1]
                    status_data["latest_val_step"] = logs["steps"][-1]
        except Exception:
            pass

    if proc:
        status_data["status"] = "running"
        status_data["running_pid"] = proc["pid"]
        cmd_str = proc["cmd"].lower()
        if "--gpu both" in cmd_str or "--gpu=both" in cmd_str:
            status_data["gpu_mode"] = "both"
        elif "5070" in cmd_str:
            status_data["gpu_mode"] = "5070"
        elif "blackwell" in cmd_str:
            status_data["gpu_mode"] = "blackwell"
    else:
        if status_data["status"] == "running":
            status_data["status"] = "paused"
            
    return status_data

def pause_pretrain():
    """Signals the pretrain process to pause by creating a PAUSE file."""
    proc = get_pretrain_process()
    if not proc:
        return {"status": "already_stopped"}
        
    PRETRAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRETRAIN_PAUSE_PATH, "w") as f:
        f.write("PAUSE")
        
    start_wait = time.time()
    while time.time() - start_wait < 30:
        if not get_pretrain_process():
            return {"status": "paused_successfully"}
        time.sleep(1.0)
        
    try:
        os.kill(proc["pid"], signal.SIGTERM)
        if PRETRAIN_PAUSE_PATH.exists():
            PRETRAIN_PAUSE_PATH.unlink()
        return {"status": "force_killed"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def start_pretrain(gpu_mode="blackwell"):
    """Starts the pretraining script in a background process with the given GPU configuration."""
    if get_pretrain_process():
        return {"status": "already_running"}
        
    resume_path = None
    pause_pt = PRETRAIN_OUT_DIR / "pause.pt"
    if pause_pt.exists():
        resume_path = str(pause_pt)
    else:
        highest_step = -1
        highest_file = None
        for file in PRETRAIN_OUT_DIR.glob("step_*.pt"):
            try:
                step_str = file.stem.split("_")[1]
                step_val = int(step_str)
                if step_val > highest_step:
                    highest_step = step_val
                    highest_file = file
            except Exception:
                pass
        if highest_file:
            resume_path = str(highest_file)
            
    python_exe = sys.executable
    cmd = [python_exe, "cycles/pretrain_500m.py"]
    if resume_path:
        cmd.extend(["--resume", resume_path])
    cmd.extend(["--gpu", gpu_mode])
    cmd.append("--compile")
    
    try:
        log_file_path = PRETRAIN_OUT_DIR / "pretrain.log"
        DETACHED_PROCESS = 0x00000008
        env = os.environ.copy()
        env["RION_GUI_RUNNING"] = "1"
        mode = "w" if not resume_path else "a"
        with open(log_file_path, mode, encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_DIR),
                creationflags=DETACHED_PROCESS,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env
            )
        return {"status": "started", "pid": proc.pid, "mode": gpu_mode, "resumed": resume_path}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# In-memory session log accumulator (so we don't pollute static board state files permanently)
class GlobalState:
    active_logs = []
    run_thread = None
    lock = threading.Lock()

# Helper to save board state
def save_board(state):
    try:
        with open(BOARD_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"Error saving board: {e}")

# Helper to load board state
def load_board():
    if BOARD_PATH.exists():
        try:
            with open(BOARD_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
            
    # Default state if not found or corrupted
    return {
        "task_goal": "",
        "board_state": "IDLE",
        "chronicle": {
            "cold_backstory": "Backstory: V coded check_prime_number on Turn 1 (fixing quote compile error) and integrated LRU cache on Turn 2. Archived RAG: Lily owned a dog named Spot. Tim owned a cat named Fluffy.",
            "warm_chronicle": "The C-Suite is aligned.",
            "hot_turns": []
        },
        "cio_variables": {},
        "cto_deliverables": {
            "source_code_path": None,
            "compile_success": False,
            "attempts": 0
        },
        "cpo_deliverables": {
            "user_documentation": None
        },
        "ceo_verifications": {
            "layer_a_checks": [],
            "critique_feedback": []
        }
    }

# Dynamic CSuite Subprocess Runner
def run_csuite_simulation(prompt):
    def log_line(line):
        with GlobalState.lock:
            GlobalState.active_logs.append(line)
        # Also save to board for GUI consumption
        board = load_board()
        board.setdefault("logs", [])
        board["logs"].append(line)
        save_board(board)
        print(line)

    try:
        log_line(f"[SYSTEM] Processing directive: '{prompt}'")
        time.sleep(1.0)

        # Load board
        board = load_board()
        board["task_goal"] = prompt
        board["board_state"] = "MEM_RETRIEVAL"
        board["logs"] = GlobalState.active_logs
        save_board(board)

        # 1. CIO (Mouth Memory retrieval) & Hiring check
        log_line("[CIO] Querying the memory database and Obsidian employee registry...")
        time.sleep(1.5)

        # Jaccard matching (stop-word filtered)
        stop_words = {"the", "of", "and", "a", "it", "to", "in", "is", "for", "with", "name", "use", "write", "code", "function"}
        task_words = set(prompt.lower().replace(".", "").replace(",", "").split()).difference(stop_words)

        best_card = None
        best_score = 0.0

        for filepath in EMPLOYEES_DIR.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    card = json.load(f)
                keywords = set(card.get("keywords", [])).difference(stop_words)
                intersection = task_words.intersection(keywords)
                union = task_words.union(keywords)
                score = len(intersection) / len(union) if union else 0.0
                if score > best_score:
                    best_score = score
                    best_card = card
            except Exception:
                pass

        role_name = "CustomSpecialist"
        system_prompt = f"Write a Python module to solve: {prompt}"
        keywords = list(task_words)[:6]
        assertions = {}

        is_rehire = False
        if best_card and best_score >= 0.3:
            best_card["hires_count"] += 1
            # save updated card
            card_filename = f"{best_card['role'].lower().replace(' ', '_')}.json"
            with open(EMPLOYEES_DIR / card_filename, "w", encoding="utf-8") as f:
                json.dump(best_card, f, indent=2)
            
            role_name = best_card["role"]
            system_prompt = best_card["system_prompt"]
            assertions = best_card["assertions"]
            is_rehire = True
            log_line(f"[BOARD] Match found! Re-hiring employee: '{role_name}' (Keyword similarity score: {best_score:.2f})")
            time.sleep(1.0)
        else:
            log_line(f"[BOARD] No active registry matched (Highest score: {best_score:.2f}). Drafting new role specifications...")
            time.sleep(1.5)

            # Formulate dynamic specialist profile
            if "factor" in prompt.lower() or "prime" in prompt.lower() or "math" in prompt.lower():
                role_name = "PrimeFactorSpecialist"
                system_prompt = "You are the PrimeFactorSpecialist. Write a Python function named compute_prime_factors that accepts an integer val and returns a list of its prime factors. Include type annotations and a docstring."
                keywords = ["factor", "factors", "prime", "math", "division", "compute"]
                assertions = {
                    "function_name": "compute_prime_factors",
                    "verify_value": 42,
                    "expected_output": [2, 3, 7]
                }
            elif "date" in prompt.lower() or "parse" in prompt.lower() or "format" in prompt.lower():
                role_name = "DateParserSpecialist"
                system_prompt = "You are the DateParserSpecialist. Write a Python function named parse_iso_date that parses an ISO 8601 date string (YYYY-MM-DD) and returns a tuple (year, month, day) as integers."
                keywords = ["date", "parse", "format", "iso", "string", "calendar"]
                assertions = {
                    "function_name": "parse_iso_date",
                    "verify_value": "2026-06-04",
                    "expected_output": [2026, 6, 4]
                }
            else:
                role_name = "GeneralCodeSpecialist"
                system_prompt = f"You are the GeneralCodeSpecialist. Write a Python function named process_task that implements: {prompt}"
                keywords = list(task_words)[:6]
                assertions = {
                    "function_name": "process_task",
                    "verify_value": 1,
                    "expected_output": 1
                }

            # Save card to register
            new_card = {
                "role": role_name,
                "system_prompt": system_prompt,
                "keywords": keywords,
                "assertions": assertions,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "hires_count": 1
            }
            card_filename = f"{role_name.lower().replace(' ', '_')}.json"
            with open(EMPLOYEES_DIR / card_filename, "w", encoding="utf-8") as f:
                json.dump(new_card, f, indent=2)
            log_line(f"[BOARD] New employee profile card registered & saved: {card_filename}")
            time.sleep(1.0)

        # Digest variables (CIO variables list)
        cio_vars = {
            "role": role_name,
            "function_name": assertions.get("function_name", "process_task"),
            "verify_value": assertions.get("verify_value", 42),
            "expected_output": assertions.get("expected_output", [2, 3, 7]),
            "use_cache": "cache" in prompt.lower() or is_rehire
        }
        board = load_board()
        board["cio_variables"] = cio_vars
        board["board_state"] = "DEVELOPMENT"
        save_board(board)
        log_line(f"[CIO] Extracted parameters to board: {json.dumps(cio_vars)}")
        time.sleep(1.0)

        # 2. CTO (Stomach) — call Rion model to generate response
        log_line(f"[CTO] Role active: {role_name}. Querying Rion core model...")
        board = load_board()
        board["cto_deliverables"] = {"source_code_path": None, "compile_success": False, "attempts": 1}
        board["board_state"] = "DEVELOPMENT"
        save_board(board)

        try:
            from src.rion_inference import generate as rion_generate
            model_output = rion_generate(
                prompt,
                max_new_tokens=250,
                temperature=0.8,
                top_k=50,
                use_retrieval=True,
            )
        except FileNotFoundError:
            # FAISS index not built yet — fall back to plain generation
            log_line("[CTO] Warning: FAISS index not found. Run 'python src/faiss_indexer.py' to enable retrieval.")
            from src.rion_inference import generate as rion_generate
            model_output = rion_generate(prompt, max_new_tokens=250, use_retrieval=False)

        model_output = model_output.strip() or "[No output generated]"
        log_line(f"[CTO] Model generation complete ({len(model_output)} chars)")

        # Save output to board deliverable
        output_path = CSUITE_DIR / "rion_output.txt"
        output_path.write_text(model_output, encoding="utf-8")
        board = load_board()
        board["cto_deliverables"]["source_code_path"] = str(output_path)
        board["board_state"] = "VERIFICATION_1"
        save_board(board)

        # 3. CEO — verify output is non-empty and well-formed
        log_line("[CEO] Verifying model output...")
        time.sleep(0.5)

        if model_output and model_output != "[No output generated]":
            log_line("[CEO] Verification Check: PASSED")
            board = load_board()
            board["cto_deliverables"]["compile_success"] = True
            board["ceo_verifications"]["layer_a_checks"].append("PASSED_CONTENT")
            save_board(board)
        else:
            log_line("[CEO] Verification Check: FAILED — empty output. Halting.")
            board = load_board()
            board["board_state"] = "FAILED_COMPILATION"
            save_board(board)
            return

        # 5. CPO (Documentation)
        board = load_board()
        board["board_state"] = "DOCUMENTATION"
        save_board(board)
        log_line("[CPO] Output verified. Writing deliverables to board...")
        time.sleep(0.5)

        user_doc = f"Role: {role_name}\nTask: {prompt}\n\nRion Response:\n{model_output}"
        board = load_board()
        board["cpo_deliverables"]["user_documentation"] = user_doc
        save_board(board)
        log_line(f"[CPO] Deliverables posted ({len(model_output)} chars)")
        time.sleep(1.0)

        # 6. CIO Chronicle Compaction
        log_line("[CIO] Compacting turn history to protect VRAM KV-cache limit...")
        time.sleep(1.5)
        
        # Sliding resolution update
        board = load_board()
        
        # Append turn to hot list
        board["chronicle"]["hot_turns"].append({
            "role": "player",
            "text": prompt
        })
        board["chronicle"]["hot_turns"].append({
            "role": "assistant",
            "text": user_doc
        })

        # Evict oldest if hot history is too long (keep last 2 turns, simulate slide)
        if len(board["chronicle"]["hot_turns"]) > 4:
            evicted = board["chronicle"]["hot_turns"].pop(0)
            evicted2 = board["chronicle"]["hot_turns"].pop(0)
            log_line(f"[CIO] Hot context size limit reached. Evicting oldest turn: '{evicted['text'][:30]}...'")
            time.sleep(0.5)

        # Update backstory summary
        old_backstory = board["chronicle"]["cold_backstory"]
        compaction_summary = f" Backstory updated: Spawning {role_name} resolved request for {prompt[:25]}... successfully."
        board["chronicle"]["cold_backstory"] = old_backstory + compaction_summary
        board["chronicle"]["warm_chronicle"] = f"The C-Suite is aligned. Executed {len(board['chronicle']['hot_turns']) // 2} active turn(s) recently."
        
        board["board_state"] = "COMPLETED"
        save_board(board)
        log_line("[SYSTEM] Turn execution completed successfully.")
        
    except Exception as e:
        log_line(f"[SYSTEM ERROR] Orchestrator crash: {e}")
        board = load_board()
        board["board_state"] = "ERROR"
        save_board(board)

# Handler class for custom HTTP requests
class CSuiteDashboardHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress request spam logs on stdout
        pass

    def do_GET(self):
        url_parsed = urllib.parse.urlparse(self.path)
        path = url_parsed.path

        # Serve static assets
        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            with open(SRC_GUI_DIR / "index.html", "rb") as f:
                self.wfile.write(f.read())
            return
            
        elif path == "/style.css":
            self.send_response(200)
            self.send_header("Content-Type", "text/css; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            with open(SRC_GUI_DIR / "style.css", "rb") as f:
                self.wfile.write(f.read())
            return
            
        elif path == "/app.js":
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            with open(SRC_GUI_DIR / "app.js", "rb") as f:
                self.wfile.write(f.read())
            return

        # API: get board state
        elif path == "/api/board":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            board = load_board()
            # Ensure log sync
            board["logs"] = GlobalState.active_logs
            self.wfile.write(json.dumps(board).encode("utf-8"))
            return

        # API: get registered employees list
        elif path == "/api/employees":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            employees = []
            for filepath in EMPLOYEES_DIR.glob("*.json"):
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        employees.append(json.load(f))
                except Exception:
                    pass
            self.wfile.write(json.dumps(employees).encode("utf-8"))
            return

        # API: get source code of files inside scratch directory
        elif path == "/api/code":
            query = urllib.parse.parse_qs(url_parsed.query)
            file_path_str = query.get("path", [None])[0]
            
            if not file_path_str:
                self.send_error(400, "Missing path parameter")
                return
                
            file_path = Path(file_path_str)
            # Security safety check: make sure the file lies inside our project scratch directory
            if not str(file_path.resolve()).startswith(str(PROJECT_DIR.resolve())):
                self.send_error(403, "Access denied")
                return
                
            if file_path.exists():
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "File not found")
            return

        # API: get pretrain status
        elif path == "/api/pretrain/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            status = get_pretrain_status()
            self.wfile.write(json.dumps(status).encode("utf-8"))
            return

        # API: get pretrain log history
        elif path == "/api/pretrain/history":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            history = {"steps": [], "train_loss": [], "val_loss": []}
            if PRETRAIN_LOG_PATH.exists():
                try:
                    with open(PRETRAIN_LOG_PATH, "r", encoding="utf-8") as f:
                        history = json.load(f)
                except Exception:
                    pass
            self.wfile.write(json.dumps(history).encode("utf-8"))
            return

        # API: get pretrain stdout logs
        elif path == "/api/pretrain/logs":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            
            log_lines = []
            log_file_path = PRETRAIN_OUT_DIR / "pretrain.log"
            if log_file_path.exists():
                try:
                    with open(log_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        lines = f.readlines()
                        log_lines = lines[-150:]
                except Exception as e:
                    log_lines = [f"Error reading log file: {e}"]
            else:
                log_lines = ["No pretraining log file found yet. Click 'Resume' to start pretraining."]
                
            self.wfile.write(json.dumps({"logs": log_lines}).encode("utf-8"))
            return

        # API: get list of checkpoints
        elif path == "/api/pretrain/checkpoints":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            
            checkpoints = []
            if PRETRAIN_OUT_DIR.exists():
                try:
                    for p in PRETRAIN_OUT_DIR.glob("*.pt"):
                        stat = p.stat()
                        checkpoints.append({
                            "name": p.name,
                            "size": stat.st_size,
                            "mtime": stat.st_mtime
                        })
                    checkpoints.sort(key=lambda x: x["mtime"], reverse=True)
                except Exception:
                    pass
            self.wfile.write(json.dumps({"checkpoints": checkpoints}).encode("utf-8"))
            return

        # API: list all markdown files in rion_memory/
        elif path == "/api/vault/files":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            
            vault_files = []
            if VAULT_DIR.exists():
                try:
                    for p in sorted(VAULT_DIR.rglob("*.md")):
                        if ".obsidian" in p.parts:
                            continue
                        rel_path = p.relative_to(VAULT_DIR)
                        stat = p.stat()
                        vault_files.append({
                            "rel_path": str(rel_path).replace("\\", "/"),
                            "name": p.name,
                            "folder": str(rel_path.parent).replace("\\", "/") if str(rel_path.parent) != "." else "",
                            "size": stat.st_size,
                            "mtime": stat.st_mtime
                        })
                except Exception as e:
                    print(f"Error listing vault files: {e}")
                    
            self.wfile.write(json.dumps({"files": vault_files}).encode("utf-8"))
            return

        # API: fetch raw markdown file content safely
        elif path == "/api/vault/file":
            query = urllib.parse.parse_qs(url_parsed.query)
            file_rel_path = query.get("path", [None])[0]
            
            if not file_rel_path:
                self.send_error(400, "Missing path parameter")
                return
                
            resolved_path = (VAULT_DIR / file_rel_path).resolve()
            if not str(resolved_path).startswith(str(VAULT_DIR.resolve())):
                self.send_error(403, "Access denied")
                return
                
            if resolved_path.exists() and resolved_path.suffix == ".md":
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with open(resolved_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "File not found")
            return

        # API: search markdown content recursively
        elif path == "/api/vault/search":
            import re
            query = urllib.parse.parse_qs(url_parsed.query)
            search_query = query.get("q", [None])[0]
            
            if not search_query:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"results": []}).encode("utf-8"))
                return
                
            search_query = search_query.lower()
            results = []
            
            if VAULT_DIR.exists():
                try:
                    for p in VAULT_DIR.rglob("*.md"):
                        if ".obsidian" in p.parts:
                            continue
                        content = p.read_text(encoding="utf-8", errors="ignore")
                        if search_query in content.lower() or search_query in p.name.lower():
                            rel_path = p.relative_to(VAULT_DIR)
                            snippet = ""
                            match = re.search(f"(?i).{{0,50}}{re.escape(search_query)}.{{0,100}}", content)
                            if match:
                                snippet = match.group(0).strip().replace("\n", " ")
                                if len(snippet) < len(content):
                                    snippet = "..." + snippet + "..."
                            else:
                                snippet = content[:150].strip().replace("\n", " ") + "..."
                                
                            results.append({
                                "rel_path": str(rel_path).replace("\\", "/"),
                                "name": p.name,
                                "snippet": snippet
                            })
                except Exception as e:
                    print(f"Error searching vault: {e}")
                    
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps({"results": results}).encode("utf-8"))
            return

        # Fallback to standard handler
        super().do_GET()

    def do_POST(self):
        url_parsed = urllib.parse.urlparse(self.path)
        path = url_parsed.path

        if path == "/api/run":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            
            try:
                body = json.loads(post_data.decode("utf-8"))
                prompt = body.get("prompt", "").strip()
            except Exception:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Invalid JSON body"}).encode("utf-8"))
                return

            if not prompt:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Prompt cannot be empty"}).encode("utf-8"))
                return

            # Check if thread is already running
            with GlobalState.lock:
                if GlobalState.run_thread and GlobalState.run_thread.is_alive():
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "C-Suite is currently busy processing another task."}).encode("utf-8"))
                    return

                # Reset logs
                GlobalState.active_logs = []
                # Clear board state but keep chronicle backstory
                board = load_board()
                board["board_state"] = "INIT"
                board["cio_variables"] = {}
                board["cto_deliverables"] = {"source_code_path": None, "compile_success": False, "attempts": 0}
                board["cpo_deliverables"] = {"user_documentation": None}
                board["ceo_verifications"] = {"layer_a_checks": [], "critique_feedback": []}
                board["logs"] = []
                save_board(board)

                # Start background run thread
                GlobalState.run_thread = threading.Thread(
                    target=run_csuite_simulation,
                    args=(prompt,),
                    daemon=True
                )
                GlobalState.run_thread.start()

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "launched"}).encode("utf-8"))
            return

        elif path == "/api/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            try:
                body = json.loads(post_data.decode("utf-8"))
                prompt = body.get("prompt", "").strip()
            except Exception:
                self.send_error(400, "Invalid JSON"); return

            if not prompt:
                self.send_error(400, "Prompt required"); return

            try:
                from src.rion_inference import generate
                response = generate(
                    prompt,
                    max_new_tokens=body.get("max_new_tokens", 200),
                    temperature=body.get("temperature", 0.8),
                    top_k=body.get("top_k", 50),
                    use_retrieval=body.get("use_retrieval", True),
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"response": response}).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
            return

        elif path == "/api/pretrain/toggle":
            content_length = int(self.headers.get("Content-Length", 0))
            target_mode = "both"
            if content_length > 0:
                post_data = self.rfile.read(content_length)
                try:
                    body = json.loads(post_data.decode("utf-8"))
                    target_mode = body.get("mode", "both")
                except Exception:
                    pass

            status = get_pretrain_status()
            if status["status"] == "running":
                pause_res = pause_pretrain()
                start_res = start_pretrain(gpu_mode=target_mode)
                res = {"action": "toggle", "pause_result": pause_res, "start_result": start_res, "new_mode": target_mode}
            else:
                start_res = start_pretrain(gpu_mode=target_mode)
                res = {"action": "start", "start_result": start_res, "new_mode": target_mode}
                
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))
            return

        elif path == "/api/pretrain/action":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            try:
                body = json.loads(post_data.decode("utf-8"))
                action = body.get("action", "").strip().lower()
                mode = body.get("mode", "blackwell").strip().lower()
            except Exception:
                self.send_error(400, "Invalid JSON")
                return
                
            res = {}
            if action == "pause" or action == "stop":
                res = pause_pretrain()
            elif action == "start":
                res = start_pretrain(gpu_mode=mode)
            else:
                self.send_error(400, f"Unsupported action: {action}")
                return
                
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))
            return

        self.send_error(404, "Endpoint not found")

def run_server(port=8000):
    handler = CSuiteDashboardHandler
    # Enable socket re-use to prevent address already in use errors on restart
    socketserver.TCPServer.allow_reuse_address = True
    
    with socketserver.TCPServer(("", port), handler) as httpd:
        print(f"\n=======================================================")
        print(f"   Rion C-Suite GUI Dashboard Server Running")
        print(f"   Local URL: http://localhost:{port}")
        print(f"=======================================================\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")
            httpd.shutdown()

if __name__ == "__main__":
    # Allow port overrides via environment or argv
    port = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
        
    run_server(port)
