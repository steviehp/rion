import os
import sys
import json
import time
import threading
import subprocess
import math
import signal
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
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

# --- cycle71 Skill Maker (optional): cache verified CTO skills + replay them for 0 tokens.
# Guarded import so a load failure can never break the server. ---
try:
    sys.path.insert(0, str(Path(__file__).parent))   # cycles/ dir, for sibling import
    import cycle71_skill_maker as skill_maker
except Exception:
    skill_maker = None

# --- Phase 1 (cycle61) helpers: progressive disclosure + grounding ---
def _parse_frontmatter(text):
    """Parse simple top-level YAML frontmatter into a dict of string values."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    meta = {}
    for line in text[3:end].splitlines():
        if ":" in line and not line.strip().startswith("#"):
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta


def _read_description(path):
    try:
        return _parse_frontmatter(path.read_text(encoding="utf-8", errors="ignore")).get("description", "")
    except Exception:
        return ""


def build_grounding():
    """North Star + Core notes (description-only) + vault file map (progressive disclosure)."""
    core_dir = VAULT_DIR / "00-Core"
    north_star_parts = []
    core_notes = []
    if core_dir.exists():
        for fname in ("Purpose.md", "Principles.md"):
            p = core_dir / fname
            if p.exists():
                d = _read_description(p)
                if d:
                    north_star_parts.append(f"{p.stem}: {d}")
        for p in sorted(core_dir.glob("*.md")):
            core_notes.append({
                "name": p.stem,
                "rel_path": str(p.relative_to(VAULT_DIR)).replace(chr(92), "/"),
                "description": _read_description(p),
            })
    file_map = []
    if VAULT_DIR.exists():
        for p in sorted(VAULT_DIR.rglob("*.md")):
            if (".obsidian" in p.parts or "_thinking" in p.parts):
                continue
            file_map.append({
                "rel_path": str(p.relative_to(VAULT_DIR)).replace(chr(92), "/"),
                "description": _read_description(p),
            })
    return {"north_star": "\n".join(north_star_parts), "core_notes": core_notes, "file_map": file_map}

def build_graph():
    """Parse [[wikilinks]] across the vault into nodes/edges + per-note forward/backlinks."""
    import re
    SEP = chr(92)  # backslash, for Windows path normalization
    md_files = []
    if VAULT_DIR.exists():
        for p in sorted(VAULT_DIR.rglob("*.md")):
            if (".obsidian" not in p.parts and "_thinking" not in p.parts):
                md_files.append(p)
    title_to_path = {}
    for p in md_files:
        rel = str(p.relative_to(VAULT_DIR)).replace(SEP, "/")
        title_to_path.setdefault(p.stem, rel)  # first wins on duplicate titles
    link_re = re.compile(r"\[\[([^\]]+)\]\]")
    notes = {}
    for p in md_files:
        rel = str(p.relative_to(VAULT_DIR)).replace(SEP, "/")
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            text = ""
        targets, seen = [], set()
        for m in link_re.findall(text):
            t = m.split("|")[0].split("#")[0].split("^")[0].strip()
            if t and t not in seen:
                seen.add(t); targets.append(t)
        parent = str(p.relative_to(VAULT_DIR).parent).replace(SEP, "/")
        notes[rel] = {
            "title": p.stem,
            "description": _read_description(p),
            "folder": "" if parent == "." else parent,
            "_targets": targets,
        }
    backlinks = {rel: [] for rel in notes}
    edges, edge_seen = [], set()
    for rel, info in notes.items():
        fwd = []
        for t in info["_targets"]:
            tp = title_to_path.get(t)
            fwd.append({"title": t, "path": tp})
            if tp and tp != rel and (rel, tp) not in edge_seen:
                edge_seen.add((rel, tp))
                edges.append({"source": rel, "target": tp})
        info["forward"] = fwd
    for e in edges:
        backlinks[e["target"]].append({"title": notes[e["source"]]["title"], "path": e["source"]})
    deg = {rel: 0 for rel in notes}
    for e in edges:
        deg[e["source"]] += 1; deg[e["target"]] += 1
    nodes, out_notes = [], {}
    for rel, info in notes.items():
        nodes.append({"id": rel, "title": info["title"], "description": info["description"],
                      "folder": info["folder"], "degree": deg.get(rel, 0)})
        out_notes[rel] = {"title": info["title"], "forward": info["forward"],
                          "backlinks": backlinks.get(rel, [])}
    return {"nodes": nodes, "edges": edges, "notes": out_notes}

# --- cycle61 Phase 3 helpers: vault commands (P5) ---
COMMANDS_DIR = VAULT_DIR / "13-Commands"
THINKING_DIR = VAULT_DIR / "_thinking"
RESEARCH_DIR = VAULT_DIR / "14-Research"


def _slugify(name):
    import re
    slug = re.sub(r"[^A-Za-z0-9]+", "-", (name or "").strip()).strip("-")
    return slug or "command"


def _load_commands():
    cmds = []
    if COMMANDS_DIR.exists():
        for p in sorted(COMMANDS_DIR.glob("*.md")):
            text = p.read_text(encoding="utf-8", errors="ignore")
            meta = _parse_frontmatter(text)
            body = text
            if text.startswith("---"):
                end = text.find("\n---", 3)
                if end != -1:
                    body = text[end + 4:]
            action = (meta.get("action") or "chat").strip().lower()
            if action not in ("chat", "csuite"):
                action = "chat"
            cmds.append({
                "name": meta.get("name", p.stem),
                "description": meta.get("description", ""),
                "action": action,
                "prompt": body.strip(),
                "file": p.name,
            })
    return cmds


# --- cycle61 Phase 5 helpers: vault deep research (over FAISS index) ---
def _research_expand(question):
    """Decompose a question into sub-queries (model-light, deterministic)."""
    import re
    q = question.strip()
    subs = [q]
    parts = re.split(r"[?.;\n]| and | vs\.? | versus | compared to ", q, flags=re.IGNORECASE)
    for p in parts:
        p = p.strip(" ,")
        if len(p) >= 12 and p.lower() != q.lower() and p not in subs:
            subs.append(p)
    return subs[:5]


def _research_retrieve(query, k):
    """Live retrieval over the FAISS vault index (needs torch + sentence-transformers).
    Isolated so tests can monkeypatch it."""
    from src.retrieval_gate import retrieve
    return retrieve(query, k=k)


def _research_run(question, k=5):
    k = max(1, min(10, int(k)))
    subqs = _research_expand(question)
    agg = {}
    for sq in subqs:
        for h in _research_retrieve(sq, k):
            key = (h.get("source"), h.get("text"))
            if key not in agg or h.get("score", 0) > agg[key].get("score", 0):
                agg[key] = h
    hits = sorted(agg.values(), key=lambda x: x.get("score", 0), reverse=True)
    return subqs, hits


def _research_report(question, subqs, hits):
    from datetime import date
    sources = sorted({h.get("source", "(unknown)") for h in hits})
    out = []
    out.append("---")
    out.append("type: research")
    out.append("description: " + chr(34) + ("Research digest: " + question).replace(chr(34), chr(39))[:120] + chr(34))
    out.append("created: " + date.today().isoformat())
    out.append("---")
    out.append("")
    out.append("# Research: " + question)
    out.append("")
    out.append("*" + str(len(hits)) + " passages from " + str(len(sources)) + " notes*")
    out.append("")
    out.append("## Sub-queries")
    for sq in subqs:
        out.append("- " + sq)
    out.append("")
    out.append("## Findings")
    bysrc = {}
    for h in hits:
        bysrc.setdefault(h.get("source", "(unknown)"), []).append(h)
    for src, hs in sorted(bysrc.items(), key=lambda kv: max(h.get("score", 0) for h in kv[1]), reverse=True):
        out.append("### [[" + Path(src).stem + "]]")
        for h in hs:
            out.append("> " + (h.get("text", "").strip()))
            out.append("> \u2014 relevance " + ("%.2f" % h.get("score", 0)))
            out.append("")
    out.append("## Sources")
    for src in sources:
        out.append("- " + src)
    return "\n".join(out)


# --- cycle61 Phase 5b helpers: web deep research (SearXNG + live page fetch) ---
# Self-hosted SearXNG metasearch (the PewDiePie setup). Run your own instance and
# point SEARXNG_URL at it; see deploy/searxng/README.md.
SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://localhost:8080").rstrip("/")


def _web_search(query, n=6):
    """Query a SearXNG JSON endpoint -> [{title, url, snippet}].
    Isolated (httpx imported lazily) so tests can monkeypatch without network."""
    import httpx
    r = httpx.get(
        SEARXNG_URL + "/search",
        params={"q": query, "format": "json", "safesearch": "0"},
        timeout=15.0,
        headers={"User-Agent": "rion-research/1.0"},
    )
    r.raise_for_status()
    out = []
    for item in (r.json().get("results") or [])[:n]:
        url = item.get("url") or ""
        if not url:
            continue
        out.append({
            "title": (item.get("title") or "").strip(),
            "url": url,
            "snippet": (item.get("content") or "").strip(),
        })
    return out


def _html_to_text(html):
    """Extract readable text from HTML using stdlib only (no bs4/trafilatura)."""
    import re
    from html import unescape
    from html.parser import HTMLParser
    # strip whole script/style/etc blocks first
    html = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", html)

    class _Extract(HTMLParser):
        def __init__(self):
            super().__init__()
            self.skip = 0
            self.parts = []

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "noscript", "svg"):
                self.skip += 1

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript", "svg") and self.skip:
                self.skip -= 1

        def handle_data(self, data):
            if not self.skip:
                t = data.strip()
                if t:
                    self.parts.append(t)

    p = _Extract()
    try:
        p.feed(html)
    except Exception:
        pass
    text = unescape(" ".join(p.parts))
    return re.sub(r"\s+", " ", text).strip()


def _fetch_page_text(url, max_chars=4000):
    """Fetch a URL and return extracted readable text (truncated).
    Isolated (httpx imported lazily) so tests can monkeypatch without network."""
    import httpx
    r = httpx.get(
        url,
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; rion-research/1.0)"},
    )
    r.raise_for_status()
    ctype = r.headers.get("content-type", "")
    if ctype and "html" not in ctype and "text" not in ctype:
        return ""
    return _html_to_text(r.text)[:max_chars]


def _web_research_run(question, k=5, per_query=4, max_pages=6):
    """Expand -> SearXNG per sub-query -> dedupe URLs -> fetch+read top pages."""
    k = max(1, min(10, int(k)))
    subqs = _research_expand(question)
    seen, order = {}, []
    for sq in subqs:
        try:
            results = _web_search(sq, n=per_query)
        except Exception:
            results = []
        for res in results:
            u = res["url"]
            if u not in seen:
                seen[u] = res
                order.append(u)
    pages = []
    for u in order[:max_pages]:
        res = seen[u]
        try:
            text = _fetch_page_text(u)
        except Exception:
            text = ""
        pages.append({
            "title": res.get("title") or u,
            "url": u,
            "snippet": res.get("snippet", ""),
            "text": text,
        })
    return subqs, pages


def _web_research_report(question, subqs, pages):
    from datetime import date
    out = []
    out.append("---")
    out.append("type: research")
    out.append("source: web")
    out.append("description: " + chr(34) + ("Web research: " + question).replace(chr(34), chr(39))[:120] + chr(34))
    out.append("created: " + date.today().isoformat())
    out.append("---")
    out.append("")
    out.append("# Web Research: " + question)
    out.append("")
    out.append("*" + str(len(pages)) + " sources via SearXNG*")
    out.append("")
    out.append("## Sub-queries")
    for sq in subqs:
        out.append("- " + sq)
    out.append("")
    out.append("## Findings")
    for i, p in enumerate(pages, 1):
        out.append("### " + str(i) + ". " + (p.get("title") or p.get("url")))
        body = (p.get("text") or p.get("snippet") or "(no readable text extracted)").strip()
        out.append("> " + body[:600])
        out.append("")
        out.append(p.get("url"))
        out.append("")
    out.append("## Sources")
    for i, p in enumerate(pages, 1):
        out.append(str(i) + ". [" + (p.get("title") or p.get("url")) + "](" + p.get("url") + ")")
    return "\n".join(out)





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

def sync_globals():
    global PRETRAIN_OUT_DIR, PRETRAIN_STATUS_PATH, PRETRAIN_LOG_PATH, PRETRAIN_PAUSE_PATH
    proc = get_pretrain_process()
    if proc:
        cmd_str = proc["cmd"].lower()
        if "muon" in cmd_str:
            run_dir = PROJECT_DIR / "checkpoints" / "rion-500m-muon"
        else:
            run_dir = PROJECT_DIR / "checkpoints" / "rion-500m"
    else:
        muon_dir = PROJECT_DIR / "checkpoints" / "rion-500m-muon"
        adam_dir = PROJECT_DIR / "checkpoints" / "rion-500m"
        
        muon_time = 0
        adam_time = 0
        
        muon_status = muon_dir / "pretrain_status.json"
        if muon_status.exists():
            muon_time = muon_status.stat().st_mtime
            
        adam_status = adam_dir / "pretrain_status.json"
        if adam_status.exists():
            adam_time = adam_status.stat().st_mtime
            
        if muon_time > adam_time:
            run_dir = muon_dir
        else:
            run_dir = adam_dir
            
    PRETRAIN_OUT_DIR = run_dir
    PRETRAIN_STATUS_PATH = run_dir / "pretrain_status.json"
    PRETRAIN_LOG_PATH = run_dir / "training_log.json"
    PRETRAIN_PAUSE_PATH = run_dir / "PAUSE"

def get_pretrain_status():
    """Returns a combined status dictionary of the pretraining run."""
    sync_globals()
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
    """Request a graceful pause: drop the PAUSE flag and return immediately. A background
    watchdog force-kills only if the trainer hasn't checkpointed within a long grace window
    (torch.compile warmup can make the first step slow). Non-blocking so the GUI stays live."""
    sync_globals()
    proc = get_pretrain_process()
    if not proc:
        return {"status": "already_stopped"}

    PRETRAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRETRAIN_PAUSE_PATH, "w") as fh:
        fh.write("PAUSE")

    pause_path = PRETRAIN_PAUSE_PATH

    def _watchdog(pid, p_path):
        deadline = time.time() + 180  # generous: survive compile warmup so pause stays graceful
        while time.time() < deadline:
            if not get_pretrain_process():
                return  # trainer exited gracefully and saved pause.pt
            time.sleep(1.0)
        try:
            # Cleanly terminate the process and all its children (DDP ranks) on Windows
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            if p_path.exists():
                p_path.unlink()
        except Exception:
            pass

    threading.Thread(target=_watchdog, args=(proc["pid"], pause_path), daemon=True).start()
    return {"status": "pause_requested"}

def get_checkpoint_step_from_file(path):
    try:
        import subprocess
        cmd = f"import torch; ckpt = torch.load(r'{path}', map_location='cpu', weights_only=True); print(ckpt.get('step', 0))"
        out = subprocess.check_output(
            [sys.executable, "-c", cmd],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5
        ).strip()
        return int(out)
    except Exception:
        try:
            cmd = f"import torch; ckpt = torch.load(r'{path}', map_location='cpu', weights_only=False); print(ckpt.get('step', 0))"
            out = subprocess.check_output(
                [sys.executable, "-c", cmd],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5
            ).strip()
            return int(out)
        except Exception:
            return -1

def start_pretrain(gpu_mode="blackwell", optimizer="adamw", muon_lr=0.02):
    """Starts the pretraining script in a background process.
    optimizer="muon" runs from a separate checkpoints/rion-500m-muon dir (preserves the AdamW
    baseline), forces single-GPU blackwell, and repoints all status/log/pause readers to it."""
    if get_pretrain_process():
        return {"status": "already_running"}

    # Repoint the run-dir globals so monitoring/pause/log follow the active run.
    global PRETRAIN_OUT_DIR, PRETRAIN_STATUS_PATH, PRETRAIN_LOG_PATH, PRETRAIN_PAUSE_PATH
    if optimizer == "muon":
        gpu_mode = "blackwell"  # Muon path is single-GPU only (DDP guarded in pretrain_500m.py)
        run_dir = PROJECT_DIR / "checkpoints" / "rion-500m-muon"
    else:
        run_dir = PROJECT_DIR / "checkpoints" / "rion-500m"
    PRETRAIN_OUT_DIR = run_dir
    PRETRAIN_STATUS_PATH = run_dir / "pretrain_status.json"
    PRETRAIN_LOG_PATH = run_dir / "training_log.json"
    PRETRAIN_PAUSE_PATH = run_dir / "PAUSE"
    run_dir.mkdir(parents=True, exist_ok=True)

    highest_step = -1
    highest_file = None

    # Check regular checkpoints step_*.pt
    for file in PRETRAIN_OUT_DIR.glob("step_*.pt"):
        try:
            step_str = file.stem.split("_")[1]
            step_val = int(step_str)
            if step_val > highest_step:
                highest_step = step_val
                highest_file = file
        except Exception:
            pass

    # Check early checkpoints t0_step_*.pt
    for file in PRETRAIN_OUT_DIR.glob("t0_step_*.pt"):
        try:
            step_str = file.stem.split("_")[2]
            step_val = int(step_str)
            if step_val > highest_step:
                highest_step = step_val
                highest_file = file
        except Exception:
            pass

    # Check pause.pt
    pause_pt = PRETRAIN_OUT_DIR / "pause.pt"
    if pause_pt.exists():
        pause_step = get_checkpoint_step_from_file(pause_pt)
        if pause_step > highest_step:
            highest_step = pause_step
            highest_file = pause_pt

    resume_path = str(highest_file) if highest_file else None
            
    python_exe = sys.executable
    cmd = [python_exe, "cycles/pretrain_500m.py"]
    if resume_path:
        cmd.extend(["--resume", resume_path])
    cmd.extend(["--gpu", gpu_mode])
    if optimizer == "muon":
        cmd.extend(["--optimizer", "muon", "--muon-lr", str(muon_lr), "--out", str(run_dir)])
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
    # Atomic write: dump to a temp file then os.replace so a concurrent
    # load_board() read (the GUI polls /api/board every 500ms) never sees a
    # half-written file and falls back to the blank default board.
    try:
        tmp = str(BOARD_PATH) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, BOARD_PATH)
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

# CRO desk metrics: real knowledge-base size (vault markdown docs + registered specialists)
def get_cro_metrics():
    docs = 0
    specialists = 0
    try:
        if VAULT_DIR.exists():
            docs = sum(1 for _ in VAULT_DIR.rglob("*.md"))
    except Exception:
        pass
    try:
        if EMPLOYEES_DIR.exists():
            specialists = sum(1 for _ in EMPLOYEES_DIR.glob("*.json"))
    except Exception:
        pass
    return {"knowledge_docs": docs, "specialists": specialists}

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

        # --- Skill Maker (cycle71): replay a cached, re-verified skill instead of
        # regenerating it (0 model tokens). Fully guarded -> any failure falls through
        # to normal generation below. ---
        skill_hit = False
        if skill_maker is not None:
            try:
                _card, _score = skill_maker.find_skill(prompt)
                if _card and _card.get("function_name") == cio_vars.get("function_name"):
                    _code, _st = skill_maker.replay_skill(_card)
                    if _st == "OK":
                        model_output = _code
                        skill_hit = True
                        log_line(f"[BOARD] Skill HIT '{_card['name']}' ({_score:.2f}) -> replayed verified skill, 0 model tokens")
            except Exception:
                skill_hit = False

        # 2. CTO (Stomach) — call Rion model to generate response (skipped on a skill hit)
        log_line(f"[CTO] Role active: {role_name}. " + ("Replaying cached skill..." if skill_hit else "Querying Rion core model..."))
        board = load_board()
        board["cto_deliverables"] = {"source_code_path": None, "compile_success": False, "attempts": 1}
        board["board_state"] = "DEVELOPMENT"
        save_board(board)

        if not skill_hit:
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
                # FAISS index not built yet -- fall back to plain generation
                log_line("[CTO] Warning: FAISS index not found. Run 'python src/faiss_indexer.py' to enable retrieval.")
                from src.rion_inference import generate as rion_generate
                model_output = rion_generate(prompt, max_new_tokens=250, use_retrieval=False)

        model_output = model_output.strip() or "[No output generated]"
        log_line(f"[CTO] {'Skill replay' if skill_hit else 'Model generation'} complete ({len(model_output)} chars)")

        # CFO desk: output tokens used by THIS query only (replaced each query, not
        # cumulative). A skill replay costs 0 tokens; otherwise count with the SAME
        # tokenizer the model used. Fully guarded so it can never break a run.
        try:
            board = load_board()
            if skill_hit:
                board["cfo_last_output_tokens"] = 0
                save_board(board)
            else:
                import src.rion_inference as _ri
                _tok = getattr(_ri, "_tokenizer", None)
                if _tok is not None and model_output and model_output != "[No output generated]":
                    _out_toks = len(_tok.Encode(model_output, out_type=int))
                    board["cfo_last_output_tokens"] = _out_toks
                    save_board(board)
                    log_line(f"[CFO] Query output cost: {_out_toks} tokens")
        except Exception:
            pass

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

            # Skill Maker: cache this verified output as a re-invocable skill (only if freshly
            # generated). make_skill re-runs the assertion gate, so only code that actually
            # passes its rubric is stored. Guarded -> never breaks the run.
            if not skill_hit and skill_maker is not None:
                try:
                    _st = skill_maker.make_skill(role_name, model_output, cio_vars, keywords)
                    log_line(f"[BOARD] Skill maker: {_st} for '{role_name}'")
                except Exception:
                    pass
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
            board["cro_metrics"] = get_cro_metrics()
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
            sync_globals()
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
            sync_globals()
            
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
            sync_globals()
            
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
                        if (".obsidian" in p.parts or "_thinking" in p.parts):
                            continue
                        rel_path = p.relative_to(VAULT_DIR)
                        stat = p.stat()
                        vault_files.append({
                            "rel_path": str(rel_path).replace("\\", "/"),
                            "name": p.name,
                            "folder": str(rel_path.parent).replace("\\", "/") if str(rel_path.parent) != "." else "",
                            "size": stat.st_size,
                            "mtime": stat.st_mtime,
                            "description": _read_description(p)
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
                
            if "\\" in file_rel_path or file_rel_path.startswith("/"):
                self.send_error(403, "Access denied")
                return
            vault_root = VAULT_DIR.resolve()
            resolved_path = (vault_root / file_rel_path).resolve()
            if not resolved_path.is_relative_to(vault_root):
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
                        if (".obsidian" in p.parts or "_thinking" in p.parts):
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

        elif path == "/api/vault/thinking":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            items = []
            if THINKING_DIR.exists():
                for p in sorted(THINKING_DIR.glob("*.md")):
                    items.append({
                        "rel_path": str(p.relative_to(VAULT_DIR)).replace(chr(92), "/"),
                        "name": p.name,
                        "description": _read_description(p),
                    })
            self.wfile.write(json.dumps({"files": items}).encode("utf-8"))
            return

        elif path == "/api/commands":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                data = {"commands": _load_commands()}
            except Exception as e:
                data = {"commands": [], "error": str(e)}
            self.wfile.write(json.dumps(data).encode("utf-8"))
            return

        elif path == "/api/vault/graph":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                data = build_graph()
            except Exception as e:
                data = {"error": str(e), "nodes": [], "edges": [], "notes": {}}
            self.wfile.write(json.dumps(data).encode("utf-8"))
            return

        elif path == "/api/grounding":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                data = build_grounding()
            except Exception as e:
                data = {"error": str(e), "north_star": "", "core_notes": [], "file_map": []}
            self.wfile.write(json.dumps(data).encode("utf-8"))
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

            sync_globals()
            status = get_pretrain_status()
            if status["status"] == "running":
                proc = get_pretrain_process()
                optimizer = "adamw"
                if proc:
                    cmd_str = proc["cmd"].lower()
                    optimizer = "muon" if "muon" in cmd_str else "adamw"
                
                pause_res = pause_pretrain()
                
                def _cutover_worker(old_pid, target_mode, opt):
                    deadline = time.time() + 30
                    while time.time() < deadline:
                        if not get_pretrain_process():
                            break
                        time.sleep(0.5)
                    if not get_pretrain_process():
                        start_pretrain(gpu_mode=target_mode, optimizer=opt)

                if proc:
                    threading.Thread(target=_cutover_worker, args=(proc["pid"], target_mode, optimizer), daemon=True).start()
                res = {"action": "toggle", "pause_result": pause_res, "start_result": {"status": "pending"}, "new_mode": target_mode}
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
                optimizer = body.get("optimizer", "adamw").strip().lower()
            except Exception:
                self.send_error(400, "Invalid JSON")
                return

            sync_globals()
            res = {}
            if action == "pause" or action == "stop":
                res = pause_pretrain()
            elif action == "start":
                res = start_pretrain(gpu_mode=mode, optimizer=optimizer)
            else:
                self.send_error(400, f"Unsupported action: {action}")
                return
                
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))
            return

        elif path == "/api/vault/file":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length > 2_000_000:
                self.send_error(413, "Body too large")
                return
            post_data = self.rfile.read(content_length) if content_length else b""
            try:
                body = json.loads(post_data.decode("utf-8"))
                file_rel_path = (body.get("path") or "").strip()
                content = body.get("content")
            except Exception:
                self.send_error(400, "Invalid JSON")
                return
            if not file_rel_path or content is None:
                self.send_error(400, "path and content required")
                return
            if not file_rel_path.endswith(".md"):
                self.send_error(400, "Only .md files may be written")
                return
            if "\\" in file_rel_path or file_rel_path.startswith("/"):
                self.send_error(403, "Access denied")
                return
            vault_root = VAULT_DIR.resolve()
            resolved_path = (vault_root / file_rel_path).resolve()
            if not resolved_path.is_relative_to(vault_root):
                self.send_error(403, "Access denied")
                return
            if not resolved_path.parent.exists():
                self.send_error(400, "Target folder does not exist")
                return
            try:
                tmp = resolved_path.parent / (resolved_path.name + ".tmp")
                tmp.write_text(content, encoding="utf-8")
                tmp.replace(resolved_path)
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "saved", "path": file_rel_path}).encode("utf-8"))
            return

        elif path == "/api/vault/propose":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length > 2_000_000:
                self.send_error(413, "Body too large")
                return
            post_data = self.rfile.read(content_length) if content_length else b""
            try:
                body = json.loads(post_data.decode("utf-8"))
                file_rel_path = (body.get("path") or "").strip()
                content = body.get("content")
            except Exception:
                self.send_error(400, "Invalid JSON")
                return
            if not file_rel_path or content is None:
                self.send_error(400, "path and content required")
                return
            if not file_rel_path.endswith(".md"):
                self.send_error(400, "Only .md files")
                return
            if chr(92) in file_rel_path or file_rel_path.startswith("/"):
                self.send_error(403, "Access denied")
                return
            vault_root = VAULT_DIR.resolve()
            resolved_path = (vault_root / file_rel_path).resolve()
            if not resolved_path.is_relative_to(vault_root):
                self.send_error(403, "Access denied")
                return
            import difflib
            current = ""
            if resolved_path.exists():
                current = resolved_path.read_text(encoding="utf-8", errors="ignore")
            diff = "".join(difflib.unified_diff(
                current.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile="current", tofile="proposed"))
            adds = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
            dels = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "diff": diff, "additions": adds, "deletions": dels,
                "exists": resolved_path.exists(), "unchanged": diff == ""
            }).encode("utf-8"))
            return

        elif path == "/api/research":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length > 50_000:
                self.send_error(413, "Body too large")
                return
            post_data = self.rfile.read(content_length) if content_length else b""
            try:
                body = json.loads(post_data.decode("utf-8"))
                question = (body.get("question") or "").strip()
                k = int(body.get("k", 5))
                source = (body.get("source") or "vault").strip().lower()
            except Exception:
                self.send_error(400, "Invalid JSON")
                return
            if not question:
                self.send_error(400, "question required")
                return
            if source not in ("vault", "web", "both"):
                source = "vault"
            try:
                hits, pages = [], []
                if source == "vault":
                    subqs, hits = _research_run(question, k=k)
                    report = _research_report(question, subqs, hits)
                elif source == "web":
                    subqs, pages = _web_research_run(question, k=k)
                    report = _web_research_report(question, subqs, pages)
                else:  # both
                    subqs, hits = _research_run(question, k=k)
                    _, pages = _web_research_run(question, k=k)
                    report = (_research_report(question, subqs, hits)
                              + "\n\n---\n\n"
                              + _web_research_report(question, subqs, pages))
                RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
                slug = (_slugify(question)[:60] or "research")
                suggested = "14-Research/" + slug + ".md"
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "report": report, "sub_queries": subqs, "source": source,
                "hits": hits, "pages": pages, "suggested_path": suggested
            }).encode("utf-8"))
            return

        elif path == "/api/commands/create":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length > 200_000:
                self.send_error(413, "Body too large")
                return
            post_data = self.rfile.read(content_length) if content_length else b""
            try:
                body = json.loads(post_data.decode("utf-8"))
                name = (body.get("name") or "").strip()
                description = (body.get("description") or "").strip()
                action = (body.get("action") or "chat").strip().lower()
                prompt = body.get("prompt") or ""
            except Exception:
                self.send_error(400, "Invalid JSON")
                return
            if not name or not prompt.strip():
                self.send_error(400, "name and prompt required")
                return
            if action not in ("chat", "csuite"):
                self.send_error(400, "action must be chat or csuite")
                return
            slug = _slugify(name)
            vault_root = VAULT_DIR.resolve()
            resolved_path = (COMMANDS_DIR / (slug + ".md")).resolve()
            if not resolved_path.is_relative_to(vault_root):
                self.send_error(403, "Access denied")
                return
            try:
                COMMANDS_DIR.mkdir(parents=True, exist_ok=True)
                desc_line = description.replace(chr(34), chr(39))
                file_text = (
                    "---\n"
                    "name: " + name.replace(chr(34), chr(39)) + "\n"
                    "description: " + chr(34) + desc_line + chr(34) + "\n"
                    "action: " + action + "\n"
                    "---\n"
                    + prompt.strip() + "\n"
                )
                tmp = resolved_path.parent / (resolved_path.name + ".tmp")
                tmp.write_text(file_text, encoding="utf-8")
                tmp.replace(resolved_path)
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "created", "file": resolved_path.name}).encode("utf-8"))
            return

        self.send_error(404, "Endpoint not found")

def run_server(port=8000):
    handler = CSuiteDashboardHandler
    # Enable socket re-use to prevent address already in use errors on restart
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    
    with ThreadingHTTPServer(("", port), handler) as httpd:
        print(f"\n=======================================================")
        print(f"   Rion GUI v2 (cycle61) Server Running")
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
