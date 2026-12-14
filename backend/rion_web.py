"""rion_web.py -- backend for the Rion web app (frontend/, React + Vite). Run from the repo root.

    python backend/rion_web.py            # http://127.0.0.1:8770  (serves frontend/dist)
    RION_WEB_GPU=0 python backend/rion_web.py     # run the model on GPU 0 (default: CPU)

Design: the RAG pipeline (run_rag.py) is a CLI whose answer path prints. Rather than fork that
pipeline, this server runs it as a child process (`run_rag.py --show-sources`, interactive mode),
writes one question per line to its stdin and turns its stdout into Server-Sent Events:

    token   streamed answer text            source  a retrieved vault note + score
    fact    answered by the fact-lookup tool note    any other pipeline diagnostic line
    stats   tokens + tok/s                  done / error

Why a child process: zero changes to the tested RAG path, a model crash or OOM can't take the web
server down (it's restarted with backoff), the child runs under a MemoryMax scope, and switching
model = restarting the child. Stdlib only (ThreadingHTTPServer), same as the old GUI server.

Safety: GPU index 1 (RTX PRO 2000) is refused while the rion-heal-c92 healing unit is active.
"""
import base64
import binascii
import codecs
import collections
import json
import mimetypes
import os
import queue
import re
import hmac
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for src/
from src import cloud_llm
from src import deep_report as dr  # noqa: E402
from src import lessons
from src import memory_cards as mc
from src import pdf_import
from src import speech
from src import traces
from src import usage_log
from src import web_docs as wd
from src import web_search
from src.mcp_client import MCPManager
from src.tool_dispatch import sanitize_external

ROOT = Path(__file__).resolve().parent.parent  # the repo root; every data path is relative to it
DIST = ROOT / "frontend" / "dist"
def _venv_python() -> str:
    """The project's venv Python on Linux (.venv/bin/python) or Windows (.venv\\Scripts\\python.exe)."""
    for p in (ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe"):
        if p.exists():
            return str(p)
    return sys.executable


PY = _venv_python()


def capped(cmd: list[str], mem: str) -> list[str]:
    """Run under a memory cap where systemd is available (Linux); on Windows/macOS run the command as is."""
    if shutil.which("systemd-run"):
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}"] + cmd
    return cmd
PORT = int(os.environ.get("RION_WEB_PORT", "8770"))
HEAL_UNIT = "rion-heal-c92"
HEAL_STATUS = ROOT / "checkpoints" / "rion-4b-heal-c92" / "pretrain_status.json"
MEM_MAX = os.environ.get("RION_WEB_MEMMAX", "8G")
DEFAULT_CKPT = "checkpoints/rion-500m-rag-mt2/best.pt"
VAULT = ROOT / "rion_memory"
SETTINGS_PATH = Path(os.environ.get("RION_SETTINGS", Path.home() / ".config" / "rion" / "settings.json"))
VERSION_PATH = ROOT / "VERSION"
BUILD_LOG_PATH = ROOT / "docs" / "logs" / "BUILD_LOG.md"


def build_info(n: int = 3) -> dict:
    """Current version (VERSION file) and the newest n BUILD_LOG.md entries."""
    try:
        version = VERSION_PATH.read_text().strip()
    except OSError:
        version = "unknown"
    entries: list[dict] = []
    try:
        cur = None
        for line in BUILD_LOG_PATH.read_text().splitlines():
            m = re.match(r"^## v(\S+) \((.+?)\): (.+)$", line)
            if m:
                if len(entries) >= n:
                    break
                cur = {"version": m.group(1), "date": m.group(2), "title": m.group(3), "notes": []}
                entries.append(cur)
            elif cur is not None and line.startswith("- "):
                cur["notes"].append(line[2:].replace("**", "").replace("`", ""))
    except OSError:
        pass
    return {"version": version, "changelog": entries}

# Live settings: sent to the running model with /set (no reload) and passed as flags on start.
# (type, min, max, default, run_rag flag). Defaults mirror run_rag.py's argparse defaults.
LIVE_SPEC = {
    "temp": (float, 0.0, 2.0, 0.3, "--temp"),
    "top_k": (int, 1, 200, 40, "--top-k"),
    "max_new": (int, 16, 1024, 200, "--max-new"),
    "repetition_penalty": (float, 1.0, 2.0, 1.15, "--repetition-penalty"),
    "min_p": (float, 0.0, 0.5, 0.0, "--min-p"),
    "dry": (float, 0.0, 3.0, 0.8, "--dry"),
    "k": (int, 1, 10, 3, "--k"),
    "min_score": (float, 0.0, 1.0, 0.30, "--min-score"),
    "no_facts": (bool, None, None, False, "--no-facts"),
    "no_tools": (bool, None, None, False, "--no-tools"),
    "no_memory": (bool, None, None, False, "--no-memory"),
}


def load_settings():
    try:
        data = json.loads(SETTINGS_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(data):
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, SETTINGS_PATH)


def clean_live(values):
    """Validate + clamp live settings; unknown keys dropped. Raises ValueError on a bad value."""
    out = {}
    for key, val in (values or {}).items():
        if key not in LIVE_SPEC:
            continue
        ty, lo, hi, _, _ = LIVE_SPEC[key]
        if ty is bool:
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be true/false")
            out[key] = val
            continue
        try:
            v = ty(val)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{key} must be a number")
        if v != v or v in (float("inf"), float("-inf")):     # NaN / Infinity: json.loads accepts them
            raise ValueError(f"{key} must be a number")
        out[key] = min(max(v, lo), hi)
    return out

# biggest legit body: a 20 MB PDF as base64 (~27 MB) or 120 s of 48 kHz PCM16 as base64 (~15 MB)
MAX_BODY = 32 * 1024 * 1024
INTERNAL_TOKEN = secrets.token_hex(16)   # run_rag child -> this server (MCP bridge calls)
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
ALLOWED_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}",
                   "http://127.0.0.1:5173", "http://localhost:5173"}     # + the Vite dev server

# Tailnet access: `tailscale serve --bg --https=TS_PORT http://127.0.0.1:PORT` proxies this
# server to https://<machine>.<tailnet>.ts.net:TS_PORT for tailnet devices only. The proxy keeps the
# browser's Host/Origin, so allow exactly this machine's MagicDNS name on that port, nothing broader.
TS_PORT = int(os.environ.get("RION_TS_PORT", "10000"))


def tailnet_name() -> str:
    """This machine's MagicDNS name (e.g. box.tailXXXX.ts.net), or '' if Tailscale isn't up."""
    if os.environ.get("RION_TS_HOST"):
        return os.environ["RION_TS_HOST"].lower().rstrip(".")
    try:
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=5)
        return json.loads(out.stdout)["Self"]["DNSName"].lower().rstrip(".")
    except Exception:
        return ""


TS_HOST = tailnet_name()
if TS_HOST:
    ALLOWED_HOSTS |= {f"{TS_HOST}:{TS_PORT}"}
    ALLOWED_ORIGINS |= {f"https://{TS_HOST}:{TS_PORT}"}

RE_SOURCE = re.compile(r"^\s*\[retrieved\]\s+(\S.*?)\s+\(score ([0-9.]+)\)\s*$")
RE_FACT = re.compile(r"^\s*\[fact-tool\]\s+field=(\S+)\s+entities=(.*)$")
RE_WEB = re.compile(r"^\s*\[web\]\s+(\S+)\s+\|\s*(.*)$")
RE_STATS = re.compile(r"^\s*\((\d+) tokens, ([0-9.]+) tok/s\)\s*$")
PROMPT = "you> "
ANSWER_PREFIX = "rion> "


def unit_active(unit):
    r = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating", "reloading")


def list_models():
    out = []
    for d in sorted((ROOT / "checkpoints").iterdir()):
        best = d / "best.pt"
        if not best.exists() or d.name.startswith("mouth"):
            continue
        size = "4b" if "4b" in d.name else "500m"
        out.append({"id": f"checkpoints/{d.name}/best.pt", "name": d.name, "size": size,
                    "think": "think" in d.name})
    return out


GPU_CHOICES = ("", "0", "1")


def ckpt_ok(ckpt) -> bool:
    """Only the default or a model from list_models(). A .pt file is a pickle: loading it runs code,
    so an API caller must not be able to point the model at any file on disk."""
    return isinstance(ckpt, str) and (ckpt == DEFAULT_CKPT or any(m["id"] == ckpt for m in list_models()))


class RagWorker:
    """Owns the run_rag child process; one turn at a time."""

    def __init__(self):
        self.proc = None
        self.state = "down"          # down | loading | ready | busy | error
        self.error = None
        self.ckpt = DEFAULT_CKPT
        self.think = False
        self.gpu = os.environ.get("RION_WEB_GPU", "")
        saved = load_settings()                          # last choices from the Settings panel
        self.live = clean_live(saved.get("live", {}))
        if saved.get("ckpt") and ckpt_ok(saved["ckpt"]):
            self.ckpt = saved["ckpt"]
        self.think = bool(saved.get("think", False))
        if "gpu" in saved and "RION_WEB_GPU" not in os.environ and str(saved["gpu"]) in GPU_CHOICES:
            self.gpu = str(saved["gpu"])
        self.log = collections.deque(maxlen=200)
        self.listener = None         # queue.Queue for the active turn (None = drain silently)
        self.restarts = 0
        self._line = ""
        self._sent = 0
        self._mu = threading.RLock()
        self._want_up = False
        self._pending = {}           # live settings waiting for the model to be idle
        self.research = wd.clean_research(saved.get("research", {}))
        try:
            self.cloud = cloud_llm.clean_cfg(saved.get("cloud") if isinstance(saved.get("cloud"), dict) else {})
        except ValueError:
            self.cloud = dict(cloud_llm.DEFAULT)

    # ---- lifecycle -------------------------------------------------------------------------
    def device(self):
        return f"cuda:{self.gpu}" if self.gpu != "" else "cpu"

    def start(self, ckpt=None, think=None, gpu=None):
        with self._mu:
            if gpu is not None:
                if str(gpu) not in GPU_CHOICES:
                    raise ValueError("gpu must be CPU (\"\"), 0 or 1")
                if str(gpu) == "1" and unit_active(HEAL_UNIT):
                    raise ValueError("GPU 1 is training (rion-heal-c92); pick CPU or GPU 0")
                self.gpu = str(gpu)
            if ckpt:
                if not ckpt_ok(ckpt):
                    raise ValueError(f"not a model in checkpoints/: {ckpt}")
                self.ckpt = ckpt
            if think is not None:
                self.think = bool(think)
            self.stop()
            size = "4b" if "4b" in self.ckpt else "500m"
            cmd = capped([PY, "-u", "backend/run_rag.py", "--show-sources", "--ckpt", self.ckpt, "--model", size], MEM_MAX)
            if self.gpu not in ("", "0"):
                cmd += ["--dtype", "bf16"]          # T2000 (GPU 0) has no bf16
            if self.think:
                cmd += ["--think"]
            for key, val in self.live.items():
                flag = LIVE_SPEC[key][4]
                if isinstance(val, bool):
                    if val:
                        cmd.append(flag)
                else:
                    cmd += [flag, str(val)]
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=self.gpu,
                       PYTHONUNBUFFERED="1", PYTHONUTF8="1",     # UTF-8 pipes on Windows too (cp1252 there)
                       RION_MCP_URL=f"http://127.0.0.1:{PORT}",
                       RION_INTERNAL_TOKEN=INTERNAL_TOKEN)
            self.log.clear()
            self._pending = {}
            self._line, self._sent = "", 0
            self.state, self.error, self._want_up = "loading", None, True
            self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
            threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def stop(self):
        with self._mu:
            self._want_up = False
            p, self.proc = self.proc, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        self.state = "down"

    # ---- output parsing ----------------------------------------------------------------------
    def _emit(self, ev):
        q = self.listener
        if q is not None:
            q.put(ev)

    def _classify(self, line):
        """A complete diagnostic line (leading whitespace) -> event."""
        if line.startswith("  [context] "):            # /gen echo_ctx: the exact context it read
            try:
                return {"type": "context", "text": json.loads(line[12:])}
            except ValueError:
                return {"type": "note", "text": "(unreadable context line)"}
        m = RE_SOURCE.match(line)
        if m:
            return {"type": "source", "file": m.group(1), "score": float(m.group(2))}
        m = RE_WEB.match(line)
        if m:
            return {"type": "websource", "url": m.group(1), "title": m.group(2).strip()}
        if line.strip() == "[web-retry]":                # the vault answer was a refusal: a web answer follows
            return {"type": "reset", "reason": "searching the web"}
        m = RE_FACT.match(line)
        if m:
            return {"type": "fact", "field": m.group(1), "entities": m.group(2)}
        m = RE_STATS.match(line)
        if m:
            return {"type": "stats", "tokens": int(m.group(1)), "tps": float(m.group(2))}
        p = usage_log.parse_prompt_line(line)
        if p is not None:
            return {"type": "prompt", **p}
        return {"type": "note", "text": line.strip()}

    def _feed(self, text):
        """Char-level state machine. `_line` is the current output line; `_sent` is how much of it
        has already been streamed as answer text. A line is held back (not streamed) only while
        nothing of it has been sent and it could still be a diagnostic ("  [..]", "(..)") or the
        "you> " / "rion> " prompt -- so a space mid-sentence never looks like a diagnostic."""
        pending = []

        def flush():
            if pending:
                self._emit({"type": "token", "t": "".join(pending)})
                pending.clear()

        for ch in text:
            self._line += ch
            line = self._line
            if self.state == "loading":
                if line.endswith(PROMPT):
                    self.state, self._line, self._sent, self.restarts = "ready", "", 0, 0
                    self._apply_pending()
                elif ch == "\n":
                    self.log.append(line.rstrip())
                    self._line = ""
                continue
            if self.state != "busy":
                if ch == "\n":
                    self._line = ""
                continue
            # --- inside a turn ---
            if self._sent == 0:
                if line == PROMPT:                      # turn finished
                    flush()
                    self._line = ""
                    self._finish({"type": "done"})
                    continue
                if line == ANSWER_PREFIX:
                    self._line = ""
                    continue
                if line.startswith((" ", "(")) or PROMPT.startswith(line) or ANSWER_PREFIX.startswith(line):
                    if ch == "\n":                      # held line complete: classify it
                        body = line.rstrip("\n")
                        if body.strip():
                            flush()
                            if body.startswith(" "):
                                self._emit(self._classify(body))
                            elif body.startswith("("):
                                self._emit({"type": "note", "text": body.strip()})
                            else:
                                pending.append(line)
                        self._line = ""
                    continue
            pending.append(line[self._sent:])           # plain answer text: stream it
            self._sent = len(line)
            if ch == "\n":
                self._line, self._sent = "", 0
        flush()

    def _finish(self, ev):
        self._emit(ev)
        self.listener = None
        self.state = "ready"
        self._apply_pending()

    def _apply_pending(self):
        """Settings changed while loading/answering: send them as a silent turn once idle."""
        with self._mu:
            if not self._pending or self.proc is None or self.state != "ready":
                return
            vals, self._pending = self._pending, {}
            self.listener, self.state = None, "busy"
            try:
                self.proc.stdin.write(("/set " + json.dumps(vals) + "\n").encode("utf-8"))
                self.proc.stdin.flush()
            except OSError:
                self.state = "ready"

    def _reader(self, proc):
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        fd = proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                break
            self._feed(dec.decode(chunk))
        rc = proc.wait()
        if proc is not self.proc:                    # replaced on purpose
            return
        tail = "\n".join(list(self.log)[-12:])
        self.error = f"model process exited (code {rc})" + (f":\n{tail}" if tail else "")
        if self.listener is not None:
            self._finish({"type": "error", "message": self.error})
        self.state = "error"
        if self._want_up and self.restarts < 3:      # auto-restart with backoff
            self.restarts += 1
            time.sleep(2 * self.restarts)
            try:
                self.start()
            except Exception as e:                   # noqa: BLE001
                self.error = str(e)

    # ---- turns -------------------------------------------------------------------------------
    def ask(self, message):
        # a silent settings turn (busy, no listener) takes well under a second: wait it out
        for _ in range(50):
            if not (self.state == "busy" and self.listener is None):
                break
            time.sleep(0.1)
        with self._mu:
            if self.state != "ready" or self.proc is None:
                raise RuntimeError(f"model is {self.state}")
            q = queue.Queue()
            self.listener, self.state = q, "busy"
            DREAM["last_turn"] = time.time()
            self.proc.stdin.write((message + "\n").encode("utf-8"))
            self.proc.stdin.flush()
            return q

    def persist(self):
        save_settings({"ckpt": self.ckpt, "think": self.think, "gpu": self.gpu, "live": self.live,
                       "research": self.research, "cloud": self.cloud})

    def set_live(self, values):
        """Apply live settings now if the model is idle; always remembered for the next start."""
        vals = clean_live(values)
        self.live.update(vals)
        # back to default -> drop it so the flag isn't passed
        self.live = {k: v for k, v in self.live.items() if v != LIVE_SPEC[k][3]}
        self.persist()
        if not vals:
            return False
        with self._mu:
            self._pending.update(vals)
        if self.state == "ready":
            self._apply_pending()
            return True
        return False                 # applied as soon as the current load/answer finishes

    def run(self, cmd, on_event=None, timeout=600):
        """One stateless turn (/gen, /plan): relay events, return {"text", "sources", "context"}."""
        q = self.ask(cmd)
        text, sources, context = [], [], None
        while True:
            try:
                ev = q.get(timeout=timeout)
            except queue.Empty:
                raise RuntimeError("timed out waiting for the model")
            if ev["type"] == "token":
                text.append(ev["t"])
            elif ev["type"] == "source":
                sources.append({"file": ev["file"], "score": ev["score"]})
            elif ev["type"] == "context":
                context = ev["text"]
            elif ev["type"] == "error":
                raise RuntimeError(ev["message"])
            if on_event and ev["type"] in ("token", "source", "stats"):
                on_event(ev)
            if ev["type"] == "done":
                return {"text": "".join(text).strip(), "sources": sources, "context": context}

    def wait_ready(self, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.state == "ready":
                return
            if self.state in ("error", "down"):
                break
            time.sleep(0.3)
        raise RuntimeError(f"model is {self.state}")

    def command(self, cmd):
        """/clear and /k N: fire and wait for the prompt to return."""
        q = self.ask(cmd)
        try:
            while q.get(timeout=30)["type"] not in ("done", "error"):
                pass
        except queue.Empty:
            pass


def memsync_soon():
    """A memory card changed on disk: have the running model re-read rion_memory/Remembered/ once it's idle.
    If it's down or still loading, its startup sync picks the card up anyway."""
    def run():
        for _ in range(240):                      # wait out an answer in progress (up to 2 min)
            if WORKER.state == "ready":
                try:
                    WORKER.command("/memsync")
                    return
                except RuntimeError:
                    pass
            if WORKER.state in ("down", "error"):
                return
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()


DREAM = {"last_turn": time.time(), "stamp": "", "last": None}
DREAM_IDLE = 10 * 60          # dream only after 10 quiet minutes
DREAM_EVERY = 5 * 60          # how often the dreamer looks


def dream_loop():
    """Gem #20: while nobody is chatting, work out the many-note answers (src/dreams.py) whenever the company
    notes changed, then have the model re-read them. CPU only and well under a second; never during a turn."""
    from src import dreams
    while True:
        time.sleep(DREAM_EVERY)
        try:
            if time.time() - DREAM["last_turn"] < DREAM_IDLE or REINDEX["state"] == "running":
                continue
            stamp = dreams.vault_stamp(str(VAULT))
            if stamp == DREAM["stamp"]:
                continue
            res = dreams.dream(str(VAULT), report=str(ROOT / dreams.REPORT), state=str(ROOT / dreams.STATE))
            DREAM.update(stamp=stamp, last=res)
            if res["written"] or res["removed"]:
                print(f"dreamed: {len(res['written'])} cards written, {len(res['removed'])} removed, "
                      f"{res['mismatches']} things that don't add up", flush=True)
                memsync_soon()
        except Exception as e:            # noqa: BLE001 -- dreaming must never take the server down
            print(f"dream pass failed: {e}", flush=True)


def remember_reply(card, action):
    fact = mc.fact_of(card)
    return {"new": f"Got it. I'll remember: {fact}",
            "same": f"I already remember that: {fact}",
            "replaced": f"Got it, updated. I'll remember: {fact} (the old version is kept in Notes → Remembered)"}[action]


WORKER = RagWorker()
MCP = MCPManager()
_SYS_CACHE = {"t": 0, "v": None}
REINDEX = {"state": "idle", "message": "", "t": 0.0}
_REINDEX_LOCK = threading.Lock()


def start_reindex():
    """Start a background re-index unless one is already running (raises ValueError if so)."""
    with _REINDEX_LOCK:
        if REINDEX["state"] == "running":
            raise ValueError("a re-index is already running")
        REINDEX.update(state="running", message="Re-indexing your notes…", t=time.time())
    threading.Thread(target=_reindex_job, daemon=True).start()


def _reindex_job():
    """Rebuild data/vault_index.pt (same default command as the README), then reload the model so it
    sees new notes. CPU only and memory-capped, so it never touches the healing GPU."""
    cmd = capped([PY, "backend/run_vault_indexer.py"], "4G")
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    except (OSError, subprocess.TimeoutExpired) as e:
        REINDEX.update(state="error", message=f"Re-indexing didn't finish: {e}", t=time.time())
        return
    if r.returncode != 0:
        REINDEX.update(state="error", message=(r.stdout + r.stderr)[-600:], t=time.time())
        return
    REINDEX.update(message="Reloading Rion with the new index…")
    try:
        WORKER.wait_ready(timeout=900)          # never cut off an answer in progress
        WORKER.start()
        REINDEX.update(state="done", message="Done: Rion can now find the new note.", t=time.time())
    except Exception as e:                      # noqa: BLE001
        REINDEX.update(state="error", message=f"Index rebuilt, but reloading failed: {e}", t=time.time())


def _title_of(file):
    try:
        return wd.read_note(VAULT, file)["title"]
    except ValueError:
        return wd.note_title(file)


def _b64(value, max_bytes: int) -> bytes:
    """Decode a base64 upload from a JSON body, refusing anything over max_bytes."""
    if not isinstance(value, str) or not value:
        raise ValueError("no file data was sent")
    if len(value) > (max_bytes + 2) * 4 // 3 + 4:
        raise ValueError(f"upload is too big (max {max_bytes // (1024 * 1024) or 1} MB)")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("upload isn't valid base64") from None


def research_plan(question: str, s: dict) -> list[dict]:
    """Ask run_rag which known topics and notes the question touches, then lay out the report's parts."""
    raw = WORKER.run("/plan " + json.dumps({"q": question, "k": s["max_topics"] * 2}))["text"]
    try:
        plan = json.loads(raw[raw.index("{"):])
    except ValueError:
        plan = {}
    return wd.plan_sections(question, plan.get("entities", []), plan.get("notes", []), s, _title_of)


def research_part(sec: dict, s: dict, on_event, echo_ctx: bool = False) -> str | None:
    """Write one part of a report with a stateless /gen turn: from its own note ("note" mode) or from
    retrieval. Streams token/source events to on_event, fills sec["text"] and sec["sources"], and
    returns the exact context Rion read when echo_ctx is set (for the training trace)."""
    cmd = {"q": sec["q"], "max_new": s["section_len"], "temp": s["temp"], "k": s["k"], "echo_ctx": echo_ctx}
    sec["sources"] = []
    if sec["mode"] == "note":
        note = wd.read_note(VAULT, sec["file"])
        cmd["text"] = note["content"]
        sec["sources"].append({"file": note["file"], "score": 1.0})
        on_event({"type": "source", "file": note["file"], "score": 1.0})
    else:
        cmd["retrieve"] = True
    r = WORKER.run("/gen " + json.dumps(cmd), on_event)
    sec["text"] = wd.clean_answer(r["text"])
    sec["sources"] += r["sources"]
    return r["context"]


def research_topics(question: str, s: dict) -> list[tuple[str, str]]:
    """Deep style: the topics to cover, as (name, "company" | "topic"). Companies are the fact store's
    entities; a named note's title is a topic; with neither, the question's own subject is the topic."""
    raw = WORKER.run("/plan " + json.dumps({"q": question, "k": s["max_topics"] * 2}))["text"]
    try:
        plan = json.loads(raw[raw.index("{"):])
    except ValueError:
        plan = {}
    ents = {wd.display_entity(e) for e in plan.get("entities", [])}
    names = wd.topics_in(question, plan.get("entities", []), plan.get("notes", []), _title_of)
    topics = [(n, "company" if n in ents else "topic") for n in names] or [(dr.subject_of(question), "topic")]
    return topics[: s["max_topics"]]


def research_part_deep(sec: dict, s: dict, on_event, article: dict | None, web: list[dict], seen: list,
                       on_page: set) -> list[tuple]:
    """Deep style: answer each of the part's sub-questions from its own evidence (the article sentences
    and web snippets that bear on it, plus the vault), keep only what the sources support, and add the
    source's own sentences. Fills sec["text"], sec["sources"], sec["quotes"]; returns the
    (question, context, answer) triples for training traces. `seen` is shared by the whole report.
    The vault is read for the Overview only (or when there are no web sources): read for every part,
    one strong note drowned the part's own evidence and the 500M repeated it everywhere."""
    written, triples, sources = [], [], []
    vault = sec["title"] == "Overview" or not (article or web)
    founded = dict(dr.glance(article)).get("Founded")
    for j, q in enumerate(sec["qs"]):
        ev = sanitize_external(dr.evidence(sec, q, article, web))
        cmd = {"q": q, "max_new": min(s["section_len"], 200), "temp": s["temp"], "k": s["k"],
               "retrieve": vault or not ev, "echo_ctx": True}
        if ev:
            cmd["text"] = ev
        if j:
            on_event({"type": "token", "t": " "})
        r = WORKER.run("/gen " + json.dumps(cmd), on_event)
        answer = dr.framed(q, wd.clean_answer(r["text"]))
        kept = dr.keep_supported(answer, (r["context"] or "") + "\n" + ev, seen, topic=sec["group"],
                                 founded=founded, first=not written)
        triples.append((q, r["context"], answer))
        if not kept:
            continue
        written += kept
        sources += [{"file": x["file"]} for x in r["sources"] if x.get("score", 0) >= 0.3]
        if article and any(line and line in article["text"] for line in ev.splitlines()):
            sources.append({"url": article["url"], "title": article["title"] + " (Wikipedia)"})
        sources += [{"url": w["url"], "title": w["title"]} for w in web if w["content"] in ev]
    sec["text"] = " ".join(written)
    sec["sources"] = sources
    on_page.update(written)
    sec["quotes"] = dr.quotes(sec, article, n=3, skip=on_page)
    return triples


def system_status():
    if time.time() - _SYS_CACHE["t"] < 5 and _SYS_CACHE["v"]:
        return _SYS_CACHE["v"]
    heal = None
    try:
        s = json.loads(HEAL_STATUS.read_text())
        heal = {"step": s.get("step"), "max_steps": 150000, "tok_s": s.get("tok_s"), "loss": s.get("loss"),
                "active": unit_active(HEAL_UNIT), "age_s": round(time.time() - s.get("timestamp", 0))}
    except Exception:
        pass
    gpus = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        for row in out.strip().splitlines():
            i, name, used, total, util = [x.strip() for x in row.split(",")]
            gpus.append({"index": int(i), "name": name, "mem_used": int(used), "mem_total": int(total),
                         "util": int(util)})
    except Exception:
        pass
    v = {"heal": heal, "gpus": gpus}
    _SYS_CACHE.update(t=time.time(), v=v)
    return v


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _internal(self) -> bool:
        """The run_rag child, by its per-launch token (constant-time compare)."""
        return hmac.compare_digest((self.headers.get("X-Rion-Internal") or "").encode("utf-8", "replace"),
                                   INTERNAL_TOKEN.encode())

    def end_headers(self):
        # no other site may frame this app (clickjacking the MCP panel), and no MIME sniffing
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:                       # gem #26: one request can't fill memory
            raise ValueError(f"request is too big (max {MAX_BODY // (1024 * 1024)} MB)")
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    # ---- local-only guard ------------------------------------------------------------------------
    # The MCP endpoints can start local commands, so a web page in some other tab must never be
    # able to reach them. Reject: a Host that isn't this server (DNS rebinding), a cross-site Origin,
    # and any POST that isn't application/json (a cross-site JSON POST needs a CORS preflight, which
    # this server never answers). The run_rag child authenticates with a per-launch token instead.
    def _allowed(self, post: bool) -> bool:
        if self._internal():
            return True
        host = (self.headers.get("Host") or "").lower()
        if host not in ALLOWED_HOSTS:
            return False
        origin = (self.headers.get("Origin") or "").lower()
        if origin and origin not in ALLOWED_ORIGINS:
            return False
        if post and not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
            return False
        return True

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, ev) -> bool:
        try:
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    def do_GET(self):
        path = urlparse(self.path).path
        if not self._allowed(post=False):
            return self._json({"error": "forbidden"}, 403)
        if path == "/api/mcp":
            return self._json({"servers": MCP.snapshot(), "config_path": str(MCP.config_path)})
        if path == "/api/mcp/tools":
            return self._json({"tools": MCP.all_tools()})
        if path == "/api/status":
            w = WORKER
            return self._json({"state": w.state, "error": w.error, "ckpt": w.ckpt, "think": w.think,
                               "device": w.device(), "log": list(w.log)[-8:]})
        if path == "/api/settings":
            w = WORKER
            spec = {k: {"min": v[1], "max": v[2], "default": v[3], "type": v[0].__name__}
                    for k, v in LIVE_SPEC.items()}
            return self._json({"live": {k: w.live.get(k, v[3]) for k, v in LIVE_SPEC.items()},
                               "spec": spec, "ckpt": w.ckpt, "think": w.think, "gpu": w.gpu,
                               "heal_active": unit_active(HEAL_UNIT),
                               "settings_path": str(SETTINGS_PATH), "mcp_path": str(MCP.config_path),
                               "research": w.research, "research_spec": {
                                   k: {"min": v[1] if v[0] is not str else None, "max": v[2], "default": v[3],
                                       "choices": list(v[1]) if v[0] is str else None}
                                   for k, v in wd.RESEARCH_SPEC.items()},
                               "cloud": dict(w.cloud, ready=cloud_llm.ready(w.cloud)[0], why=cloud_llm.ready(w.cloud)[1],
                                             has_key=bool(cloud_llm.key()), key_path=str(cloud_llm.KEY_PATH)),
                               **build_info()})
        if path == "/api/models":
            return self._json({"models": list_models()})
        if path == "/api/speech":
            return self._json({"available": speech.available()})
        try:
            if path == "/api/docs":
                return self._json({"docs": wd.list_docs()})
            if path.startswith("/api/docs/"):
                return self._json(wd.get_doc(path[len("/api/docs/"):]))
            if path == "/api/notes":
                return self._json({"notes": wd.list_notes(VAULT)})
            if path == "/api/note":
                f = (parse_qs(urlparse(self.path).query).get("file") or [""])[0]
                return self._json(wd.read_note(VAULT, f))
            if path == "/api/reindex":
                return self._json(REINDEX)
            if path == "/api/traces":
                return self._json(traces.stats())
            if path == "/api/lessons":
                tools = [f"{t['server']}.{t['name']}" for t in MCP.all_tools() if t["model_ok"]]
                return self._json(dict(lessons.load(30, tools), enabled=WORKER.research["usage_log"]))
            if path == "/api/skills":
                return self._json({"skills": wd.list_skills(ROOT / "skills")})
            if path == "/api/memories":
                cards = [dict(c, fact=mc.fact_of(c)) for c in mc.list_cards(VAULT)]
                return self._json({"memories": sorted(cards, key=lambda c: c.get("since", ""), reverse=True)})
        except ValueError as e:
            return self._json({"error": str(e)}, 404)
        if path == "/api/system":
            return self._json(system_status())
        return self._static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        if not self._allowed(post=True):
            return self._json({"error": "forbidden"}, 403)
        try:
            body = self._body()
        except ValueError as e:
            self.close_connection = True       # the unread body must not be parsed as the next request
            return self._json({"error": str(e)}, 413)
        try:
            if path == "/api/chat":
                return self._chat(body)
            if path.startswith("/api/mcp/"):
                return self._mcp(path[len("/api/mcp/"):], body)
            if path == "/api/model":
                WORKER.start(ckpt=body.get("ckpt"), think=body.get("think"), gpu=body.get("gpu"))
                WORKER.persist()
                return self._json({"ok": True})
            if path == "/api/settings":
                if isinstance(body.get("research"), dict):
                    WORKER.research = wd.clean_research({**WORKER.research, **body["research"]})
                    WORKER.persist()
                if isinstance(body.get("cloud"), dict):
                    WORKER.cloud = cloud_llm.clean_cfg(body["cloud"], WORKER.cloud)
                    WORKER.persist()
                applied = WORKER.set_live(body.get("live") or {})
                return self._json({"ok": True, "applied_now": applied, "research": WORKER.research})
            if path == "/api/docs/save":
                return self._json(wd.save_doc(body))
            if path == "/api/docs/delete":
                wd.delete_doc(str(body.get("id", "")))
                return self._json({"ok": True})
            if path == "/api/docs/to-notes":
                if REINDEX["state"] == "running":       # checked first so no note is written twice
                    raise ValueError("a re-index is already running")
                doc = wd.get_doc(str(body.get("id", "")))
                rel = wd.write_note(VAULT, doc["title"], doc["content"])
                start_reindex()
                return self._json({"ok": True, "file": rel})
            if path == "/api/gen":
                return self._gen(body)
            if path == "/api/research":
                return self._research(body)
            if path == "/api/cloud":
                return self._cloud(body)
            if path == "/api/rate":
                traces.rate(body.get("id"), body.get("rating", 0))
                return self._json({"ok": True})
            if path == "/api/remember":
                card, action = mc.remember(VAULT, str(body.get("text", "")), question=str(body.get("question", "")),
                                           source=f"chat {str(body.get('chat', ''))[:40]}".strip())
                if action != "same":
                    memsync_soon()
                return self._json({"ok": True, "action": action, "file": card["file"], "message": remember_reply(card, action)})
            if path == "/api/forget":
                card = mc.forget(VAULT, str(body.get("file", "")))
                memsync_soon()
                return self._json({"ok": True, "file": card["file"]})
            if path == "/api/clear":
                WORKER.command("/clear")
                return self._json({"ok": True})
            if path == "/api/import/pdf":
                data = _b64(body.get("data"), pdf_import.MAX_BYTES)
                return self._json(pdf_import.pdf_to_markdown(data))
            if path == "/api/transcribe":
                rate = int(body.get("rate") or speech.SAMPLE_RATE)
                if not 8000 <= rate <= 48000:
                    raise ValueError("sample rate must be 8000 to 48000 Hz")
                pcm = _b64(body.get("pcm"), 2 * rate * speech.MAX_SECONDS + 2)
                return self._json({"text": speech.transcribe_pcm16(pcm, rate)})
        except (ValueError, RuntimeError, TypeError) as e:
            return self._json({"error": str(e)}, 409)
        self._json({"error": "not found"}, 404)

    # ---- MCP ----------------------------------------------------------------------------------------
    def _mcp(self, action, body):
        name = str(body.get("name", ""))
        if action == "add":
            MCP.add(name, body.get("config") or {}, replace=bool(body.get("replace")))
        elif action == "import":
            # paste a Claude / Cursor config: {"mcpServers": {...}} or a bare {name: cfg}
            raw = body.get("json")
            data = json.loads(raw) if isinstance(raw, str) else raw
            servers = (data or {}).get("mcpServers", data) if isinstance(data, dict) else None
            if not isinstance(servers, dict) or not servers:
                raise ValueError('paste {"mcpServers": {"name": {...}}}')
            added, skipped = [], []
            for n, cfg in servers.items():
                if n in MCP.servers and not body.get("replace"):
                    skipped.append(n)
                    continue
                MCP.add(n, cfg, replace=True)
                added.append(n)
            return self._json({"added": added, "skipped": skipped, "servers": MCP.snapshot()})
        elif action == "remove":
            MCP.remove(name)
        elif action == "toggle":
            MCP.set_enabled(name, bool(body.get("enabled")))
        elif action == "reconnect":
            MCP.reconnect(name)
        elif action == "call":
            server, tool = str(body.get("server", "")), str(body.get("tool", ""))
            args = body.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("args must be a JSON object")
            by_model = self._internal()
            if by_model and not any(t["server"] == server and t["name"] == tool and t["model_ok"]
                                    for t in MCP.all_tools()):
                raise ValueError(f"the model may not call {server}.{tool} on its own "
                                 "(not marked read-only; set model_tools to \"all\" for that server to allow it)")
            model_turn = by_model and WORKER.state == "busy"
            if model_turn:                      # the model called it mid-answer: show it in the chat
                WORKER._emit({"type": "tool", "phase": "start", "server": server, "tool": tool, "args": args,
                              "by": "model"})
            r = MCP.call(server, tool, args, timeout=float(body.get("timeout", 60)))
            if model_turn:
                WORKER._emit({"type": "tool", "phase": "end", "server": server, "tool": tool, "ok": r["ok"],
                              "text": r["text"][:20000], "ms": r["ms"], "by": "model"})
            return self._json(r)
        else:
            return self._json({"error": "not found"}, 404)
        return self._json({"ok": True, "servers": MCP.snapshot()})

    # ---- chat -----------------------------------------------------------------------------------------
    def _chat(self, body):
        msg = " ".join(str(body.get("message", "")).split())[:4000]
        tool = body.get("tool") if isinstance(body.get("tool"), dict) else None
        file = body.get("file") if isinstance(body.get("file"), dict) else None
        if not msg and not tool and not file:
            return self._json({"error": "empty message"}, 400)
        if tool is None and file is None and mc.is_remember(msg):
            # "remember that ...": save a memory card instead of asking the model (it would only make up a reply)
            card, action = mc.remember(VAULT, msg, source=f"chat {str(body.get('chat', ''))[:40]}".strip())
            if action != "same":
                memsync_soon()
            self._sse_start()
            if self._sse({"type": "token", "t": remember_reply(card, action)}):
                self._sse({"type": "done", "secs": 0, "memory": card["file"]})
            return
        if msg.lower() in ("exit", "quit") or msg.startswith("/"):
            msg = f'"{msg}"'                    # a chat message is never a REPL command (exit, /set, /gen...)
        if tool is None and body.get("regenerate") is True:
            msg = "/regen " + msg               # drop the previous answer from Rion's memory, ask again
        t0 = time.time()

        if tool is None and file is not None:
            # a dropped text file: Rion answers from it instead of the vault (run_rag caps its length)
            name = " ".join(str(file.get("name", "file")).split())[:80]
            ctx = str(file.get("text", ""))[:20000]
            try:
                q = WORKER.ask("/ctx " + json.dumps({"q": msg or "Summarize this file.", "context": ctx, "label": f"File {name}"}))
            except RuntimeError as e:
                return self._json({"error": str(e)}, 409)
            self._sse_start()
            return self._stream(q, t0, trace={"kind": "file", "q": msg or "Summarize this file.", "ctx": ctx,
                                              "meta": {"file": name}},
                                usage=usage_log.Turn("file", msg or "Summarize this file.", WORKER.ckpt))

        if tool is None:
            try:
                q = WORKER.ask(msg)
            except RuntimeError as e:
                return self._json({"error": str(e)}, 409)
            self._sse_start()
            return self._stream(q, t0, usage=usage_log.Turn("chat", msg, WORKER.ckpt))

        # --- tool turn: run the MCP tool, show it, then let Rion answer FROM its result ---
        server, tname = str(tool.get("server", "")), str(tool.get("tool", ""))
        args = tool.get("args") if isinstance(tool.get("args"), dict) else {}
        self._sse_start()
        if not self._sse({"type": "tool", "phase": "start", "server": server, "tool": tname, "args": args, "by": "user"}):
            return
        try:
            r = MCP.call(server, tname, args)
        except (ValueError, RuntimeError) as e:
            r = {"ok": False, "is_error": True, "text": str(e), "ms": 0}
        if not self._sse({"type": "tool", "phase": "end", "server": server, "tool": tname, "ok": r["ok"],
                          "text": r["text"][:20000], "ms": r["ms"], "by": "user"}):
            return
        if not msg:
            self._sse({"type": "done", "secs": round(time.time() - t0, 2)})
            return
        ctx = r["text"] if r["ok"] else f"The tool {server}.{tname} failed: {r['text']}"
        try:
            q = WORKER.ask("/ctx " + json.dumps({"q": msg, "context": ctx}))
        except RuntimeError as e:
            self._sse({"type": "note", "text": f"Rion couldn't answer ({e}); showing the tool result only."})
            self._sse({"type": "done", "secs": round(time.time() - t0, 2)})
            return
        turn = usage_log.Turn("tool", msg, WORKER.ckpt)
        turn.tools.append(f"{server}.{tname}")
        self._stream(q, t0, trace={"kind": "tool", "q": msg, "ctx": ctx, "meta": {"server": server, "tool": tname}}
                     if r["ok"] else None, usage=turn)

    def _cloud(self, body):
        """Ask the cloud model you set up (gem #33): only when you click "Ask the cloud", and only
        the question goes out."""
        q = " ".join(str(body.get("message", "")).split())[:2000]
        if not q:
            return self._json({"error": "empty question"}, 400)
        ok, why = cloud_llm.ready(WORKER.cloud)
        if not ok:
            return self._json({"error": why}, 409)      # not set up: nothing was sent
        t0 = time.time()
        turn = usage_log.Turn("cloud", q, WORKER.cloud.get("model", ""))
        try:
            r = cloud_llm.ask(WORKER.cloud, q)
        except RuntimeError as e:
            turn.error = True
            self._log_usage(turn, "", t0)
            return self._json({"error": str(e)}, 502)
        self._log_usage(turn, r["text"], t0)
        return self._json(r)

    @staticmethod
    def _log_usage(turn, answer, t0, stopped=False):
        """Save one usage record (gem #31). Bookkeeping: a full disk or an odd event never breaks a turn."""
        if not WORKER.research["usage_log"]:
            return
        try:
            usage_log.save(turn.record(answer, time.time() - t0, stopped))
        except Exception as e:                  # noqa: BLE001
            print(f"usage log: {e}", flush=True)

    # ---- documents: AI edits ------------------------------------------------------------------------
    def _gen(self, body):
        q = " ".join(str(body.get("q", "")).split())[:1000]
        if not q:
            return self._json({"error": "empty instruction"}, 400)
        cmd = {"q": q, "text": str(body.get("text", ""))[:20000], "retrieve": bool(body.get("retrieve")),
               "max_new": body.get("max_new", 200), "temp": body.get("temp", WORKER.live.get("temp", 0.3))}
        try:                                    # numbers only: NaN or text would reach the sampler
            cmd["max_new"] = min(max(int(cmd["max_new"]), 16), 1024)
            cmd["temp"] = float(cmd["temp"])
            if cmd["temp"] != cmd["temp"] or abs(cmd["temp"]) == float("inf"):
                raise ValueError
            cmd["temp"] = min(max(cmd["temp"], 0.0), 2.0)
        except (TypeError, ValueError, OverflowError):
            return self._json({"error": "max_new and temp must be numbers"}, 400)
        t0 = time.time()
        try:
            qq = WORKER.ask("/gen " + json.dumps(cmd))
        except RuntimeError as e:
            return self._json({"error": str(e)}, 409)
        self._sse_start()
        return self._stream(qq, t0)

    # ---- research ------------------------------------------------------------------------------------
    def _research(self, body):
        """SSE: stage, plan, then per part section start / source / token / section end, then
        summary and done (doc_id, trace_id). The report is saved as a document of kind research."""
        question = " ".join(str(body.get("question", "")).split())[:400]
        if not question:
            return self._json({"error": "empty question"}, 400)
        overrides = body.get("settings") if isinstance(body.get("settings"), dict) else {}
        s = wd.clean_research({**WORKER.research, **overrides})
        if WORKER.state != "ready":
            try:
                WORKER.wait_ready(timeout=5)
            except RuntimeError as e:
                return self._json({"error": str(e)}, 409)
        t0 = time.time()
        self._sse_start()
        group = traces.new_id() if s["save_traces"] else None    # one trace group per report
        if s["style"] == "deep":
            return self._research_deep(question, s, t0, group)
        try:
            if not self._sse({"type": "stage", "text": "Planning"}):
                return
            sections = research_plan(question, s)
            if not sections:
                self._sse({"type": "error", "message": "Rion found no notes related to that question."})
                return
            if not self._sse({"type": "plan", "entities": list(dict.fromkeys(x["group"] for x in sections if x["group"])),
                              "sections": [{"title": x["title"], "group": x["group"]} for x in sections]}):
                return
            for i, sec in enumerate(sections):
                if not self._sse({"type": "section", "i": i, "phase": "start"}):
                    return
                gone = []

                def relay(ev, i=i):
                    if ev["type"] in ("token", "source") and not gone and not self._sse({**ev, "i": i}):
                        gone.append(True)

                ctx = research_part(sec, s, relay, echo_ctx=bool(group))
                if gone:                                    # the client left
                    return
                if group:
                    traces.log("research", sec["q"], ctx, sec["text"], group=group,
                               meta={"question": question, "part": sec["title"], "topic": sec["group"], "model": WORKER.ckpt})
                if not self._sse({"type": "section", "i": i, "phase": "end", "text": sec["text"]}):
                    return
            summary = wd.key_findings(sections) if s["summary"] else ""
            if summary and not self._sse({"type": "summary", "t": summary}):
                return
            secs = round(time.time() - t0, 1)
            md, sources = wd.build_report(question, sections, summary or None, s, _title_of,
                                          datetime.now().strftime("%b %-d, %Y"))
            doc = wd.save_doc({"title": question[:120], "content": md, "kind": "research",
                               "meta": {"question": question, "sources": sources, "settings": s, "secs": secs,
                                        "sections": len(sections), "model": WORKER.ckpt, "trace_id": group}})
            self._sse({"type": "done", "doc_id": doc["id"], "secs": secs, "trace_id": group})
        except (RuntimeError, ValueError) as e:
            self._sse({"type": "error", "message": str(e)})

    def _research_deep(self, question, s, t0, group):
        """The long report: same SSE events as the short one, plus "stage" lines while sources are fetched."""
        try:
            if not self._sse({"type": "stage", "text": "Planning"}):
                return
            topics = research_topics(question, s)
            sections = dr.outline(topics, s["depth"])
            if not self._sse({"type": "plan", "entities": [t for t, _ in topics],
                              "sections": [{"title": x["title"], "group": x["group"]} for x in sections]}):
                return
            articles, web, seen, on_page = {}, {name: [] for name, _ in topics}, [], set()
            if s["web"]:
                for name, _ in topics:
                    if not self._sse({"type": "stage", "text": f"Reading about {name}"}):
                        return
                    try:
                        articles[name] = web_search.wikipedia_article(name)
                    except Exception:                       # noqa: BLE001 -- no article is fine
                        articles[name] = None
            for i, sec in enumerate(sections):
                if not self._sse({"type": "section", "i": i, "phase": "start"}):
                    return
                hits = []
                if s["web"] and sec["web"]:
                    try:
                        hits = [{**h, "content": sanitize_external(h["content"])} for h in web_search.search(sec["web"], n=3)]
                    except RuntimeError:
                        hits = []
                    web[sec["group"]] += [h for h in hits if h["url"] not in {w["url"] for w in web[sec["group"]]}]
                gone = []

                def relay(ev, i=i):
                    if ev["type"] in ("token", "source") and not gone and not self._sse({**ev, "i": i}):
                        gone.append(True)

                triples = research_part_deep(sec, s, relay, articles.get(sec["group"]), hits, seen, on_page)
                if gone:
                    return
                if group:
                    for q, ctx, ans in triples:
                        traces.log("research", q, ctx, ans, group=group,
                                   meta={"question": question, "part": sec["title"], "topic": sec["group"], "model": WORKER.ckpt})
                if not self._sse({"type": "section", "i": i, "phase": "end", "text": sec["text"]}):
                    return
            summary = wd.key_findings(sections) if s["summary"] else ""
            if summary and not self._sse({"type": "summary", "t": summary}):
                return
            secs = round(time.time() - t0, 1)
            md, sources = dr.build_long_report(question, sections, summary or None, s, _title_of,
                                               datetime.now().strftime("%b %-d, %Y"), articles, web)
            doc = wd.save_doc({"title": question[:120], "content": md, "kind": "research",
                               "meta": {"question": question, "sources": sources, "settings": s, "secs": secs,
                                        "sections": len(sections), "model": WORKER.ckpt, "trace_id": group}})
            self._sse({"type": "done", "doc_id": doc["id"], "secs": secs, "trace_id": group})
        except (RuntimeError, ValueError) as e:
            self._sse({"type": "error", "message": str(e)})

    def _stream(self, q, t0, trace=None, usage=None):
        """Relay one chat turn. `trace` ({kind, q, ctx, meta}): save the answer as a rateable
        training example (when the setting is on) and send its id with `done`. `usage`
        (usage_log.Turn): note how the turn went, for Settings -> Data -> Lessons (gem #31)."""
        answer = []
        while True:
            try:
                ev = q.get(timeout=600)
            except queue.Empty:
                ev = {"type": "error", "message": "timed out waiting for the model"}
            if ev["type"] == "token":
                answer.append(ev["t"])
            if usage is not None:
                try:
                    usage.see(ev)
                except Exception:               # noqa: BLE001  bookkeeping mustn't break the chat
                    pass
                if ev["type"] in ("done", "error"):
                    self._log_usage(usage, wd.clean_answer("".join(answer)), t0)
            if ev["type"] == "done":
                ev["secs"] = round(time.time() - t0, 2)
                if trace and WORKER.research["save_traces"]:
                    tid = traces.log(trace["kind"], trace["q"], trace["ctx"], wd.clean_answer("".join(answer)),
                                     meta=dict(trace.get("meta") or {}, model=WORKER.ckpt))
                    if tid:
                        ev["trace_id"] = tid
            if not self._sse(ev):
                if usage is not None and ev["type"] not in ("done", "error"):
                    self._log_usage(usage, wd.clean_answer("".join(answer)), t0, stopped=True)
                return                          # client left; the worker drains the turn itself
            if ev["type"] in ("done", "error"):
                return

    def _static(self, path):
        if not DIST.exists():
            return self._json({"error": "UI not built: cd frontend && npm run build"}, 503)
        f = (DIST / path.lstrip("/")).resolve()
        if not f.is_relative_to(DIST.resolve()) or not f.is_file():   # not a prefix test: dist-old/ would pass
            f = DIST / "index.html"             # SPA fallback
        data = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        if "/assets/" in str(f):
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        self.end_headers()
        self.wfile.write(data)


def main():
    try:
        MCP.load()                          # connect configured MCP servers (in the background)
    except ValueError as e:
        print(f"MCP config problem: {e}", flush=True)
    if "--no-model" not in sys.argv:
        WORKER.start()
    if "--no-dreams" not in sys.argv:
        threading.Thread(target=dream_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    print(f"Rion web: http://127.0.0.1:{PORT}  (model on {WORKER.device()}, "
          f"{len(MCP.servers)} MCP servers from {MCP.config_path})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        WORKER.stop()
        MCP.shutdown()


if __name__ == "__main__":
    os.chdir(ROOT)  # data/, checkpoints/ and the vault are relative to the repo root
    main()
