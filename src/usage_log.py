"""A small record of how each chat turn went, for src/lessons.py (gem #31).

Chats themselves live only in the browser, so the server keeps this instead: one JSON line per
turn in data/usage/YYYY-MM.jsonl (git-ignored, never leaves this machine):

    {"ts": "...", "kind": "chat"|"file"|"tool"|"cloud", "q": "<first 200 chars>",
     "route": "vault"|"web"|"web-retry"|"fact"|"about-me"|"no-retrieval"|"none"|"file"|"tool"|"cloud",
     "outcome": "answered"|"refused"|"empty"|"error"|"stopped" (you left or pressed stop), "sources": n, "web": n,
     "tools": ["server.tool", ...], "thought_retry": bool, "secs": s, "tps": t, "model": "...",
     "prompt": {"tokens": n, "prefill_ms": ms, "ctx": n, "dropped": n, "tool_calls": n, "tool_ms": ms, "fill": 0-1}}

"prompt" (v0.29.0) is there only when the model read a prompt (not calc, fact or date answers): how long the
prompt was, how long reading it took, how full the context got, how many older turns were dropped to fit,
and the tools' share. It is the baseline gem #41 (cache reuse, compaction) gets measured against.

Turned off in Settings -> Data ("Keep a usage log").
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timedelta
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "data" / "usage"
_lock = threading.Lock()

# What Rion says when it can't answer (run_rag's refusal() and the model's own trained refusal).
REFUSAL = re.compile(r"\b(i (do not|don't|couldn't|could not) (know|find)|nothing i found answers|"
                     r"no answer returned|the context does not contain)\b", re.I)


def outcome(answer: str, error: bool = False, stopped: bool = False) -> str:
    if error:
        return "error"
    if stopped:
        return "stopped"
    a = answer.strip()
    if not a:
        return "empty"
    return "refused" if REFUSAL.search(a) else "answered"


PROMPT_FIELDS = ("tokens", "prefill_ms", "ctx", "dropped", "tool_calls", "tool_ms")
_PROMPT_RE = re.compile(r"^\s+\[prompt\] " + " ".join(f"{k}=(\\d+)" for k in PROMPT_FIELDS) + r"\s*$")


def prompt_line(stats: dict) -> str:
    """The diagnostic line run_rag prints after an answer; rion_web reads it back with parse_prompt_line."""
    return "  [prompt] " + " ".join(f"{k}={int(stats.get(k) or 0)}" for k in PROMPT_FIELDS)


def parse_prompt_line(line: str) -> dict | None:
    m = _PROMPT_RE.match(line or "")
    return dict(zip(PROMPT_FIELDS, map(int, m.groups()))) if m else None


class Turn:
    """Collects one turn's events (the same dicts rion_web streams to the browser)."""

    def __init__(self, kind: str, q: str, model: str = ""):
        self.kind, self.q, self.model = kind, q, model
        self.sources = self.web = 0
        self.tools: list[str] = []
        self.web_retry = self.thought_retry = self.fact = self.about_me = self.gated = False
        self.tps = 0.0
        self.error = False
        self.prompt: dict | None = None

    def see(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "source":
            self.sources += 1
        elif t == "websource":
            self.web += 1
        elif t == "reset":
            self.web_retry = True
        elif t == "fact":
            self.fact = True
        elif t == "tool" and ev.get("phase") == "start":
            self.tools.append(f"{ev.get('server', '')}.{ev.get('tool', '')}")
        elif t == "stats":
            try:
                self.tps = float(ev.get("tps") or 0)
            except (TypeError, ValueError):
                pass
        elif t == "prompt":
            try:
                p = {k: int(ev[k]) for k in PROMPT_FIELDS}
            except (KeyError, TypeError, ValueError):
                return
            p["fill"] = round(p["tokens"] / p["ctx"], 2) if p["ctx"] > 0 else 0.0
            self.prompt = p
        elif t == "error":
            self.error = True
        elif t == "note":
            text = str(ev.get("text", ""))
            if "thought-only answer" in text:
                self.thought_retry = True
            elif "[about-me]" in text:
                self.about_me = True
            elif "[gate:" in text:
                self.gated = True

    def route(self) -> str:
        if self.kind in ("file", "tool", "cloud"):
            return self.kind
        if self.web_retry:
            return "web-retry"
        if self.web:
            return "web"
        if self.fact:
            return "fact"
        if self.about_me:
            return "about-me"
        if self.sources:
            return "vault"
        return "no-retrieval" if self.gated else "none"

    def record(self, answer: str, secs: float, stopped: bool = False) -> dict:
        rec = self._record(answer, secs, stopped)
        if self.prompt:
            rec["prompt"] = self.prompt
        return rec

    def _record(self, answer: str, secs: float, stopped: bool) -> dict:
        return {"ts": datetime.now().isoformat(timespec="seconds"), "kind": self.kind, "q": self.q[:200],
                "route": self.route(), "outcome": outcome(answer, self.error, stopped), "sources": self.sources,
                "web": self.web, "tools": self.tools, "thought_retry": self.thought_retry,
                "secs": round(float(secs), 2), "tps": round(self.tps, 1), "model": self.model}


def save(rec: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _lock, open(DIR / f"{datetime.now():%Y-%m}.jsonl", "a", encoding="utf-8") as f:
        f.write(line)


def load(days: int = 30, now: datetime | None = None, folder: Path | None = None) -> list[dict]:
    """Turns from the last `days` days, oldest first. Bad lines (a crash mid-write) are skipped."""
    folder = folder or DIR
    cutoff = ((now or datetime.now()) - timedelta(days=days)).isoformat(timespec="seconds")
    out = []
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and str(r.get("ts", "")) >= cutoff:
                out.append(r)
    return out
