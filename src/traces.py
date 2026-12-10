"""Answers worth learning from, saved as (question, context, answer) training examples.

rion_web logs research parts and file/tool answers here; you rate them in the app; only the ones
you rated up are exported for fine-tuning (cycles/traces_to_sft.py). Append-only JSON lines, one
file per month in data/traces/:

    {"id": "...", "ts": "...", "kind": "research"|"file"|"tool", "q": "...", "ctx": "..."|null,
     "a": "...", "group": "..."|null, "meta": {...}}    an example
    {"id": "...", "ts": "...", "rating": 1|-1|0}         a rating (the latest one wins)

A research report logs one example per part, all sharing a `group` id; rating the group rates
every part in it.
"""
import json
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "data" / "traces"
_lock = threading.Lock()
_ID = re.compile(r"^[0-9a-f]{12}$")


def new_id() -> str:
    return secrets.token_hex(6)


def _append(rec: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _lock, open(DIR / f"{datetime.now():%Y-%m}.jsonl", "a", encoding="utf-8") as f:
        f.write(line)


def log(kind: str, q: str, ctx: str | None, a: str, group: str | None = None, meta: dict | None = None) -> str | None:
    """Save one example and return its id, or None if there's no answer worth keeping."""
    if not q.strip() or not a.strip():
        return None
    tid = new_id()
    _append({"id": tid, "ts": datetime.now().isoformat(timespec="seconds"), "kind": kind,
             "q": q, "ctx": ctx, "a": a, "group": group, "meta": meta or {}})
    return tid


def rate(tid: str, rating: int) -> None:
    """Rate an example, or a whole research report by its group id."""
    if not isinstance(tid, str) or not _ID.match(tid):
        raise ValueError("bad trace id")
    _append({"id": tid, "ts": datetime.now().isoformat(timespec="seconds"),
             "rating": max(-1, min(1, int(rating)))})


def load() -> list[dict]:
    """Every example with its latest rating (its own, else its group's; 0 = unrated), oldest first."""
    examples, ratings = {}, {}
    for f in sorted(DIR.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue                    # a half-written last line after a crash
            if "rating" in r:
                ratings[r["id"]] = r["rating"]
            elif "q" in r:
                examples[r["id"]] = r
    return [dict(e, rating=ratings.get(i, ratings.get(e.get("group") or "", 0))) for i, e in examples.items()]


def stats() -> dict:
    ex = load()
    return {"total": len(ex), "up": sum(e["rating"] > 0 for e in ex), "down": sum(e["rating"] < 0 for e in ex),
            "dir": str(DIR)}
