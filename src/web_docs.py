"""Documents, vault notes and research-report helpers for rion_web.py.

No web or model code here: rion_web owns the HTTP routes and the run_rag child, this module owns
the files. Documents live in ~/.config/rion/docs/<12-hex id>.json:
    {"id", "title", "content" (Markdown), "kind": "doc" | "research", "meta": {...},
     "created", "updated"}   (ISO-8601 times)
Vault notes (rion_memory/) are read-only here, except write_note(), which adds a new note under
10-Docs/ when the user asks for a document to be added to their notes.
"""
from __future__ import annotations

import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

DOCS_DIR = Path(os.environ.get("RION_DOCS", Path.home() / ".config" / "rion" / "docs"))
NOTES_SUBDIR = "10-Docs"
_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_DOC = 2_000_000                     # chars; a document is text, not a dataset


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---- documents ------------------------------------------------------------------------------------
def _doc_path(doc_id: str) -> Path:
    if not _ID.match(str(doc_id or "")):
        raise ValueError("bad document id")
    return DOCS_DIR / f"{doc_id}.json"


def _words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def list_docs() -> list[dict]:
    out = []
    if DOCS_DIR.exists():
        for p in DOCS_DIR.glob("*.json"):
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            out.append({"id": d["id"], "title": d.get("title") or "Untitled", "kind": d.get("kind", "doc"),
                        "created": d.get("created"), "updated": d.get("updated"),
                        "words": _words(d.get("content", "")),
                        "question": (d.get("meta") or {}).get("question")})
    return sorted(out, key=lambda d: d.get("updated") or "", reverse=True)


def get_doc(doc_id: str) -> dict:
    p = _doc_path(doc_id)
    if not p.exists():
        raise ValueError("document not found")
    return json.loads(p.read_text())


def save_doc(data: dict) -> dict:
    content = str(data.get("content", ""))
    if len(content) > MAX_DOC:
        raise ValueError("document is too large")
    doc_id = data.get("id") or secrets.token_hex(6)
    p = _doc_path(doc_id)
    old = json.loads(p.read_text()) if p.exists() else {}
    title = " ".join(str(data.get("title") or "").split())[:200] or old.get("title") or "Untitled"
    kind = data.get("kind") or old.get("kind") or "doc"
    if kind not in ("doc", "research"):
        raise ValueError("bad document kind")
    doc = {"id": doc_id, "title": title, "content": content, "kind": kind,
           "meta": data.get("meta") if isinstance(data.get("meta"), dict) else old.get("meta", {}),
           "created": old.get("created") or _now(), "updated": _now()}
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    os.replace(tmp, p)
    return doc


def delete_doc(doc_id: str) -> None:
    p = _doc_path(doc_id)
    if p.exists():
        p.unlink()


# ---- vault notes ----------------------------------------------------------------------------------
def note_title(file: str, content: str | None = None) -> str:
    if content:
        for line in content.splitlines()[:40]:
            if line.startswith("# "):
                return re.sub(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", lambda m: m.group(2) or m.group(1),
                              line[2:]).strip()
    return Path(file).stem.replace("-", " ").replace("_", " ")


def list_notes(vault: Path) -> list[dict]:
    out = []
    for p in sorted(vault.rglob("*.md")):
        parts = p.relative_to(vault).parts
        if any(part.startswith(".") for part in parts):
            continue
        rel = "/".join(parts)
        # memory cards are named by key + id ("where-is-cc3694"): their heading is the real title
        content = p.read_text(encoding="utf-8", errors="replace") if parts[0] == "Remembered" else None
        out.append({"file": rel, "title": note_title(rel, content), "folder": "/".join(parts[:-1])})
    return out


def read_note(vault: Path, file: str) -> dict:
    root = vault.resolve()
    f = (root / str(file)).resolve()
    if not str(f).startswith(str(root) + os.sep) or f.suffix != ".md" or not f.is_file():
        raise ValueError("note not found")
    text = f.read_text(errors="replace")[:MAX_DOC]
    rel = f.relative_to(root).as_posix()
    return {"file": rel, "title": note_title(rel, text), "content": text}


def _slug(title: str) -> str:
    s = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "-")
    return re.sub(r"-{2,}", "-", s)[:80] or "Untitled"


def write_note(vault: Path, title: str, content: str) -> str:
    """Add a document to the vault as a new note; returns its vault-relative path."""
    d = vault / NOTES_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    base, n = _slug(title), 1
    p = d / f"{base}.md"
    while p.exists():
        n += 1
        p = d / f"{base}-{n}.md"
    body = content if content.lstrip().startswith("# ") else f"# {title}\n\n{content}"
    p.write_text(f"---\ntype: doc\nsource: rion-docs\ncreated: {datetime.now().date().isoformat()}\n---\n\n{body}\n")
    return p.relative_to(vault).as_posix()


# ---- research -------------------------------------------------------------------------------------
# name: (type, min / choices, max, default)
RESEARCH_SPEC = {
    "depth": (int, 1, 4, 2),             # aspects per topic
    "max_topics": (int, 1, 6, 3),
    "k": (int, 1, 6, 3),                 # notes read per section
    "section_len": (int, 48, 400, 160),  # max tokens per section
    "summary": (bool, None, None, True),
    "temp": (float, 0.0, 1.0, 0.3),
    "citations": (str, ("numbers", "names"), None, "numbers"),
    "save_traces": (bool, None, None, True),  # keep research/file/tool answers as rateable training examples
    "style": (str, ("deep", "short"), None, "deep"),   # deep: the long page (src/deep_report.py)
    "web": (bool, None, None, True),         # deep: read the topic's Wikipedia article and search the web
    "usage_log": (bool, None, None, True),   # note how each chat turn went (data/usage/, gem #31 lessons)
}

ASPECTS = [("Overview", "What is {e}?"),
           ("History", "When was {e} founded, and by whom?"),
           ("Known for", "What is {e} best known for?"),
           ("Today", "What is {e} doing today?")]


def clean_research(values: dict) -> dict:
    out = {}
    for key, (ty, lo, hi, default) in RESEARCH_SPEC.items():
        v = (values or {}).get(key, default)
        try:
            if ty is bool:
                v = v.strip().lower() in ("1", "true", "on", "yes") if isinstance(v, str) else bool(v)
            elif ty is str:
                v = v if v in lo else default
            else:
                v = ty(v)
                if v != v or v in (float("inf"), float("-inf")):    # NaN / Infinity (json.loads accepts them)
                    raise ValueError
                v = min(max(v, lo), hi)
        except (TypeError, ValueError):
            v = default
        out[key] = v
    return out


def display_entity(name: str) -> str:
    """A readable topic name. /plan sends the fact store's display names; this only tidies a bare
    canonical key ("land-rover" -> "Land Rover") if one slips through."""
    s = str(name).replace("_", " ").strip()
    if s.islower():
        s = s.replace("-", " ")
    return s.title() if s.islower() else s


def topics_in(question: str, entities: list, notes: list[dict], title_of) -> list[str]:
    """Named topics, in question order: the fact store's entities, plus any retrieved note whose
    title (or that title's first word) the question names as a whole word. The second part catches
    topics that aren't companies, which the fact store doesn't know."""
    def words(t: str) -> str:                   # "Mercedes-Benz?" -> "mercedes benz"
        return " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())

    q = f" {words(question)} "
    found: dict[str, int] = {}
    for e in entities:
        name = display_entity(e)
        found.setdefault(name, q.find(f" {words(name).split()[0]} "))
    have = {n.lower() for n in found} | {n.lower().split()[0] for n in found}
    for n in notes:
        title = title_of(n["file"])
        for key in (title.lower(), title.lower().split()[0] if title.split() else ""):
            if len(key) >= 3 and f" {key} " in q and title.lower() not in have and key not in have:
                found[title] = q.find(f" {key} ")
                have |= {title.lower(), key}
                break
    return [n for n, _ in sorted(found.items(), key=lambda kv: kv[1] if kv[1] >= 0 else 10**6)]


def key_findings(sections: list[dict]) -> str:
    """One bullet per topic (or per part, for a single topic): the first sentence each part wrote.
    Deterministic on purpose: asked to summarise, the 500M mixed facts across topics."""
    groups = list(dict.fromkeys(x.get("group") for x in sections if x.get("text")))

    def first(t: str) -> str:
        return re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0]

    if len(groups) > 1:
        return "\n".join(f"- **{g}:** " + first(next(x["text"] for x in sections if x.get("group") == g and x.get("text")))
                         for g in groups)
    return "\n".join(f"- {first(x['text'])}" for x in sections if x.get("text"))


def plan_sections(question: str, entities: list, notes: list[dict], s: dict, title_of) -> list[dict]:
    """Entity questions -> one group per entity, one section per aspect (Overview, History, ...).
    Anything else -> one section per relevant note, answering the question from that note alone."""
    topics = topics_in(question, entities, notes, title_of)
    if topics:
        out = []
        for name in topics[: s["max_topics"]]:
            for aspect, tmpl in ASPECTS[: s["depth"]]:
                out.append({"group": name, "title": aspect if s["depth"] > 1 else name,
                            "q": tmpl.format(e=name), "mode": "retrieve"})
        return out
    return [{"group": None, "title": title_of(n["file"]), "q": question, "mode": "note", "file": n["file"]}
            for n in notes[: s["max_topics"]]]


def clean_answer(text: str) -> str:
    text = re.sub(r"<thinking>.*?</thinking>\s*", "", text or "", flags=re.S)
    return re.sub(r"<thinking>.*$", "", text, flags=re.S).strip()   # stopped mid-thought: no answer yet


def build_report(question: str, sections: list[dict], summary: str | None, s: dict, title_of,
                 when: str) -> tuple[str, list[dict]]:
    """Markdown report + its ordered source list. Citations link to note:<vault path>."""
    def files_of(secs):
        return list(dict.fromkeys(src["file"] for sec in secs for src in sec.get("sources", [])))

    order = files_of(sections)
    num = {f: i + 1 for i, f in enumerate(order)}

    def cites(sec):
        files = files_of([sec])
        if not files:
            return ""
        if s["citations"] == "names":
            return " (" + ", ".join(f"[{title_of(f)}](note:{quote(f, safe='/')})" for f in files) + ")"
        return " " + "".join(f"[{num[f]}](note:{quote(f, safe='/')})" for f in files)

    lines = [f"# {question}", "",
             f"> Researched by Rion · {when} · {len(sections)} sections · {len(order)} notes read", ""]
    if summary:
        lines += ["## Key findings", "", summary, ""]
    current = None                      # the topic whose "## heading" was written last
    for sec in sections:
        body = (sec.get("text") or "").strip() or "_Rion found nothing for this part._"
        if sec.get("group") and sec["title"] != sec["group"]:
            if sec["group"] != current:
                current = sec["group"]
                lines += [f"## {current}", ""]
            lines += [f"### {sec['title']}", "", body + cites(sec), ""]
        else:
            lines += [f"## {sec['title']}", "", body + cites(sec), ""]
    if order:
        lines += ["## Sources", ""]
        for f in order:
            folder = f.rsplit("/", 1)[0] if "/" in f else "notes"
            lines.append(f"{num[f]}. [{title_of(f)}](note:{quote(f, safe='/')}) · {folder}")
        lines.append("")
    return "\n".join(lines), [{"n": num[f], "file": f, "title": title_of(f)} for f in order]


# ---- skills: prompt templates for the chat box's "/" menu (skills/*.md) ------------------------------
SKILL_ACTIONS = ("prompt", "research", "doc")


def list_skills(folder: Path) -> list[dict]:
    """skills/<name>.md: `key: value` frontmatter (name, description, action, placeholder) and a
    body template with {input}. README.md and malformed files are skipped."""
    out = []
    for f in sorted(Path(folder).glob("*.md")):
        if f.name.lower() == "readme.md":
            continue
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", f.read_text(encoding="utf-8"), re.S)
        if not m:
            continue
        fm = dict(re.findall(r"^(\w+):\s*(.*?)\s*$", m.group(1), re.M))
        name = re.sub(r"[^a-z0-9-]", "", fm.get("name", f.stem).lower())
        template = m.group(2).strip()
        if not name or not template:
            continue
        out.append({"name": name, "description": fm.get("description", "")[:120],
                    "action": fm.get("action", "prompt") if fm.get("action") in SKILL_ACTIONS else "prompt",
                    "placeholder": fm.get("placeholder", "")[:80], "template": template[:2000]})
    return out

