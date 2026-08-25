"""
tool_shell.py -- curated allowlist of read-only "terminal" commands the model can run.

Same contract and registry as src/tool_dispatch.py: each command is a ToolSpec whose handler maps a
raw arg string -> result string and raises ValueError on bad args (the dispatcher turns that into a
closed `<result error="BAD_ARGS">`; it also guards exceptions, enforces timeouts, truncates output,
and marker-sanitizes every result -- so file contents can never spoof a tool call).

This is the curated-allowlist tier: NO raw shell, NO writes, NO exec. Every command is a named, typed,
read-only operation jailed to a single root directory (default: the vault, override RION_SHELL_ROOT).
It's the safe generalization of `calc` -- the model only supplies operands, the skill owns the verbs.

Commands (arg syntax kept tiny on purpose):
  <tool name="ls">subdir</tool>              list entries under root/subdir ("" = root)
  <tool name="read">path:a-b</tool>          read a file; optional 1-based inclusive line range a-b
  <tool name="find">*.md</tool>              filenames matching a glob, recursive under root
  <tool name="grep">needle::*.md</tool>      lines containing needle (literal, case-insensitive);
                                             optional ::fileglob filter (default all files)
  <tool name="wc">path</tool>                line / word / char counts for a file
  <tool name="now"></tool>                   current local date-time (ISO seconds)
"""
import os
import fnmatch
import datetime

try:
    from src.tool_dispatch import register, ToolSpec
except ImportError:                       # standalone / cycles path
    from tool_dispatch import register, ToolSpec

# bounded everywhere -- read-only, but still cap fan-out so a huge vault can't blow the budget
MAX_ENTRIES = 200
MAX_HITS = 50
MAX_READ_LINES = 200


def _root() -> str:
    return os.path.realpath(os.environ.get("RION_SHELL_ROOT", "rion_memory"))


def _resolve(rel: str) -> str:
    """Join a relative path to the jailed root; reject absolute paths and `..` escapes."""
    rel = (rel or "").strip().strip('"').strip("'")
    if rel.startswith(("/", "\\")) or (len(rel) > 1 and rel[1] == ":"):
        raise ValueError("absolute paths not allowed")
    root = _root()
    p = os.path.realpath(os.path.join(root, rel))
    if p != root and not p.startswith(root + os.sep):
        raise ValueError("path escapes root")
    return p


def _ls(arg: str) -> str:
    d = _resolve(arg)
    if not os.path.isdir(d):
        raise ValueError("not a directory")
    names = sorted(os.listdir(d))[:MAX_ENTRIES]
    out = [n + ("/" if os.path.isdir(os.path.join(d, n)) else "") for n in names]
    return "\n".join(out) if out else "(empty)"


def _read(arg: str) -> str:
    spec = (arg or "").strip()
    lo = hi = None
    path = spec
    if ":" in spec:
        head, _, rng = spec.rpartition(":")
        parts = rng.split("-", 1)
        if head and len(parts) == 2 and all(p.strip().isdigit() for p in parts):
            path, lo, hi = head, int(parts[0]), int(parts[1])
    p = _resolve(path)
    if not os.path.isfile(p):
        raise ValueError("not a file")
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    if lo is not None:
        lines = lines[max(0, lo - 1):hi]          # 1-based, inclusive
    return "".join(lines[:MAX_READ_LINES]).rstrip("\n") or "(empty)"


def _find(arg: str) -> str:
    pat = (arg or "").strip().strip('"').strip("'")
    if not pat:
        raise ValueError("empty pattern")
    root = _root()
    hits = []
    for dirpath, _dn, filenames in os.walk(root):
        for fn in filenames:
            rel = os.path.relpath(os.path.join(dirpath, fn), root).replace(os.sep, "/")
            if fnmatch.fnmatch(fn, pat) or fnmatch.fnmatch(rel, pat):
                hits.append(rel)
                if len(hits) >= MAX_HITS:
                    return "\n".join(sorted(hits)) + "\n... (truncated)"
    return "\n".join(sorted(hits)) if hits else "(no matches)"


def _grep(arg: str) -> str:
    spec = arg or ""
    fileglob = "*"
    if "::" in spec:
        spec, _, fileglob = spec.partition("::")
        fileglob = fileglob.strip() or "*"
    needle = spec.strip().lower()
    if not needle:
        raise ValueError("empty pattern")
    root = _root()
    hits = []
    for dirpath, _dn, filenames in os.walk(root):
        for fn in filenames:
            if not fnmatch.fnmatch(fn, fileglob):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            try:
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f, 1):
                        if needle in line.lower():
                            hits.append(f"{rel}:{i}: {line.strip()[:160]}")
                            if len(hits) >= MAX_HITS:
                                return "\n".join(hits) + "\n... (truncated)"
            except OSError:
                continue
    return "\n".join(hits) if hits else "(no matches)"


def _wc(arg: str) -> str:
    p = _resolve(arg)
    if not os.path.isfile(p):
        raise ValueError("not a file")
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        data = f.read()
    lines = data.count("\n") + (1 if data and not data.endswith("\n") else 0)
    return f"lines={lines} words={len(data.split())} chars={len(data)}"


def _now(arg: str) -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


# name -> (handler, timeout_s, max_arg_chars, max_out_chars); all read-only => trust="trusted"
_SHELL_TOOLS = [
    ("ls", _ls, 2.0, 256, 4000),
    ("read", _read, 2.0, 256, 4000),
    ("find", _find, 3.0, 256, 2000),
    ("grep", _grep, 4.0, 256, 4000),
    ("wc", _wc, 2.0, 256, 128),
    ("now", _now, 1.0, 64, 64),
]
for _n, _h, _to, _ia, _oa in _SHELL_TOOLS:
    register(ToolSpec(_n, _h, trust="trusted", timeout_s=_to, max_arg_chars=_ia, max_out_chars=_oa))
