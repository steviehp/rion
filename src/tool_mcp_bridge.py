"""tool_mcp_bridge.py -- expose the MCP tools rion_web.py is connected to inside run_rag's tool loop.

run_rag runs as rion_web's child process; the MCP connections live in the web server (they must
outlive model restarts). This module registers one src.tool_dispatch ToolSpec per MCP tool whose
handler forwards the call to rion_web over localhost, plus a generic `mcp` tool for tools added
after the model started:

    <tool name="github_search_issues">{"query": "bug"}</tool>     JSON object args
    <tool name="fs_read_file">/home/me/notes.md</tool>             bare string -> the tool's one
                                                                    (first required) string parameter
    <tool name="mcp">github.search_issues {"query": "bug"}</tool>  any tool, by server.tool

Trust is "verify": results are external text (the dispatcher already marker-sanitizes them).
"""
from __future__ import annotations

import json
import os
import urllib.request

try:
    from src.tool_dispatch import ToolSpec, register
except ImportError:                       # standalone / cycles path
    from tool_dispatch import ToolSpec, register

BASE = os.environ.get("RION_MCP_URL", "http://127.0.0.1:8770").rstrip("/")
CALL_TIMEOUT_S = 60


def _req(path: str, body: dict | None = None, timeout: float = 10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json",
                                          "X-Rion-Internal": os.environ.get("RION_INTERNAL_TOKEN", "")})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_arg(arg: str, schema: dict | None) -> dict:
    """Model arg string -> MCP arguments object."""
    s = (arg or "").strip()
    if not s:
        return {}
    if s.startswith("{"):
        v = json.loads(s)                 # ValueError -> dispatcher reports BAD_ARGS
        if not isinstance(v, dict):
            raise ValueError("args must be a JSON object")
        return v
    props = (schema or {}).get("properties") or {}
    required = (schema or {}).get("required") or []
    strings = [p for p in required if (props.get(p) or {}).get("type") == "string"] or \
              [p for p, d in props.items() if (d or {}).get("type") == "string"]
    if not strings:
        raise ValueError("this tool takes JSON object args")
    return {strings[0]: s}


def _call(server: str, tool: str, args: dict) -> str:
    r = _req("/api/mcp/call", {"server": server, "tool": tool, "args": args}, timeout=CALL_TIMEOUT_S + 15)
    if "error" in r and "text" not in r:
        raise RuntimeError(r["error"])
    text = r.get("text") or ""
    return f"error: {text}" if r.get("is_error") else text


def _make_handler(server: str, tool: str, schema: dict | None):
    def handler(arg: str) -> str:
        return _call(server, tool, parse_arg(arg, schema))
    return handler


def _generic(arg: str) -> str:
    head, _, rest = (arg or "").strip().partition(" ")
    if not head:
        raise ValueError("usage: server.tool {json args}")
    tools = _req("/api/mcp/tools")["tools"]
    match = None
    for t in tools:
        if not t.get("model_ok"):
            continue
        if head in (f"{t['server']}.{t['name']}", f"{t['server']}/{t['name']}", t["model_name"]):
            match = t
            break
    if match is None:
        raise ValueError(f"unknown MCP tool {head!r}")
    return _call(match["server"], match["name"], parse_arg(rest, match.get("input_schema")))


def register_all() -> int:
    tools = [t for t in _req("/api/mcp/tools")["tools"] if t.get("model_ok")]
    for t in tools:
        register(ToolSpec(t["model_name"], _make_handler(t["server"], t["name"], t.get("input_schema")),
                          trust="verify", timeout_s=CALL_TIMEOUT_S + 10, max_arg_chars=4000, max_out_chars=4000,
                          pure=bool(t.get("read_only"))))     # the server's own read-only flag
    register(ToolSpec("mcp", _generic, trust="verify", timeout_s=CALL_TIMEOUT_S + 10,
                      max_arg_chars=4000, max_out_chars=4000, pure=False))   # can reach any tool
    return len(tools)
