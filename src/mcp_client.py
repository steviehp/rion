"""mcp_client.py -- connect Rion to MCP servers (the same servers Claude / Hermes use).

Config: ~/.config/rion/mcp.json (outside the repo: it can hold tokens), in Claude's format:

    {"mcpServers": {
        "fs":     {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me"]},
        "remote": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}},
        "legacy": {"url": "http://localhost:8000/sse", "transport": "sse"},
        "off":    {"command": "...", "disabled": true}
    }}

Design for robustness:
  * One asyncio loop in a background thread; one long-lived task PER server that owns its connection
    (`async with Client(...)` is entered and exited in the same task -- anyio requires that).
  * Calls are queued to that task and awaited from any thread via call(); each has a timeout.
  * A dropped connection (process died, HTTP down) reconnects with exponential backoff (1 s .. 60 s);
    a protocol error on one call (bad args, unknown tool) does NOT tear the connection down.
  * Each stdio server's stderr goes to scratch/mcp_logs/<name>.log; the tail is shown on errors.

Model-facing names: every MCP tool also gets a registry-safe name (`[a-z][a-z0-9_]{0,31}`, the
src/tool_dispatch.py rule), e.g. server "github" + tool "search_issues" -> "github_search_issues".
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(os.environ.get("RION_MCP_CONFIG", Path.home() / ".config" / "rion" / "mcp.json"))
LOG_DIR = Path(__file__).resolve().parent.parent / "scratch" / "mcp_logs"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
CONNECT_TIMEOUT_S = 45
HEALTH_S = 30          # idle health-ping interval
PING_TIMEOUT_S = 8
_STOP = object()


def model_name(server: str, tool: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", f"{server}_{tool}".lower()).strip("_")
    if not s or not s[0].isalpha():
        s = "m_" + s
    return s[:32]


def _content_to_text(content: list[Any]) -> str:
    """Flatten MCP content blocks to text (images/audio/resources become short placeholders)."""
    out = []
    for c in content or []:
        d = c.model_dump(mode="json", by_alias=True) if hasattr(c, "model_dump") else dict(c)
        t = d.get("type")
        if t == "text":
            out.append(d.get("text", ""))
        elif t == "resource":
            r = d.get("resource", {})
            out.append(r.get("text") or f"[resource {r.get('uri', '')}]")
        elif t == "resource_link":
            out.append(f"[link {d.get('name') or ''} {d.get('uri', '')}]".strip())
        else:
            out.append(f"[{t} content]")
    return "\n".join(out).strip()


@dataclass
class ServerState:
    name: str
    cfg: dict
    status: str = "idle"              # idle | connecting | connected | error | disabled
    error: str | None = None
    tools: list[dict] = field(default_factory=list)
    server_info: dict | None = None
    connected_at: float | None = None
    calls: int = 0
    queue: asyncio.Queue | None = None
    task: asyncio.Task | None = None
    want_up: bool = True
    errlog: Any = None

    @property
    def transport(self) -> str:
        if "url" in self.cfg:
            return "sse" if self.cfg.get("transport") == "sse" else "http"
        return "stdio"

    def public(self) -> dict:
        log_tail = ""
        if self.status == "error":
            try:
                log_tail = "".join((LOG_DIR / f"{self.name}.log").read_text(errors="replace").splitlines(True)[-12:])
            except OSError:
                pass
        cfg = dict(self.cfg)
        for secret_key in ("env", "headers"):            # never echo secrets back to the browser
            if isinstance(cfg.get(secret_key), dict):
                cfg[secret_key] = {k: "••••" for k in cfg[secret_key]}
        return {"name": self.name, "transport": self.transport, "status": self.status, "error": self.error,
                "log_tail": log_tail, "tools": self.tools, "server_info": self.server_info,
                "calls": self.calls, "disabled": bool(self.cfg.get("disabled")), "config": cfg}


def validate_cfg(name: str, cfg: dict) -> dict:
    if not NAME_RE.match(name or ""):
        raise ValueError("server name: letters, digits, '_', '-', '.' (max 48)")
    if not isinstance(cfg, dict):
        raise ValueError("server config must be an object")
    out: dict[str, Any] = {}
    if cfg.get("url"):
        url = str(cfg["url"]).strip()
        if not re.match(r"^https?://", url):
            raise ValueError("url must start with http:// or https://")
        out["url"] = url
        if cfg.get("transport") in ("sse", "http"):
            out["transport"] = cfg["transport"]
        if cfg.get("headers"):
            out["headers"] = {str(k): str(v) for k, v in dict(cfg["headers"]).items()}
    elif cfg.get("command"):
        cmd = str(cfg["command"]).strip()
        args = cfg.get("args") or []
        if isinstance(args, str):
            args = shlex.split(args)
        if " " in cmd and not args:                     # "npx -y pkg" typed into the command box
            cmd, *args = shlex.split(cmd)
        # expand ~ the way a shell would (people paste "npx ... ~/Documents")
        out["command"] = os.path.expanduser(cmd)
        out["args"] = [os.path.expanduser(str(a)) if str(a).startswith("~") else str(a) for a in args]
        if cfg.get("env"):
            out["env"] = {str(k): str(v) for k, v in dict(cfg["env"]).items()}
        if cfg.get("cwd"):
            out["cwd"] = str(cfg["cwd"])
    else:
        raise ValueError("give either a command (stdio server) or a url (remote server)")
    if cfg.get("disabled"):
        out["disabled"] = True
    mt = cfg.get("model_tools")
    if mt not in (None, "read_only"):
        if mt not in MODEL_TOOLS:
            raise ValueError(f"model_tools must be one of {', '.join(MODEL_TOOLS)}")
        out["model_tools"] = mt
    return out


# What the MODEL may call by itself mid-answer (you can always call any tool from the MCP panel).
# Its context holds untrusted text -- web results, PDFs, imported notes -- that could talk it into a
# call, so by default it only gets tools the server marks read-only (MCP's readOnlyHint).
MODEL_TOOLS = ("read_only", "all", "none")


def model_may_call(cfg: dict, tool: dict) -> bool:
    mode = cfg.get("model_tools", "read_only")
    return mode == "all" or (mode == "read_only" and bool(tool.get("read_only")))


class MCPManager:
    def __init__(self, config_path: Path = CONFIG_PATH):
        self.config_path = Path(config_path)
        self.servers: dict[str, ServerState] = {}
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="mcp-loop", daemon=True)
        self._thread.start()
        self._ready.wait()

    # ---- loop plumbing -------------------------------------------------------------------------
    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.call_soon(self._ready.set)
        self.loop.run_forever()

    def _submit(self, coro) -> Future:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    # ---- config --------------------------------------------------------------------------------
    def _read_config(self) -> dict:
        try:
            data = json.loads(self.config_path.read_text())
            return dict(data.get("mcpServers") or {})
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"cannot read {self.config_path}: {e}") from e

    def _write_config(self):
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"mcpServers": {n: s.cfg for n, s in self.servers.items()}}
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.chmod(tmp, 0o600)                             # may hold tokens
        tmp.replace(self.config_path)

    def load(self):
        """Read the config and start every enabled server."""
        for name, raw in self._read_config().items():
            try:
                cfg = validate_cfg(name, raw)
            except ValueError as e:
                self.servers[name] = ServerState(name, raw if isinstance(raw, dict) else {}, status="error", error=str(e))
                continue
            self.servers[name] = ServerState(name, cfg)
            if not cfg.get("disabled"):
                self._submit(self._start(name)).result(5)
            else:
                self.servers[name].status = "disabled"

    # ---- public API (thread-safe) ---------------------------------------------------------------
    def snapshot(self) -> list[dict]:
        return [s.public() for s in self.servers.values()]

    def all_tools(self) -> list[dict]:
        out, seen = [], set()
        for s in self.servers.values():
            if s.status != "connected":
                continue
            for t in s.tools:
                mn = t["model_name"]
                if mn in seen:
                    continue
                seen.add(mn)
                out.append({"server": s.name, **t, "model_ok": model_may_call(s.cfg, t)})
        return out

    def add(self, name: str, raw_cfg: dict, replace: bool = False):
        cfg = validate_cfg(name, raw_cfg)
        if name in self.servers and not replace:
            raise ValueError(f"a server named {name!r} already exists")
        if name in self.servers:
            self._submit(self._stop(name)).result(15)
        self.servers[name] = ServerState(name, cfg, status="disabled" if cfg.get("disabled") else "idle")
        self._write_config()
        if not cfg.get("disabled"):
            self._submit(self._start(name)).result(5)

    def remove(self, name: str):
        if name not in self.servers:
            raise ValueError(f"no server {name!r}")
        self._submit(self._stop(name)).result(15)
        del self.servers[name]
        self._write_config()

    def set_enabled(self, name: str, enabled: bool):
        st = self.servers.get(name)
        if st is None:
            raise ValueError(f"no server {name!r}")
        if enabled:
            st.cfg.pop("disabled", None)
            self._write_config()
            self._submit(self._start(name)).result(5)
        else:
            st.cfg["disabled"] = True
            self._write_config()
            self._submit(self._stop(name)).result(15)
            st.status, st.tools = "disabled", []

    def reconnect(self, name: str):
        if name not in self.servers:
            raise ValueError(f"no server {name!r}")
        self._submit(self._stop(name)).result(15)
        self.servers[name].cfg.pop("disabled", None)
        self._submit(self._start(name)).result(5)

    def wait_connected(self, name: str, timeout: float = CONNECT_TIMEOUT_S) -> ServerState:
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.servers.get(name)
            if st and st.status in ("connected", "error", "disabled"):
                return st
            time.sleep(0.1)
        return self.servers[name]

    def resolve(self, name: str) -> tuple[str, str]:
        """model_name or 'server.tool' / 'server/tool' -> (server, tool)."""
        for sep in (".", "/", ":"):
            if sep in name:
                s, t = name.split(sep, 1)
                if s in self.servers:
                    return s, t
        for s in self.servers.values():
            for t in s.tools:
                if t["model_name"] == name or t["name"] == name:
                    return s.name, t["name"]
        raise ValueError(f"unknown MCP tool {name!r}")

    def call(self, server: str, tool: str, args: dict | None = None, timeout: float = 60) -> dict:
        """Run one tool call. Returns {ok, text, structured, is_error, ms}; never raises for tool errors."""
        st = self.servers.get(server)
        if st is None:
            raise ValueError(f"no server {server!r}")
        if st.status != "connected" or st.queue is None:
            raise RuntimeError(f"server {server!r} is {st.status}" + (f": {st.error}" if st.error else ""))
        if not any(t["name"] == tool for t in st.tools):
            raise ValueError(f"server {server!r} has no tool {tool!r}")
        t0 = time.time()
        fut: Future = Future()

        async def enqueue():
            await st.queue.put((fut, tool, args or {}, timeout))

        self._submit(enqueue()).result(5)
        try:
            res = fut.result(timeout + 10)
        except TimeoutError:
            return {"ok": False, "is_error": True, "text": f"timed out after {timeout:.0f}s", "ms": round((time.time() - t0) * 1000)}
        except Exception as e:                            # noqa: BLE001 -- surface any call failure as data
            return {"ok": False, "is_error": True, "text": f"{type(e).__name__}: {e}", "ms": round((time.time() - t0) * 1000)}
        st.calls += 1
        text = _content_to_text(res.content)
        structured = res.structured_content
        if not text and structured is not None:
            text = json.dumps(structured, indent=2)
        return {"ok": not res.is_error, "is_error": bool(res.is_error), "text": text,
                "structured": structured, "ms": round((time.time() - t0) * 1000)}

    def shutdown(self):
        for name in list(self.servers):
            try:
                self._submit(self._stop(name)).result(10)
            except Exception:                             # noqa: BLE001
                pass
        self.loop.call_soon_threadsafe(self.loop.stop)

    # ---- per-server task (runs on the loop) -------------------------------------------------------
    async def _start(self, name: str):
        st = self.servers[name]
        if st.task and not st.task.done():
            return
        st.want_up, st.status, st.error = True, "connecting", None
        st.queue = asyncio.Queue()
        st.task = asyncio.create_task(self._serve(st), name=f"mcp:{name}")

    async def _stop(self, name: str):
        st = self.servers.get(name)
        if st is None or st.task is None:
            return
        st.want_up = False
        if st.queue is not None:
            await st.queue.put(_STOP)
        try:
            await asyncio.wait_for(asyncio.shield(st.task), 8)
        except (asyncio.TimeoutError, Exception):         # noqa: BLE001
            st.task.cancel()
        st.task = None
        st.status = "idle"

    def _target(self, st: ServerState):
        from mcp.client.stdio import StdioServerParameters, stdio_client
        cfg = st.cfg
        if st.transport == "stdio":
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            if st.errlog is not None:
                try:
                    st.errlog.close()
                except OSError:
                    pass
            st.errlog = open(LOG_DIR / f"{st.name}.log", "a", buffering=1, encoding="utf-8")  # noqa: SIM115
            st.errlog.write(f"\n--- {time.strftime('%F %T')} starting {cfg['command']} {' '.join(cfg.get('args', []))}\n")
            params = StdioServerParameters(command=cfg["command"], args=cfg.get("args", []),
                                           env=cfg.get("env") or None, cwd=cfg.get("cwd"))
            return stdio_client(params, errlog=st.errlog)
        headers = cfg.get("headers") or {}
        if st.transport == "sse":
            from mcp.client.sse import sse_client
            return sse_client(cfg["url"], headers=headers)
        if headers:
            import httpx2
            from mcp.client.streamable_http import streamable_http_client
            return streamable_http_client(cfg["url"], http_client=httpx2.AsyncClient(headers=headers, timeout=60))
        return cfg["url"]

    @staticmethod
    async def _ping(client):
        import anyio
        # `ping` is gone in the 2026-07-28 protocol; an uncached tools/list works on every version
        with anyio.fail_after(PING_TIMEOUT_S):            # raises TimeoutError -> reconnect
            await client.list_tools(cache_mode="bypass")

    async def _serve(self, st: ServerState):
        from mcp import Client
        from mcp.shared.exceptions import MCPError
        backoff = 1.0
        while st.want_up:
            st.status, st.error = "connecting", None
            try:
                async with asyncio.timeout(CONNECT_TIMEOUT_S):
                    client_cm = Client(self._target(st), read_timeout_seconds=CONNECT_TIMEOUT_S)
                    client = await client_cm.__aenter__()
                try:
                    tools, cursor = [], None
                    while True:
                        page = await client.list_tools(cursor=cursor)
                        for t in page.tools:
                            ann = getattr(t, "annotations", None)
                            tools.append({"name": t.name, "title": t.title, "description": (t.description or "").strip(),
                                          "input_schema": t.input_schema, "model_name": model_name(st.name, t.name),
                                          "read_only": bool(getattr(ann, "read_only_hint", False))})
                        cursor = page.next_cursor
                        if not cursor:
                            break
                    st.tools, st.status, st.connected_at, backoff = tools, "connected", time.time(), 1.0
                    info = getattr(client, "server_info", None) or getattr(getattr(client, "session", None), "server_info", None)
                    if info is not None and hasattr(info, "model_dump"):
                        st.server_info = info.model_dump(mode="json", exclude_none=True)
                    # serve calls until stopped or the connection breaks. A dead stdio process does
                    # not always surface as an exception (the pending request just times out), so
                    # after any failed call -- and every HEALTH_S while idle -- ping the server; a
                    # failed ping tears the connection down and the outer loop reconnects.
                    while True:
                        try:
                            item = await asyncio.wait_for(st.queue.get(), HEALTH_S)
                        except TimeoutError:
                            await self._ping(client)
                            continue
                        if item is _STOP:
                            return
                        fut, tool, args, timeout = item
                        if fut.done():
                            continue
                        try:
                            res = await client.call_tool(tool, args, read_timeout_seconds=timeout)
                            fut.set_result(res)
                        except MCPError as e:              # protocol error or timeout: report, then
                            fut.set_exception(RuntimeError(f"MCP error: {e}"))
                            await self._ping(client)       # ...check the server is still alive
                        except Exception as e:             # transport broke: report, then reconnect
                            fut.set_exception(e)
                            raise
                finally:
                    try:
                        await client_cm.__aexit__(None, None, None)
                    except Exception:                      # noqa: BLE001
                        pass
            except asyncio.CancelledError:
                st.status = "idle"
                raise
            except BaseException as e:                     # noqa: BLE001 -- includes ExceptionGroup from anyio
                msg = str(e) or type(e).__name__
                if isinstance(e, BaseExceptionGroup):
                    msg = "; ".join(str(x) or type(x).__name__ for x in e.exceptions)
                if isinstance(e, TimeoutError):
                    msg = f"no response within {CONNECT_TIMEOUT_S}s (is the command/URL right?)"
                st.status, st.error, st.tools = "error", msg[:500], []
            if not st.want_up:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)
        if st.status != "error":
            st.status = "idle"
