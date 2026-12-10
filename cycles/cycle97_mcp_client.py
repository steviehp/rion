"""cycle97_mcp_client.py -- tests for src/mcp_client.py (Rion as an MCP client).

Spins up a local test MCP server (this same file with --serve) over stdio AND over streamable HTTP,
then checks: connect + list tools, call, tool-level error, bad-args error keeps the connection,
crash -> automatic reconnect, broken command -> clean error status, config persistence + secrets
never echoed, disable/enable, remove. CPU only, no network beyond 127.0.0.1.

    python cycles/cycle97_mcp_client.py            # prints ALL PASS
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def serve(transport, port=0):
    from mcp.server.mcpserver import MCPServer
    srv = MCPServer("rion-test")

    @srv.tool()
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    @srv.tool()
    def echo(text: str) -> str:
        """Echo text back."""
        return text

    @srv.tool()
    def fail(reason: str = "boom") -> str:
        """Always raises."""
        raise RuntimeError(reason)

    @srv.tool()
    def crash() -> str:
        """Kills the server process (tests reconnect)."""
        os._exit(3)

    if transport == "stdio":
        srv.run("stdio")
    else:
        srv.run("streamable-http", host="127.0.0.1", port=port)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    cfg_dir = ROOT / "scratch" / "mcp_test"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "mcp.json"
    cfg_path.unlink(missing_ok=True)
    from src.mcp_client import MCPManager, model_name

    ok = True

    def check(cond, label, extra=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label + (f"  ({extra})" if extra and not cond else ""))
        ok &= bool(cond)

    py = sys.executable
    me = str(Path(__file__).resolve())
    m = MCPManager(cfg_path)
    try:
        # 1. stdio server
        m.add("local", {"command": py, "args": [me, "--serve", "stdio"], "env": {"SECRET_TOKEN": "hunter2"}})
        st = m.wait_connected("local")
        check(st.status == "connected", "stdio: connects", st.error or "")
        names = sorted(t["name"] for t in st.tools)
        check(names == ["add", "crash", "echo", "fail"], "stdio: lists 4 tools", str(names))
        r = m.call("local", "add", {"a": 2, "b": 3})
        check(r["ok"] and r["text"].strip() == "5", "stdio: add(2,3) == 5", str(r))
        r = m.call("local", "echo", {"text": "héllo ✓"})
        check(r["ok"] and r["text"] == "héllo ✓", "stdio: unicode echo", str(r))
        r = m.call("local", "fail", {"reason": "nope"})
        check(r["is_error"] and not r["ok"] and r["text"], "stdio: tool error comes back as data", str(r))
        check(m.servers["local"].status == "connected", "stdio: still connected after a tool error")
        r = m.call("local", "add", {"a": "x"})
        check(not r["ok"], "stdio: bad args -> error", str(r))
        check(m.servers["local"].status == "connected", "stdio: still connected after bad args")
        # 2. crash -> reconnect
        m.call("local", "crash", {}, timeout=5)
        t0 = time.time()
        while time.time() - t0 < 30 and m.servers["local"].status == "connected":
            time.sleep(0.1)
        saw_drop = m.servers["local"].status != "connected"
        while time.time() - t0 < 60 and m.servers["local"].status != "connected":
            time.sleep(0.1)
        st = m.servers["local"]
        check(saw_drop, "stdio: notices the server died", st.status)
        r = m.call("local", "add", {"a": 1, "b": 1}) if st.status == "connected" else {"ok": False}
        check(st.status == "connected" and r["ok"], "stdio: reconnects after the server dies", st.error or "")
        # 3. secrets are not echoed; config persisted with 0600
        pub = [s for s in m.snapshot() if s["name"] == "local"][0]
        check("hunter2" not in str(pub), "secrets never echoed in snapshot")
        check(oct(cfg_path.stat().st_mode & 0o777) == "0o600" and "hunter2" in cfg_path.read_text(),
              "config persisted (0600) with the real env")
        # 4. model-facing names
        check(model_name("My Server", "Search-Issues") == "my_server_search_issues", "model_name sanitizes")
        check(m.resolve("local_add") == ("local", "add") and m.resolve("local.echo") == ("local", "echo"),
              "resolve by model name and server.tool")
        # 5. streamable HTTP server
        port = free_port()
        hp = subprocess.Popen([py, me, "--serve", "http", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), 0.2).close()
                    break
                except OSError:
                    time.sleep(0.1)
            m.add("remote", {"url": f"http://127.0.0.1:{port}/mcp"})
            st = m.wait_connected("remote")
            check(st.status == "connected", "http: connects", st.error or "")
            r = m.call("remote", "add", {"a": 40, "b": 2}) if st.status == "connected" else {"ok": False}
            check(r.get("ok") and r.get("text", "").strip() == "42", "http: add(40,2) == 42", str(r))
        finally:
            hp.terminate()
        # 6. broken command -> clean error, no hang
        m.add("broken", {"command": "/nonexistent/mcp-server"})
        st = m.wait_connected("broken", timeout=20)
        check(st.status == "error" and st.error, "broken command -> error status", f"{st.status} {st.error}")
        # 7. disable / enable / remove
        m.set_enabled("local", False)
        check(m.servers["local"].status == "disabled" and
              all(t["server"] != "local" for t in m.all_tools()), "disable hides its tools")
        m.set_enabled("local", True)
        check(m.wait_connected("local").status == "connected", "re-enable reconnects")
        m.remove("broken")
        check("broken" not in m.servers and "broken" not in cfg_path.read_text(), "remove drops it from config")
        # 8. reload from disk
        m2 = MCPManager(cfg_path)
        m2.load()
        st2 = m2.wait_connected("local")
        check(st2.status == "connected", "a fresh manager reloads servers from the config")
        m2.shutdown()
    finally:
        m.shutdown()
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--serve":
        serve(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        sys.exit(main())
