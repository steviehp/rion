"""
test_cycle61_endpoints.py -- Phase 1 verification for cycle61 GUI v2.

Boots the real cycle61 server on an ephemeral port and exercises the new routes:
  GET  /api/grounding         -> north_star + core_notes with descriptions
  GET  /api/vault/files       -> includes per-note description (progressive disclosure)
  POST /api/vault/file        -> writes a sandboxed .md; rejects traversal / non-md / bad body

Run: python cycles/test_cycle61_endpoints.py
"""
import importlib.util, json, threading, urllib.request, urllib.error, socketserver, os, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("cycle61", ROOT / "cycles" / "cycle61_gui_server.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

socketserver.TCPServer.allow_reuse_address = True
httpd = socketserver.TCPServer(("127.0.0.1", 0), mod.CSuiteDashboardHandler)
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{port}"

passed, failed = 0, 0
def check(name, cond):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}")

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, json.loads(r.read().decode())

def post(path, obj):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

print("== GET /api/grounding ==")
st, g = get("/api/grounding")
check("grounding 200", st == 200)
check("north_star non-empty", bool(g.get("north_star")))
check("core_notes present", len(g.get("core_notes", [])) > 0)
check("core_notes carry descriptions", any(n.get("description") for n in g.get("core_notes", [])))
check("file_map is description-only (no body key)", all("rel_path" in n and "size" not in n for n in g.get("file_map", [])))

print("== GET /api/vault/files (description in listing) ==")
st, files = get("/api/vault/files")
flist = files.get("files", [])
check("files 200", st == 200)
check("at least one file has description", any(f.get("description") for f in flist))

print("== POST /api/vault/file security ==")
check("traversal ../secret.md -> 403", post("/api/vault/file", {"path":"../secret.md","content":"x"})[0] == 403)
check("deep traversal -> 403", post("/api/vault/file", {"path":"../../etc/passwd.md","content":"x"})[0] == 403)
check("prefix-sibling escape -> 403", post("/api/vault/file", {"path":"../rion_memory_evil.md","content":"x"})[0] == 403)
check("backslash escape -> 403", post("/api/vault/file", {"path":"..\\x.md","content":"x"})[0] == 403)
check("absolute path -> 403", post("/api/vault/file", {"path":"/etc/x.md","content":"x"})[0] == 403)
check("non-md rejected -> 400", post("/api/vault/file", {"path":"00-Core/x.txt","content":"x"})[0] == 400)
check("missing content -> 400", post("/api/vault/file", {"path":"00-Core/x.md"})[0] == 400)

print("== POST /api/vault/file write round-trip ==")
test_rel = "00-Core/_test_cycle61_tmp.md"
test_abs = mod.VAULT_DIR / "00-Core" / "_test_cycle61_tmp.md"
body = "---\ntype: memory\ndescription: temp test note\n---\n\n# Temp\nround-trip ok\n"
st, _ = post("/api/vault/file", {"path": test_rel, "content": body})
check("valid write -> 200", st == 200)
check("file exists on disk", test_abs.exists())
if test_abs.exists():
    check("disk content matches", test_abs.read_text(encoding="utf-8") == body)
    st2, files2 = get("/api/vault/files")
    check("new file shows description in listing",
          any(f.get("rel_path") == test_rel and f.get("description") == "temp test note"
              for f in files2.get("files", [])))
    try:
        test_abs.unlink()  # cleanup
        check("cleanup removed temp note", not test_abs.exists())
    except PermissionError:
        print("  SKIP  cleanup unlink blocked by mount (env-specific; rm manually)")

httpd.shutdown()
print(f"\n=== {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)
