"""
test_cycle61_commands.py -- Phase 3 verification (P5: command palette backend) for cycle61.
Run: python cycles/test_cycle61_commands.py
"""
import importlib.util, json, threading, urllib.request, urllib.error, socketserver, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("cycle61", ROOT/"cycles"/"cycle61_gui_server.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
socketserver.TCPServer.allow_reuse_address = True
httpd = socketserver.TCPServer(("127.0.0.1", 0), mod.CSuiteDashboardHandler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
B = f"http://127.0.0.1:{httpd.server_address[1]}"
passed = failed = 0
def check(n, c):
    global passed, failed
    if c: passed += 1; print("  PASS ", n)
    else: failed += 1; print("  FAIL ", n)
def get(p):
    with urllib.request.urlopen(B+p, timeout=10) as r: return r.status, r.read().decode("utf-8","ignore")
def post(p, o):
    req = urllib.request.Request(B+p, data=json.dumps(o).encode(), method="POST", headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()

st, raw = get("/api/commands"); d = json.loads(raw)
names = {c["name"] for c in d["commands"]}
check("list 200", st == 200)
check("4 seed commands present", {"Ask Rion","Summarize","Prime Factors","Write Function"} <= names)
check("all actions valid", all(c["action"] in ("chat","csuite") for c in d["commands"]))
check("templates carry {{input}}", all("{{input}}" in c["prompt"] for c in d["commands"]))

check("create 200", post("/api/commands/create", {"name":"Probe Cmd","description":"t","action":"chat","prompt":"do {{input}}"})[0] == 200)
check("created cmd listed", any(c["name"]=="Probe Cmd" for c in json.loads(get("/api/commands")[1])["commands"]))
check("bad action -> 400", post("/api/commands/create", {"name":"y","action":"evil","prompt":"z"})[0] == 400)
check("missing prompt -> 400", post("/api/commands/create", {"name":"y","action":"chat"})[0] == 400)
# name with traversal chars must slugify safely, never escape 13-Commands/
st_e, _ = post("/api/commands/create", {"name":"../../evil","action":"chat","prompt":"x {{input}}"})
escaped = (mod.VAULT_DIR.parent / "evil.md").exists() or (ROOT/"evil.md").exists()
check("traversal name slugified, no escape", not escaped)

check("/ has palette", "cmd-palette" in get("/")[1])
check("/app.js has palette block", "Phase 3: command palette" in get("/app.js")[1])
check("/style.css has palette rules", "cmd-palette" in get("/style.css")[1])
# cleanup files this test created (Probe Cmd, traversal-slug)
for _f in ("Probe-Cmd.md", "evil.md"):
    _p = mod.VAULT_DIR / "13-Commands" / _f
    try:
        _p.unlink()
    except Exception:
        pass
httpd.shutdown()
print(f"\n=== {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)
