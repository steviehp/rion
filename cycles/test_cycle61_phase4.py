"""
test_cycle61_phase4.py -- Phase 4 verification (P6 diff-approve, P7 thinking separation).
Run: python cycles/test_cycle61_phase4.py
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

print("== P7 thinking separation ==")
st, raw = get("/api/vault/thinking"); t = json.loads(raw)
check("thinking 200 + Scratch listed", st == 200 and any(x["name"]=="Scratch.md" for x in t["files"]))
check("_thinking excluded from files", not any("_thinking" in f["rel_path"] for f in json.loads(get("/api/vault/files")[1])["files"]))
check("_thinking excluded from search", not any("_thinking" in r["rel_path"] for r in json.loads(get("/api/vault/search?q=scratch")[1])["results"]))
check("_thinking excluded from graph", not any("_thinking" in n["id"] for n in json.loads(get("/api/vault/graph")[1])["nodes"]))
check("_thinking excluded from grounding file_map", not any("_thinking" in f["rel_path"] for f in json.loads(get("/api/grounding")[1])["file_map"]))

print("== P6 diff/propose ==")
target = "00-Core/Identity.md"
cur = (mod.VAULT_DIR/"00-Core"/"Identity.md").read_text(encoding="utf-8")
st, raw = post("/api/vault/propose", {"path": target, "content": cur + "\nNEW LINE\n"})
d = json.loads(raw)
check("propose 200", st == 200)
check("diff shows added line", "NEW LINE" in d["diff"] and d["additions"] >= 1)
check("propose did NOT write", (mod.VAULT_DIR/"00-Core"/"Identity.md").read_text(encoding="utf-8") == cur)
check("identical -> unchanged", json.loads(post("/api/vault/propose", {"path": target, "content": cur})[1])["unchanged"] is True)
check("propose traversal -> 403", post("/api/vault/propose", {"path":"../evil.md","content":"x"})[0] == 403)
check("propose non-md -> 400", post("/api/vault/propose", {"path":"00-Core/x.txt","content":"x"})[0] == 400)

print("== served assets ==")
check("/ has diff modal + thinking tab", "diff-modal" in get("/")[1] and 'data-lv="thinking"' in get("/")[1])
check("/app.js has Phase 4 block", "Phase 4: diff-approve" in get("/app.js")[1])
check("/style.css has diff/thinking rules", "library-thinking" in get("/style.css")[1])
httpd.shutdown()
print(f"\n=== {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)
