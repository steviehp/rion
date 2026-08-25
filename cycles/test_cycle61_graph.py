"""
test_cycle61_graph.py -- Phase 2 verification (P4: backlinks + graph) for cycle61.

Boots cycle61 and checks GET /api/vault/graph integrity + that graph assets are served.
Run: python cycles/test_cycle61_graph.py
"""
import importlib.util, json, threading, urllib.request, socketserver, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("cycle61", ROOT / "cycles" / "cycle61_gui_server.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
socketserver.TCPServer.allow_reuse_address = True
httpd = socketserver.TCPServer(("127.0.0.1", 0), mod.CSuiteDashboardHandler)
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, daemon=True).start()
B = f"http://127.0.0.1:{port}"

passed = failed = 0
def check(n, c):
    global passed, failed
    if c: passed += 1; print("  PASS ", n)
    else: failed += 1; print("  FAIL ", n)
def get(p):
    with urllib.request.urlopen(B + p, timeout=10) as r:
        return r.status, r.read().decode("utf-8", "ignore")

print("== GET /api/vault/graph ==")
st, raw = get("/api/vault/graph")
g = json.loads(raw)
node_ids = {n["id"] for n in g.get("nodes", [])}
check("graph 200", st == 200)
check("has nodes", len(g.get("nodes", [])) > 0)
check("has edges", len(g.get("edges", [])) > 0)
check("every edge endpoint is a real node",
      all(e["source"] in node_ids and e["target"] in node_ids for e in g["edges"]))
check("every resolved forward path is a real node",
      all(f["path"] in node_ids for note in g["notes"].values() for f in note["forward"] if f["path"]))
cap = g["notes"].get("00-Core/Capabilities.md", {})
check("Capabilities has >=5 backlinks", len(cap.get("backlinks", [])) >= 5)
check("backlink reciprocity (a backlink source actually links here)",
      all("00-Core/Capabilities.md" in [f["path"] for f in g["notes"][b["path"]]["forward"]]
          for b in cap.get("backlinks", [])))
check("nodes carry degree + description fields",
      all("degree" in n and "description" in n for n in g["nodes"]))

print("== served assets ==")
check("/ has graph container", "library-graph" in get("/")[1])
check("/app.js has Phase 2 block", "Phase 2: backlinks" in get("/app.js")[1])
check("/style.css has graph rules", "lv-tab" in get("/style.css")[1])

httpd.shutdown()
print(f"\n=== {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)
