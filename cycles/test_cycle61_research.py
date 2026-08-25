"""
test_cycle61_research.py -- Phase 5 verification (vault deep research).
Retrieval is monkeypatched (live retrieval needs torch+FAISS+model on the GPU box),
so this exercises sub-query expansion, aggregation, report assembly, and save round-trip.
Run: python cycles/test_cycle61_research.py
"""
import importlib.util, json, threading, urllib.request, urllib.error, socketserver, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("cycle61", ROOT/"cycles"/"cycle61_gui_server.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

# ---- stub the model-dependent retrieval ----
CANNED = {
    "default": [
        {"text": "Memory-gated training scales gradients down on memorized tokens.", "source": "04-Concepts/Concept-Memory-Gated-Training.md", "score": 0.91},
        {"text": "Rion is a parametric core plus decoupled non-parametric memory.", "source": "03-Knowledge/Rion-Architecture.md", "score": 0.78},
    ],
}
def fake_retrieve(query, k):
    return CANNED["default"][:k]
mod._research_retrieve = fake_retrieve  # monkeypatch

socketserver.TCPServer.allow_reuse_address = True
httpd = socketserver.TCPServer(("127.0.0.1", 0), mod.CSuiteDashboardHandler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
B = f"http://127.0.0.1:{httpd.server_address[1]}"
passed = failed = 0
def check(n, c):
    global passed, failed
    if c: passed += 1; print("  PASS ", n)
    else: failed += 1; print("  FAIL ", n)
def post(p, o):
    req = urllib.request.Request(B+p, data=json.dumps(o).encode(), method="POST", headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()
def get(p):
    with urllib.request.urlopen(B+p, timeout=10) as r: return r.status, r.read().decode("utf-8","ignore")

print("== sub-query expansion (pure) ==")
subs = mod._research_expand("What is memory gated training and how does kNN retrieval work?")
check("compound question -> multiple sub-queries", len(subs) >= 2 and subs[0].startswith("What is memory"))

print("== POST /api/research ==")
st, raw = post("/api/research", {"question": "How does memory gated training work?"})
d = json.loads(raw)
check("research 200", st == 200)
check("report has title", "# Research: How does memory gated training work?" in d["report"])
check("report cites sources as wikilinks", "[[Concept-Memory-Gated-Training]]" in d["report"])
check("report has Findings + relevance", "## Findings" in d["report"] and "relevance 0.91" in d["report"])
check("hits sorted by score desc", d["hits"][0]["score"] >= d["hits"][-1]["score"])
check("suggested_path under 14-Research", d["suggested_path"].startswith("14-Research/") and d["suggested_path"].endswith(".md"))
check("empty question -> 400", post("/api/research", {"question": ""})[0] == 400)

print("== save round-trip (report -> vault via secure write) ==")
sp = d["suggested_path"]
st_s, _ = post("/api/vault/file", {"path": sp, "content": d["report"]})
saved = (mod.VAULT_DIR / sp.replace("/", "/"))
check("save via /api/vault/file -> 200", st_s == 200)
check("research note written under 14-Research", (mod.VAULT_DIR / "14-Research").exists() and any((mod.VAULT_DIR/"14-Research").glob("*.md")))
# the saved research note links to cited notes -> shows in graph backlinks
_, graw = get("/api/vault/graph"); g = json.loads(graw)
cap = g["notes"].get("04-Concepts/Concept-Memory-Gated-Training.md", {})
check("cited note gains a backlink from the research note",
      any("14-Research" in b["path"] for b in cap.get("backlinks", [])))

print("== served assets ==")
check("/ has research view + nav", "view-research" in get("/")[1] and "btn-nav-research" in get("/")[1])
check("/app.js has Phase 5 block", "Phase 5: deep research" in get("/app.js")[1])
check("/style.css has research rules", "research-report" in get("/style.css")[1])

httpd.shutdown()
# cleanup saved research note(s)
import shutil
try:
    for p in (mod.VAULT_DIR/"14-Research").glob("*.md"): p.unlink()
    (mod.VAULT_DIR/"14-Research").rmdir()
except Exception: pass
print(f"\n=== {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)
