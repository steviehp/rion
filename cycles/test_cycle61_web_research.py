"""
test_cycle61_web_research.py -- Phase 5b verification (web deep research).
SearXNG search + page fetch are monkeypatched (no network), so this exercises
the web research pipeline: expansion, dedupe, fetch, report assembly, the
/api/research source modes (web + both), and the stdlib HTML extractor.
Run: python cycles/test_cycle61_web_research.py
"""
import importlib.util, json, threading, urllib.request, urllib.error, socketserver, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("cycle61", ROOT / "cycles" / "cycle61_gui_server.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

# ---- stub the network layers ----
FAKE_RESULTS = {
    "default": [
        {"title": "Memory-gated training explained", "url": "https://ex.com/mgt", "snippet": "snippet a"},
        {"title": "kNN retrieval overview", "url": "https://ex.com/knn", "snippet": "snippet b"},
        {"title": "Memory-gated training explained", "url": "https://ex.com/mgt", "snippet": "dup"},
    ],
}
FAKE_PAGES = {
    "https://ex.com/mgt": "Memory-gated training scales gradients down on memorized tokens to curb rote memorization.",
    "https://ex.com/knn": "kNN retrieval finds nearest neighbors in an embedding index at inference time.",
}
def fake_search(query, n=6):
    return FAKE_RESULTS["default"][:n]
def fake_fetch(url, max_chars=4000):
    return FAKE_PAGES.get(url, "")[:max_chars]
mod._web_search = fake_search
mod._fetch_page_text = fake_fetch
# vault retrieval (used by source=both) -- reuse the Phase 5 stub
def fake_retrieve(query, k):
    return [{"text": "Vault passage.", "source": "03-Knowledge/Rion-Architecture.md", "score": 0.8}][:k]
mod._research_retrieve = fake_retrieve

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
    req = urllib.request.Request(B + p, data=json.dumps(o).encode(), method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()

print("== stdlib HTML extractor ==")
txt = mod._html_to_text("<html><head><style>x{}</style></head><body><p>Hello &amp; <b>world</b></p><script>bad()</script></body></html>")
check("strips script/style, unescapes entities", txt == "Hello & world")

print("== web research run (dedupe + fetch) ==")
subqs, pages = mod._web_research_run("How does memory gated training and kNN retrieval work?")
check("expands into multiple sub-queries", len(subqs) >= 2)
check("dedupes repeated URLs", len(pages) == 2)
check("fetched page text attached", any("scales gradients down" in p["text"] for p in pages))

print("== POST /api/research source=web ==")
st, raw = post("/api/research", {"question": "How does memory gated training work?", "source": "web"})
d = json.loads(raw)
check("web research 200", st == 200)
check("source echoed", d.get("source") == "web")
check("report titled Web Research", "# Web Research: How does memory gated training work?" in d["report"])
check("report cites source URLs", "https://ex.com/mgt" in d["report"])
check("pages returned, no vault hits", len(d["pages"]) >= 1 and d["hits"] == [])
check("suggested_path under 14-Research", d["suggested_path"].startswith("14-Research/"))

print("== POST /api/research source=both ==")
st, raw = post("/api/research", {"question": "How does memory gated training work?", "source": "both"})
d = json.loads(raw)
check("both research 200", st == 200)
check("combines vault + web reports", "# Research:" in d["report"] and "# Web Research:" in d["report"])
check("both hits and pages present", len(d["hits"]) >= 1 and len(d["pages"]) >= 1)

print("== default source is still vault (back-compat) ==")
st, raw = post("/api/research", {"question": "How does memory gated training work?"})
d = json.loads(raw)
check("defaults to vault", d.get("source") == "vault" and d["pages"] == [])

httpd.shutdown()
import shutil
try:
    for p in (mod.VAULT_DIR / "14-Research").glob("*.md"): p.unlink()
    (mod.VAULT_DIR / "14-Research").rmdir()
except Exception: pass
print(f"\n=== {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)
