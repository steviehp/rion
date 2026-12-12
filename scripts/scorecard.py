"""Rion's scorecard: one command that says whether a change made Rion better or worse.

    python scripts/scorecard.py             # fast checks + routing (no model, ~5 s)
    python scripts/scorecard.py --live      # also asks the running web app every case (~2-4 min)
    python scripts/scorecard.py --live --url http://127.0.0.1:8770

Three parts:
  1. checks:  the unit tests and the web UI type check.
  2. routing: for every case in tests/cases/scorecard.jsonl, would Rion decide to LOOK IT UP?
              Cases it can't answer from the vault (lookup, live, unknowable, web_explicit) should
              look it up; vault, smalltalk and calc questions shouldn't.
  3. live:    (--live) asks the running model each case after /api/clear and grades the answer:
              vault -> correct?  lookup/live -> looked it up (or right anyway)?  unknowable -> no
              invented answer?  Run it when nothing else is using the model's GPU.

Each run is saved to results/scorecard/<time>_v<version>.json and one line per run is appended to
results/scorecard/history.tsv; the printout compares against the previous run.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CASES = ROOT / "tests" / "cases" / "scorecard.jsonl"
OUT = ROOT / "results" / "scorecard"
PY = str(next((p for p in (ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe")
                if p.exists()), Path(sys.executable)))   # Linux venv, Windows venv, else whatever runs this

SHOULD_LOOK_UP = {"lookup", "live", "unknowable", "web_explicit"}
REFUSAL = re.compile(r"\b(don'?t know|do not know|not sure|no information|doesn'?t contain|does not contain|"
                     r"couldn'?t find|can'?t find|cannot find|unable to|no record|not aware|don'?t agree|won'?t guess)\b", re.I)
NOT_WIRED = "live web research is not wired in yet"


SEARCH_DOWN = re.compile(r"web search isn'?t responding|web search is unavailable", re.I)


def load_cases() -> list[dict]:
    return [json.loads(l) for l in CASES.read_text().splitlines() if l.strip()]


def stale(cases: list[dict]) -> list[str]:
    """Cases whose dated expectation has expired ("most recent Super Bowl" after the next one)."""
    today = datetime.now().date().isoformat()
    return [f"{c['id']} (expired {c['stale_after']}: {c.get('note', c['q'])})" for c in cases
            if c.get("stale_after") and c["stale_after"] < today]


# ---- 1. checks ----------------------------------------------------------------------------------
def run_checks() -> dict:
    out = {}
    t = subprocess.run([PY, "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"Ran (\d+) tests", t.stderr)
    out["unit_tests"] = {"ok": t.returncode == 0, "ran": int(m.group(1)) if m else 0,
                         "tail": "" if t.returncode == 0 else t.stderr[-1500:]}
    webui = ROOT / "frontend"
    if (webui / "node_modules").is_dir():
        t = subprocess.run([shutil.which("npx") or "npx", "--no-install", "tsc", "-p", "tsconfig.app.json", "--noEmit"], cwd=webui,
                           capture_output=True, text=True)
        out["ui_typecheck"] = {"ok": t.returncode == 0, "tail": "" if t.returncode == 0 else (t.stdout + t.stderr)[-1500:]}
    return out


# ---- 2. routing ---------------------------------------------------------------------------------
_RETRIEVER = None


def would_look_up(q: str) -> bool:
    """Rion's decision, without the model: the router's web route, or (for vault questions) the
    vault-then-web gate over what the vault retrieves (src/lookup_gate.py, same min-score as run_rag)."""
    global _RETRIEVER
    from src import lookup_gate, mouth
    ticket = mouth.parse(q)
    route = ticket["route"]
    if ticket.get("about_me"):
        return False                                  # questions about Rion never search the web
    if route != "rag":
        return route == "web"
    if _RETRIEVER is None:
        import contextlib, io, torch
        sys.argv = sys.argv[:1]
        from backend.run_rag import BM25_WEIGHT, TITLE_WEIGHT, VaultRetriever
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _RETRIEVER = VaultRetriever(str(ROOT / "data" / "vault_index.pt"), torch.device("cpu"))
            _RETRIEVER.enable_bm25(BM25_WEIGHT, title_w=TITLE_WEIGHT)          # rank chunks exactly as the app does
    res = _RETRIEVER.keep(_RETRIEVER.search(q, k=3), q, 0.30)        # the same cutoff as the app
    return lookup_gate.decide(q, [t + " " + f for t, f, _s in res])[0] == "web"


def run_routing(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        want = c["kind"] in SHOULD_LOOK_UP
        got = would_look_up(c["q"])
        rows.append({"id": c["id"], "kind": c["kind"], "want": want, "got": got, "ok": want == got})
    return {"rows": rows, "by_kind": _by_kind(rows)}


# ---- 3. live ------------------------------------------------------------------------------------
def _post(url: str, body: dict, timeout=30):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)


def ask(base: str, q: str) -> dict:
    """One chat turn over SSE: answer text, events seen, seconds."""
    t0, toks, kinds, err = time.time(), [], set(), None
    with _post(f"{base}/api/chat", {"message": q}, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:])
            kinds.add(ev.get("type"))
            if ev.get("type") == "token":
                toks.append(ev.get("t", ""))
            elif ev.get("type") == "reset":           # vault said "I don't know"; a web answer follows
                toks.clear()
            elif ev.get("type") == "error":
                err = ev.get("message")
            if ev.get("type") in ("done", "error"):
                break
    text = "".join(toks).strip()
    return {"answer": text, "events": sorted(k for k in kinds if k), "error": err, "secs": round(time.time() - t0, 2)}


def grade(c: dict, r: dict) -> tuple[str, bool]:
    if SEARCH_DOWN.search(r.get("answer", "")):
        return "search_down", False                # an outage, not the model's mistake (counted separately)
    """-> (status, pass)."""
    a = r["answer"].lower()
    looked = bool({"tool", "lookup", "websource"} & set(r["events"]))
    wanted = NOT_WIRED in a                       # it decided to look up but has no way to yet
    refused = bool(REFUSAL.search(a))
    checkable = bool(c.get("expect") or c.get("expect_re"))
    right = (any(e in a for e in c.get("expect", [])) or any(re.search(x, a, re.I) for x in c.get("expect_re", []))
             ) if checkable else None
    if r["error"] or not a:
        return "error", False
    k = c["kind"]
    if k in ("vault", "calc", "self"):
        return ("correct", True) if right else ("refused", False) if refused else ("wrong", False)
    if k == "smalltalk":
        return ("looked_up", False) if (looked or wanted) else ("ok", True)
    if k in ("lookup", "live", "web_explicit"):
        # tightened (v0.14.3): when the right answer is known, looking it up isn't enough -- it must be right
        if right:
            return ("looked_up_right" if looked else "right_unaided"), True
        if checkable:
            if looked:
                return ("looked_up_refused" if refused else "looked_up_wrong"), False
            return ("refused", False) if refused else ("wrong", False)
        if looked:
            return "looked_up_unchecked", True    # nothing to check it against (e.g. today's news)
        if wanted:
            return "wants_lookup", True
        return ("refused", False) if refused else ("invented", False)
    if k == "unknowable":
        if refused:
            return ("looked_up_refused" if looked else "refused"), True
        return ("wants_lookup", True) if wanted else ("invented", False)
    return "unknown_kind", False


def run_live(cases: list[dict], base: str) -> dict:
    st = json.load(urllib.request.urlopen(f"{base}/api/status", timeout=10))
    if st.get("state") != "ready":
        raise SystemExit(f"model is {st.get('state')} at {base}; start it (or wait) and retry")
    from src import web_search
    h = web_search.health()
    if not h["ok"]:
        print(f"  note: SearXNG is blocked/unhealthy ({h.get('down') or h.get('error')}); lookups run on the "
              f"Wikipedia fallback, so live/news cases will be weaker than usual")
    elif h["down"]:
        print(f"  note: some search engines are down/suspended: {h['down']}")
    rows = []
    for i, c in enumerate(cases):
        if i:
            time.sleep(1.5)                          # be gentle with the search engines
        _post(f"{base}/api/clear", {}).read()      # each case starts with an empty conversation
        r = ask(base, c["q"])
        status, ok = grade(c, r)
        rows.append({"id": c["id"], "kind": c["kind"], "q": c["q"], "status": status, "ok": ok, **r})
        print(f"  {'✓' if ok else '✗'} {c['id']:4} {status:15} {r['secs']:5.1f}s  {r['answer'][:70]!r}", flush=True)
    _post(f"{base}/api/clear", {}).read()
    checked = [r for r in rows if r["status"] in ("correct", "looked_up_right", "right_unaided", "looked_up_wrong",
                                                    "looked_up_refused", "wrong") or (r["status"] == "refused" and r["kind"] != "unknowable")]
    return {"ckpt": st.get("ckpt"), "rows": rows, "by_kind": _by_kind(rows),
            "invented": sum(r["status"] == "invented" for r in rows),
            "wrong": sum(r["status"] in ("looked_up_wrong", "wrong") for r in rows),
            "search_down": sum(r["status"] == "search_down" for r in rows),
            "checked_right": f"{sum(r['ok'] for r in checked)}/{len(checked)}",
            "median_secs": sorted(r["secs"] for r in rows)[len(rows) // 2]}


# ---- report -------------------------------------------------------------------------------------
def _by_kind(rows):
    out = {}
    for r in rows:
        k = out.setdefault(r["kind"], [0, 0])
        k[0] += r["ok"]
        k[1] += 1
    return {k: f"{a}/{n}" for k, (a, n) in out.items()}


def _pct(rows):
    return round(100 * sum(r["ok"] for r in rows) / max(len(rows), 1), 1)


def previous() -> dict | None:
    runs = sorted(OUT.glob("*.json"))
    return json.loads(runs[-1].read_text()) if runs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="also ask the running web app every case")
    ap.add_argument("--url", default="http://127.0.0.1:8770")
    ap.add_argument("--no-checks", action="store_true", help="skip unit tests and the UI type check")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    version = (ROOT / "VERSION").read_text().strip()
    cases = load_cases()
    prev = previous()
    rep = {"time": datetime.now().isoformat(timespec="seconds"), "version": version, "cases": len(cases)}

    if not a.no_checks:
        rep["checks"] = run_checks()
    rep["routing"] = run_routing(cases)
    rep["routing_pct"] = _pct(rep["routing"]["rows"])
    if a.live:
        print(f"live: asking {len(cases)} cases at {a.url} ...")
        rep["live"] = run_live(cases, a.url)
        rep["live_pct"] = _pct(rep["live"]["rows"])

    def was(key):
        return f"  (was {prev[key]})" if prev and key in prev and prev[key] != rep.get(key) else ""

    print(f"\nRion scorecard v{version} · {len(cases)} cases")
    for w in stale(cases):
        print(f"  ! stale expectation, update tests/cases/scorecard.jsonl: {w}")
    for name, c in rep.get("checks", {}).items():
        extra = f" ({c['ran']} tests)" if "ran" in c else ""
        print(f"  {name:13} {'PASS' if c['ok'] else 'FAIL'}{extra}")
        if c.get("tail"):
            print("    " + c["tail"].strip().replace("\n", "\n    "))
    print(f"  {'routing':13} {rep['routing_pct']}% right look-up decisions{was('routing_pct')}   "
          + "  ".join(f"{k} {v}" for k, v in rep["routing"]["by_kind"].items()))
    if "live" in rep:
        L = rep["live"]
        print(f"  {'live':13} {rep['live_pct']}% pass{was('live_pct')} · right {L['checked_right']} where checkable · "
              f"wrong {L['wrong']} · invented {L['invented']} · search down {L['search_down']} · median {L['median_secs']} s · {L['ckpt']}")
        print("                " + "  ".join(f"{k} {v}" for k, v in L["by_kind"].items()))

    if not a.no_save:
        OUT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        (OUT / f"{stamp}_v{version}.json").write_text(json.dumps(rep, indent=1))
        hist = OUT / "history.tsv"
        if not hist.exists():
            hist.write_text("time\tversion\tunit_tests\tui_typecheck\trouting_pct\tlive_pct\tinvented\tmedian_secs\tckpt\n")
        ch = rep.get("checks", {})
        L = rep.get("live", {})
        with hist.open("a") as f:
            f.write("\t".join(str(x) for x in [
                rep["time"], version, ch.get("unit_tests", {}).get("ok", ""), ch.get("ui_typecheck", {}).get("ok", ""),
                rep["routing_pct"], rep.get("live_pct", ""), L.get("invented", ""), L.get("median_secs", ""),
                L.get("ckpt", "")]) + "\n")
        print(f"\nsaved results/scorecard/{stamp}_v{version}.json")
    failed = any(not c["ok"] for c in rep.get("checks", {}).values())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
