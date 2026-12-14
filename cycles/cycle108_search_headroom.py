"""Cycle 108, gems #14/#38 (teach search with RL: Search-R1 / ZeroSearch / Tina): how much is left to win?

RL would teach two things: WHEN to search (vault vs web) and WHAT query finds the right note. Today both are
rules (src/lookup_gate.py since Cycle 102; the question itself as the query since Cycle 104). RL costs GPU-days
on the 500M, so before paying it, count the errors the rules still make -- that is the most RL could fix.

  1. routing on 40 FRESH questions (data/cycle108/fresh_routing.jsonl, never used to tune the gate)
  2. retrieval on the fresh vault questions: is the right note in the top 3?
  python cycles/cycle108_search_headroom.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import scorecard  # noqa: E402

SHOULD = scorecard.SHOULD_LOOK_UP


def main():
    cases = [json.loads(l) for l in (ROOT / "data/cycle108/fresh_routing.jsonl").read_text().splitlines() if l.strip()]
    rows, misses = [], []
    for c in cases:
        want, got = c["kind"] in SHOULD, scorecard.would_look_up(c["q"])
        rows.append(want == got)
        if want != got:
            misses.append(f"  routing  {c['id']} {c['kind']:10s} want={'web' if want else 'vault'}  {c['q']}")
    vault = [c for c in cases if c["kind"] == "vault"]
    r = scorecard._RETRIEVER
    hit = 0
    for c in vault:
        res = r.search(c["q"], k=3)
        names = [Path(str(f)).stem for _t, f, *_ in res]
        ok = any(c["gold"].lower() in n.lower() for n in names)
        hit += ok
        if not ok:
            misses.append(f"  retrieve {c['id']} gold={c['gold']}  got={names}  {c['q']}")
    out = {"routing_ok": sum(rows), "routing_n": len(rows), "retrieval_ok": hit, "retrieval_n": len(vault),
           "misses": misses}
    (ROOT / "data/cycle108/search_headroom.json").write_text(json.dumps(out, indent=1))
    print(f"routing   {sum(rows)}/{len(rows)} right on fresh questions")
    print(f"retrieval {hit}/{len(vault)} fresh vault questions have the right note in the top 3")
    print("\n".join(misses) or "  (no misses)")


if __name__ == "__main__":
    main()
