"""
context_pack.py -- fit retrieved notes into a small token budget by SENTENCE instead of by chunk.

The old packer (`run_rag.fit_context`) keeps whole index chunks until the budget runs out. Chunks are up to
600 characters, neighbours overlap by 100, and most of each chunk is unrelated to the question, so the
500M's ~300-token note budget usually holds 2-3 chunks, partly duplicated.

This packer (idea from context-compress, MIT; no code taken):
  1. splits each chunk into units: prose sentences, and whole list items / table rows;
  2. scores each unit: BM25 against the question + entity names, plus a bonus for a note's opening
     sentence ("X is a ... founded in ...") and a small prior from the chunk's retrieval rank;
  3. drops near-duplicates (word 3-gram Jaccard > `dup`), which removes the chunk overlap;
  4. fills the budget greedily, best first, with real tokenizer counts;
  5. writes one block per note -- "# <Title>" then its kept units in their original order -- with the notes
     ordered best-first (or best-last, nearest the question: Cycle 100's ordering arm).

Pure Python, no torch. `count` is any text -> token-count function (run_rag passes len(sp.Encode(...))).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_STOP = frozenset("""
a an and are as at be been by did do does for from had has have how i in is it its me my of on or that the
their them they this to was were what when where which who whom whose why will with you your tell about
""".split())
_HEADING = re.compile(r"#{1,6}[ \t]+[^#\n]*")
_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+|^\s*\|")
_ABBREV = r"(?<!\b[A-Z]\.)(?<!\bInc\.)(?<!\bCo\.)(?<!\bSt\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bJr\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
_SENT_END = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD = re.compile(r"[a-z0-9]+")


@dataclass
class Unit:
    text: str
    note: str          # file the chunk came from
    rank: int          # retrieval rank of the chunk (0 = best)
    pos: int           # position inside the chunk
    item: bool         # list item / table row (rendered on its own line)
    opener: bool       # the note's first prose sentence
    score: float = 0.0


def stem(w: str) -> str:
    """Light suffix stripping so the question's word meets the note's: headquartered / headquarters,
    founded / founder / founders."""
    for suf in ("ered", "ers", "ing", "ed", "er", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def terms(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]


def split_units(text: str, note: str, rank: int) -> list[Unit]:
    """Chunk text -> units. Headings are dropped (each note block gets its own title line)."""
    starts_note = text.lstrip().startswith("# ")
    out: list[Unit] = []
    para: list[str] = []

    def flush():
        if not para:
            return
        joined = " ".join(" ".join(para).split())
        para.clear()
        for s in _SENT_END.split(joined):
            if len(s.strip()) > 2:
                out.append(Unit(s.strip(), note, rank, len(out), False, False))

    for line in _HEADING.sub("\n", text).split("\n"):
        if not line.strip():
            flush()
        elif _ITEM.match(line):
            flush()
            out.append(Unit(line.strip(), note, rank, len(out), True, False))
        else:
            para.append(line)
    flush()
    if starts_note:
        first = next((u for u in out if not u.item), None)
        if first:
            first.opener = True
    return out


def title_of(note: str, chunks: list[str]) -> str:
    """The note's own "# Title" heading when one of its chunks starts the note, else its file name."""
    for t in chunks:
        m = re.match(r"\s*#[ \t]+([^#\n]+)", t)
        if m:
            return m.group(1).strip()
    stem = re.split(r"[\\/]", note)[-1]
    return re.sub(r"\.md$", "", stem).replace("-", " ").strip()


def shingles(text: str) -> set[tuple[str, ...]]:
    w = _WORD.findall(text.lower())
    return {tuple(w[i:i + 3]) for i in range(max(len(w) - 2, 1))} if w else set()


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def bm25(units: list[Unit], query: list[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    docs = [terms(u.text) for u in units]
    n = len(docs)
    avg = sum(map(len, docs)) / n if n else 1.0
    df = Counter(t for d in docs for t in set(d))
    q = set(query)
    out = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in q & tf.keys():
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / (avg or 1)))
        out.append(s)
    return out


def pack(question: str, results, budget: int, count, entities=(), order: str = "best_first",
         dup: float = 0.7, opener_bonus: float = 0.3, rank_prior: float = 0.2, named_bonus: float = 0.5,
         focus: bool = False) -> str:
    """results: [(text, file, score), ...] in retrieval order (already sanitized)."""
    results = list(results)
    if not results or budget <= 0:
        return ""
    units: list[Unit] = []
    chunks_by_note: dict[str, list[str]] = {}
    for rank, (text, note, _score) in enumerate(results):
        chunks_by_note.setdefault(note, []).append(text)
        units += split_units(text, note, rank)
    if not units:
        return ""

    titles = {n: title_of(n, c) for n, c in chunks_by_note.items()}
    # Names don't tell sentences apart (every sentence of the Ford note is about Ford, and repeats "Ford"),
    # so score on the question's OTHER words. Names only decided which notes were retrieved.
    names = {t for x in [*entities, *titles.values()] for t in terms(x)}
    query = [t for t in terms(question) if t not in names] or terms(question)
    raw = bm25(units, query)
    top = max(raw) or 1.0
    # Cycle 100 B: with names out of the score, "Where is Boeing headquartered?" kept SpaceX's "Headquarters:"
    # line as readily as Boeing's, and the model answered Hawthorne. Notes the question NAMES come first.
    asked = set(terms(question)) | {t for e in entities for t in terms(e)}
    named = {n for n, t in titles.items() if set(terms(t)) & asked}
    if focus and named:                            # leave out notes the question doesn't name (distractors)
        units = [u for u in units if u.note in named]
        raw = bm25(units, query)
        top = max(raw) or 1.0
    for u, r in zip(units, raw):
        u.score = (r / top + opener_bonus * u.opener + rank_prior * (1 - u.rank / len(results))
                   + named_bonus * (u.note in named))

    kept: list[Unit] = []
    seen: list[set] = []
    used = 0
    ranked = sorted(units, key=lambda u: (-u.score, u.rank, u.pos))
    firsts = list({u.note: u for u in reversed(ranked)}.values())[::-1]   # each note's best unit
    firsts.sort(key=lambda u: (-u.score, u.rank))
    # Fairness first (Cycle 89's lesson): every note gets its best unit before any note gets a second.
    for u in firsts + ranked:
        if u in kept:
            continue
        sh = shingles(u.text)
        if any(jaccard(sh, s) > dup for s in seen):
            continue
        cost = count(u.text) + 1 + (0 if any(k.note == u.note for k in kept) else count(f"# {titles[u.note]}") + 2)
        if used + cost > budget:
            continue
        kept.append(u)
        seen.append(sh)
        used += cost

    if not kept:                                   # nothing fits whole: keep the best unit, cut to fit
        u = max(units, key=lambda u: u.score)
        text, n = u.text, budget - count(f"# {titles[u.note]}") - 2
        while text and count(text) > max(n, 1):
            text = text[: int(len(text) * 0.9)]
        return f"# {titles[u.note]}\n{text.strip()}"

    def render(units_: list[Unit]) -> str:
        asked = set(terms(question))               # a note the question names goes ahead of one it doesn't
        best = {}
        for k in units_:
            named = 1.0 if asked & set(terms(titles[k.note])) else 0.0
            best[k.note] = max(best.get(k.note, -1e9), k.score + named)
        notes = sorted(best, key=lambda n: -best[n])
        if order == "best_last":
            notes.reverse()
        blocks = []
        for n in notes:
            body, line = [], []
            for k in sorted((k for k in units_ if k.note == n), key=lambda k: (k.rank, k.pos)):
                if k.item:
                    if line:
                        body.append(" ".join(line))
                        line = []
                    body.append(k.text)
                else:
                    line.append(k.text)
            if line:
                body.append(" ".join(line))
            blocks.append(f"# {titles[n]}\n" + "\n".join(body))
        return "\n\n".join(blocks)

    out = render(kept)
    while count(out) > budget and len(kept) > 1:   # per-unit counts are estimates: trim the weakest
        kept.remove(min(kept, key=lambda k: k.score))
        out = render(kept)
    return out
