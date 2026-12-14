"""dreams.py -- work out, while Rion is idle, the answers that need many notes at once (gem #20; idea from
letta-ai/sleep-time-compute, no code).

The 500M only ever sees the top few chunks, so "which car company is the oldest?", "which companies are in Germany?"
or "who founded more than one company?" cannot be answered live: the answer is spread over dozens of notes. A dream
pass reads every company note's facts, works those answers out ahead of time, and writes each as a short card in
rion_memory/Dreams/ (type: dreamed). Search then finds one card instead of needing thirty notes.

No model is involved: every card is computed from frontmatter facts, so a card is exactly as right as the notes.
Cards are rewritten only when their text changes, and cards whose answer no longer exists are deleted.

It also notices things that don't add up (data/dreams_report.md): a note that gives a company a different founding
year than the company's own note. Those are reported, never "fixed".

  python -m src.dreams            # one pass, prints what changed
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

FOLDER = "Dreams"
TYPE = "dreamed"
REPORT = "data/dreams_report.md"
STATE = "data/dreams_state.json"
MIN_GROUP = 3                     # a roster of fewer companies is not worth a card
MAX_PLACE = 30                    # "62 companies in the USA" is too long to read or to fit the context

# industry label -> (group key, how a question names it)
GROUPS = [
    (r"^automotive", "car-makers", "Car makers (automotive companies, car companies, automakers)"),
    (r"^artificial intelligence", "ai-companies", "AI companies (artificial intelligence labs and startups)"),
    (r"semiconductor", "chip-makers", "Chip makers (semiconductor companies)"),
    (r"bank|financ|payment|invest", "finance", "Finance companies (banks, payments, investment)"),
    (r"software|internet|cloud|e-commerce|social media|computer|electronics|networking|information technology",
     "tech-companies", "Tech companies (software, internet, hardware)"),
]


_MANY = re.compile(
    r"\b(oldest|newest|youngest|earliest|latest|first|most recent|which (?:companies|company|car|cars|ai|chip|"
    r"finance|tech|automakers?|makers?|firms?|ones?)|what (?:companies|car|ai|chip|tech|firms)|list|how many|all (?:the|my)?"
    r"|more than one|several|multiple|based in|headquartered in|located in|are in|companies in|makers in|"
    r"own(?:s|ed)? by)\b", re.I)


def asks_many(question: str) -> bool:
    """A question whose answer spans many notes (a ranking, a roster, a place, a count). Dream cards are only
    searched for these: "Who founded the maker of the PCs?" must reach HP's note, not the founders roster."""
    return bool(_MANY.search(question or ""))


def _year(v) -> int | None:
    m = re.search(r"\b(1[6-9]\d\d|20\d\d)\b", str(v or ""))
    return int(m.group(1)) if m else None


US_STATES = {"Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida",
             "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
             "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska",
             "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
             "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee",
             "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming"}


# "Tbilisi, Georgia" is the country; "Atlanta, Georgia" the US state. A US state's card is titled
# "Georgia, USA" so the two never share one.
GEORGIA_COUNTRY_CITIES = {"Tbilisi", "Batumi", "Kutaisi", "Rustavi", "Zugdidi", "Gori", "Poti"}
STATE_ALSO_COUNTRY = {"Georgia"}


def _places(hq: str) -> list[tuple[str, str, str]]:
    """[(country, US state or "", city)] for each location: "Toronto, Canada & San Francisco, USA" is two;
    "San Francisco, California" is in the USA."""
    out = []
    locs = []
    for loc in re.split(r"\s*[&;]\s*", re.sub(r"\(.*?\)", "", hq or "")):
        # "and" joins two places only when both halves are places ("Austin, Texas and Berlin, Germany"),
        # not inside a name ("Port of Spain, Trinidad and Tobago")
        halves = re.split(r"\s+and\s+", loc)
        locs += halves if len(halves) > 1 and all("," in h for h in halves) else [loc]
    for loc in locs:
        parts = [p.strip() for p in loc.split(",") if p.strip()]
        if not parts:
            continue
        last = {"United States": "USA", "US": "USA", "U.S.": "USA", "United Kingdom": "UK",
                "England": "UK"}.get(parts[-1], parts[-1])
        if last == "Georgia" and parts[0] in GEORGIA_COUNTRY_CITIES:
            out.append(("Georgia", "", parts[0]))
        elif last in US_STATES:
            out.append(("USA", last, parts[0]))
        elif last == "USA":
            out.append(("USA", parts[-2] if len(parts) >= 3 and parts[-2] in US_STATES else "", parts[0]))
        else:
            out.append((last, "", parts[0]))
    return out


def _people(founders: str) -> list[str]:
    s = re.sub(r"\band others\b|\bet al\.?", "", founders or "")
    return [p.strip() for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", s) if len(p.strip().split()) >= 2]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def build(store) -> list[dict]:
    """Cards from a FactStore: [{slug, title, text, sources}]."""
    rows = []
    for canon, f in store.facts.items():
        name = store.display.get(canon) or store.stem.get(canon, canon)
        rows.append({"canon": canon, "name": name, "year": _year(f.get("founded")),
                     "industry": f.get("industry", ""), "hq": f.get("headquarters", ""),
                     "founders": f.get("founders", ""), "parent": f.get("parent", ""),
                     "file": store.stem.get(canon, canon)})
    cards = []

    def card(slug, title, lines, srcs):
        cards.append({"slug": slug, "title": title, "text": "\n".join(lines),
                      "sources": sorted({r["file"] for r in srcs})})

    def oldest_first(rs, label):
        rs = sorted([r for r in rs if r["year"]], key=lambda r: (r["year"], r["name"]))
        if len(rs) < MIN_GROUP:
            return None
        roster = ", ".join(f"{r['name']} ({r['year']})" for r in rs)
        # the answer first: a long roster gets cut by the context budget, the summary must not
        return [f"{label}: the oldest in your notes is {rs[0]['name']}, founded in {rs[0]['year']}; "
                f"the newest is {rs[-1]['name']}, founded in {rs[-1]['year']}.",
                f"All {len(rs)}, oldest first: {roster}."], rs

    got = oldest_first(rows, "All companies")
    if got:
        card("companies-oldest-first", "Every company in your notes, oldest to newest", *got)
    for pat, key, label in GROUPS:
        rs = [r for r in rows if re.search(pat, r["industry"], re.I)]
        got = oldest_first(rs, label)
        if got:
            card(f"{key}-oldest-first", f"{label.split(' (')[0]}, oldest to newest", *got)

    by_place = defaultdict(dict)              # place -> {canon: (row, city)}
    for r in rows:
        for country, state, city in _places(r["hq"]):
            by_place[country].setdefault(r["canon"], (r, city))
            if state:
                key = f"{state}, USA" if state in STATE_ALSO_COUNTRY else state
                by_place[key].setdefault(r["canon"], (r, city))
    for place, hits in by_place.items():
        if not MIN_GROUP <= len(hits) <= MAX_PLACE:
            continue
        pairs = sorted(hits.values(), key=lambda x: x[0]["name"])
        rs = [r for r, _ in pairs]
        where = ", ".join(f"{r['name']} ({city})" for r, city in pairs)
        slug = _slug(place) or hashlib.sha1(place.encode()).hexdigest()[:8]   # "東京" has no latin letters
        card(f"headquartered-in-{slug}", f"Companies headquartered in {place}",
             [f"Companies in your notes headquartered in {place} ({len(rs)}): {where}."], rs)

    founders = defaultdict(list)
    for r in rows:
        for p in _people(r["founders"]):
            founders[p].append(r)
    serial = {p: rs for p, rs in founders.items() if len(rs) >= 2}
    if serial:
        lines = [f"{p} founded or co-founded {len(rs)} companies in your notes: "
                 f"{', '.join(r['name'] for r in sorted(rs, key=lambda r: r['year'] or 0))}."
                 for p, rs in sorted(serial.items())]
        card("people-who-founded-several-companies", "People who founded more than one company",
             lines, [r for rs in serial.values() for r in rs])

    parents = defaultdict(list)
    for r in rows:
        if r["parent"]:
            parents[re.sub(r"\s*\(.*?\)\s*", "", r["parent"]).strip()].append(r)
    for parent, rs in parents.items():
        if len(rs) >= 2:
            card(f"owned-by-{_slug(parent)}", f"Companies owned by {parent}",
                 [f"Companies in your notes owned by {parent}: {', '.join(sorted(r['name'] for r in rs))}."], rs)
    return cards


def mismatches(store, vault: str) -> list[str]:
    """Notes outside companies/ that give a company a different founding year than its own note."""
    names = {}
    for canon in store.facts:
        for n in {store.display.get(canon, ""), store.stem.get(canon, "").replace("-", " ")}:
            if len(n) >= 4:
                names[n] = canon
    if not names:
        return []
    pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b[^.\n]{0,60}?"
                     r"\bfounded\b[^.\n]{0,25}?\b(1[6-9]\d\d|20\d\d)\b")
    name_res = {n: re.compile(r"\b" + re.escape(n) + r"\b") for n in names}
    out = []
    for root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if d not in ("_thinking", "Templates", "_fixtures", FOLDER, ".obsidian")]
        if "/companies" in root.replace("\\", "/"):
            continue
        for fn in files:
            if not fn.endswith(".md"):
                continue
            path = os.path.join(root, fn)
            text = open(path, encoding="utf-8", errors="ignore").read()
            pos = 0
            while (m := pat.search(text, pos)):
                pos = m.end()
                canon = names[m.group(1)]
                # the year belongs to someone else when another company sits between the name and the year,
                # or right after it in brackets: "... founded in 1947 (Ferrari)"
                between = text[m.end(1):m.start(2)]
                after = re.match(r"\s*\(([^)\n]{1,40})\)", text[m.end():])
                if any(other.search(between) or (after and other.search(after.group(1)))
                       for n, other in name_res.items() if names[n] != canon):
                    pos = m.end(1)  # retry from here: the nearer company gets its own look
                    continue
                want = _year(store.facts[canon].get("founded"))
                if want and int(m.group(2)) != want:
                    rel = os.path.relpath(path, vault)
                    out.append(f"{rel}: says {m.group(1)} was founded in {m.group(2)}; "
                               f"{store.stem.get(canon, canon)}.md says {want}.")
    return sorted(set(out))


def render(c: dict, today: str) -> str:
    return (f"---\ntype: {TYPE}\ndreamed: {today}\nsources: {', '.join(c['sources'])}\n---\n\n"
            f"# {c['title']}\n\n{c['text']}\n\n"
            f"_Worked out by Rion from the facts in {len(c['sources'])} company notes. Rewritten when they change; "
            f"delete it and the next pass makes it again._\n")


def is_card(text: str) -> bool:
    """Written by a dream pass (frontmatter type: dreamed)."""
    m = re.match(r"---\n(.*?)\n---", text.replace("\r\n", "\n"), re.S)
    return bool(m and re.search(rf"^type:\s*{TYPE}\s*$", m.group(1), re.M))


def body_of(text: str) -> str:
    """What gets indexed: the card without frontmatter or the footer line."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        text = text[end + 4:] if end != -1 else text
    return re.sub(r"\n_Worked out by Rion.*$", "", text.strip(), flags=re.S).strip()


def dream(vault: str = "rion_memory", today: str | None = None, store=None, report: str = REPORT,
          state: str = STATE) -> dict:
    """One pass. Writes changed cards, deletes stale ones, rewrites the report. Returns a summary dict."""
    from src.fact_lookup import FactStore
    today = today or date.today().isoformat()
    store = store or FactStore(os.path.join(vault, "03-Knowledge/companies"))
    folder = Path(vault, FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    cards = build(store)
    written, same = [], 0
    for c in cards:
        path = folder / f"{c['slug']}.md"
        if path.exists() and body_of(path.read_text(encoding="utf-8")) == body_of(render(c, today)):
            same += 1
            continue
        tmp = path.with_suffix(".tmp")
        tmp.write_text(render(c, today), encoding="utf-8")
        tmp.replace(path)
        written.append(path.name)
    keep = {f"{c['slug']}.md" for c in cards}
    # only cards this pass wrote: a note you saved in Dreams/ yourself is never deleted
    removed = [p.name for p in folder.glob("*.md") if p.name not in keep
               and is_card(p.read_text(encoding="utf-8", errors="ignore"))]
    for name in removed:
        (folder / name).unlink()
    odd = mismatches(store, vault)
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(f"# Things that don't add up ({today})\n\n"
                            + ("\n".join(f"- {o}" for o in odd) if odd else "Nothing found.") + "\n",
                            encoding="utf-8")
    summary = {"time": today, "cards": len(cards), "written": written, "unchanged": same, "removed": removed,
               "mismatches": len(odd)}
    Path(state).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def vault_stamp(vault: str = "rion_memory") -> str:
    """Changes whenever a company note changes: the dream pass only needs to run then."""
    h = hashlib.sha1()
    for p in sorted(Path(vault, "03-Knowledge/companies").glob("*.md")):
        st = p.stat()
        h.update(f"{p.name}:{st.st_mtime_ns}:{st.st_size}".encode())
    return h.hexdigest()


def sync_plan(vault, metadata: list[dict]) -> tuple[list[dict], set]:
    """Dream cards to (re)index and indexed ones to drop. A changed card is dropped and added again."""
    on_disk = {}
    for p in sorted(Path(vault, FOLDER).glob("*.md")):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if is_card(text):                            # a note of your own in Dreams/ is not a dream card
            on_disk[f"{FOLDER}/{p.name}"] = body_of(text)
    indexed = {m["file"].replace("\\", "/"): m["text"] for m in metadata
               if m["file"].replace("\\", "/").startswith(FOLDER + "/")}
    stale = {f for f, t in indexed.items() if f not in on_disk or on_disk[f] != t}
    add = [{"file": f, "text": t, "type": TYPE} for f, t in on_disk.items() if f not in indexed or f in stale]
    return add, stale


if __name__ == "__main__":
    print(json.dumps(dream(), indent=1))
