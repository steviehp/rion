"""
promote_vault_entities.py -- turn facts inside company notes into nodes of the mesh.

WHY. cycle84 built a working typed-edge dispatcher and then found the vault
cannot use most of its vocabulary: 95 company notes, 2 people notes, 0 place
notes, and 0 typed edges out of 4,398 wikilinks. `founded_by` and
`headquartered_in` have nowhere to point, because Enzo Ferrari and Maranello are
strings inside Ferrari.md rather than notes. The mesh is not under-linked, it is
under-populated on one axis.

The vault backfill made this mechanical: all 95 company notes now carry
`founders:` and `headquarters:` frontmatter, so the nodes can be generated
rather than authored.

WHAT IS DELIBERATELY NOT PROMOTED. Countries (16 of them). "Italy is a country"
is a retrieval-diluting stub -- audit_vault already flags thin notes as a real
cost, and a country adds no edge a city does not already carry. Countries stay
as frontmatter on the city notes.

Every generated note carries its backlinks as CONTENT, not just frontmatter, so
it is a genuine index rather than a stub: an Elon Musk note lists Tesla, SpaceX
and xAI; a San Francisco note lists the 11 companies headquartered there. Those
hub notes are the point -- they are the edges the mesh was missing.

Idempotent: existing notes are never overwritten, and edges are not duplicated.

Usage:
  python cycles/promote_vault_entities.py --dry-run
  python cycles/promote_vault_entities.py
  python run_vault_indexer.py --vault rion_memory --output data/vault_index.pt
"""
import os
import re
import sys
import argparse
from collections import defaultdict

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)
from src.fact_lookup import FactStore

VAULT = "rion_memory"
PEOPLE_DIR = os.path.join(VAULT, "01-People")
PLACES_DIR = os.path.join(VAULT, "03-Knowledge", "places")
COMPANIES_DIR = os.path.join(VAULT, "03-Knowledge", "companies")

# Tokens that appear in a `founders:` list but are not people.
NON_NAMES = {"others", "and others", "et al", "et al.", "unknown", "n/a", "none"}


def slug(name):
    return re.sub(r"[^\w\s-]", "", name).strip().replace(" ", "-")


def split_founders(raw):
    out = []
    for part in re.split(r",| and ", raw or ""):
        n = part.strip().rstrip(".")
        if not n or len(n) < 3 or n.lower() in NON_NAMES:
            continue
        out.append(n)
    return out


_STEMS = {}


def load_stems(companies_dir):
    """canonical lower key -> the note's ACTUAL filename stem.

    Wikilinks must match the file on disk. Title-casing the canonical key
    produced [[Openai]], [[Spacex]] and [[Xai]] for notes actually named
    OpenAI.md, SpaceX.md and xAI.md -- links that look wrong to a reader and
    depend on case-insensitive resolution to work at all.
    """
    _STEMS.clear()
    for fn in os.listdir(companies_dir):
        if fn.endswith(".md"):
            _STEMS[fn[:-3].lower()] = fn[:-3]


def display(canon):
    return _STEMS.get(canon, canon.replace("-", " ").title())


def collect(fs):
    people = defaultdict(list)     # person -> [company canon]
    places = defaultdict(list)     # city   -> [company canon]
    country_of = {}
    for canon, f in sorted(fs.facts.items()):
        for p in split_founders(f.get("founders", "")):
            people[p].append(canon)
        hq = f.get("headquarters", "")
        if hq:
            parts = [x.strip() for x in hq.split(",") if x.strip()]
            if parts:
                places[parts[0]].append(canon)
                if len(parts) > 1:
                    country_of.setdefault(parts[0], parts[-1])
    return people, places, country_of


def person_note(name, companies):
    links = ", ".join(f"[[{display(c)}]]" for c in companies)
    verb = "co-founded" if len(companies) > 1 else "founded"
    return (f"---\ntype: person\nrole: founder\n"
            f"founded: {', '.join(display(c) for c in companies)}\n---\n\n"
            f"# {name}\n\n## Overview\n{name} {verb} {links}.\n\n"
            f"## Companies\n"
            + "".join(f"- [[{display(c)}]]\n" for c in companies))


def place_note(city, companies, country):
    links = "".join(f"- [[{display(c)}]]\n" for c in companies)
    head = f"{city}, {country}" if country else city
    return (f"---\ntype: place\n" + (f"country: {country}\n" if country else "")
            + f"companies: {len(companies)}\n---\n\n"
            f"# {city}\n\n## Overview\n{head} is the headquarters of "
            f"{len(companies)} compan{'y' if len(companies)==1 else 'ies'} in this vault.\n\n"
            f"## Companies headquartered here\n{links}")


def add_edges(path, edges, dry):
    """Append typed `rel :: [[target]]` lines under ## Relations, skipping dupes."""
    text = open(path, encoding="utf-8").read()
    have = set(re.findall(r"^-\s*([a-z_]+)\s*::\s*\[\[([^\]|]+)", text, re.M))
    new = [(r, t) for r, t in edges if (r, t) not in have]
    if not new:
        return 0
    lines = "".join(f"- {r} :: [[{t}]]\n" for r, t in new)
    if "## Relations" in text:
        text = text.replace("## Relations\n", "## Relations\n" + lines, 1)
    else:
        text = text.rstrip("\n") + "\n\n## Relations\n" + lines
    if not dry:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return len(new)


def main():
    ap = argparse.ArgumentParser(description="Promote founders and HQs to notes")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-companies-for-place", type=int, default=1,
                    help="only create a city note when it hosts at least this many")
    ap.add_argument("--no-places", action="store_true")
    ap.add_argument("--no-people", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print("*** DRY RUN -- nothing written ***")
    fs = FactStore(COMPANIES_DIR)
    load_stems(COMPANIES_DIR)
    people, places, country_of = collect(fs)
    places = {c: v for c, v in places.items()
              if len(v) >= args.min_companies_for_place}

    created_p = created_c = skipped = 0
    if not args.no_people:
        os.makedirs(PEOPLE_DIR, exist_ok=True)
        for name, comps in sorted(people.items()):
            path = os.path.join(PEOPLE_DIR, slug(name) + ".md")
            if os.path.exists(path):
                skipped += 1
                continue
            if not args.dry_run:
                open(path, "w", encoding="utf-8", newline="\n").write(
                    person_note(name, comps))
            created_p += 1

    if not args.no_places:
        os.makedirs(PLACES_DIR, exist_ok=True)
        for city, comps in sorted(places.items()):
            path = os.path.join(PLACES_DIR, slug(city) + ".md")
            if os.path.exists(path):
                skipped += 1
                continue
            if not args.dry_run:
                open(path, "w", encoding="utf-8", newline="\n").write(
                    place_note(city, comps, country_of.get(city)))
            created_c += 1

    # typed edges on the company notes, now that the targets exist
    edges_added = 0
    for canon, f in sorted(fs.facts.items()):
        path = os.path.join(COMPANIES_DIR, canon.replace(" ", "-") + ".md")
        if not os.path.exists(path):
            cands = [p for p in os.listdir(COMPANIES_DIR)
                     if p[:-3].lower() == canon]
            if not cands:
                continue
            path = os.path.join(COMPANIES_DIR, cands[0])
        edges = []
        if not args.no_people:
            edges += [("founded_by", slug(n)) for n in split_founders(f.get("founders", ""))]
        if not args.no_places:
            hq = [x.strip() for x in f.get("headquarters", "").split(",") if x.strip()]
            if hq and hq[0] in places:
                edges.append(("headquartered_in", slug(hq[0])))
        edges_added += add_edges(path, edges, args.dry_run)

    top_p = sorted(people.items(), key=lambda kv: -len(kv[1]))[:3]
    top_c = sorted(places.items(), key=lambda kv: -len(kv[1]))[:3]
    print(f"people notes  : {created_p} new ({len(people)} founders found)")
    print(f"place notes   : {created_c} new ({len(places)} cities kept)")
    print(f"already there : {skipped} (left untouched)")
    print(f"typed edges   : {edges_added} added to company notes")
    print(f"countries     : NOT promoted (stub risk; kept as place frontmatter)")
    print(f"\n  biggest hubs: "
          + ", ".join(f"{n} ({len(c)})" for n, c in top_p)
          + " | " + ", ".join(f"{c} ({len(v)})" for c, v in top_c))
    if not args.dry_run and (created_p or created_c or edges_added):
        print("\nRe-index: python run_vault_indexer.py --vault rion_memory "
              "--output data/vault_index.pt")


if __name__ == "__main__":
    main()
