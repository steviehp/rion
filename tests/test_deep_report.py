"""Long research reports (src/deep_report.py): outline, article parsing, evidence, filters, the page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import deep_report as dr  # noqa: E402

ARTICLE = {"title": "Acme Motors", "url": "https://en.wikipedia.org/wiki/Acme_Motors", "text": """\
(; Italian: [ˈakme]) is an Italian sports car maker headquartered in Modena, Italy. Founded in 1950 by Anna Rossi, the company builds fast road cars.
It is best known for the Rocket, a mid-engined coupe sold since 1975.

== History ==
In 1950 Anna Rossi opened a small workshop in Modena to build racing cars for local drivers.
The company grew quickly during the 1960s and moved into a larger factory in 1968.
In 1999 Acme Motors was bought by a larger carmaker and kept its own brand.

== Controversies ==
In 2015 Acme Motors recalled 900 cars because of a fuel leak in the engine bay.

== References ==
Rossi, Anna, "My Workshop", Car Magazine (Oct/Nov 2000): 94.
"""}


def test_outline_depth_and_kinds():
    secs = dr.outline([("Acme Motors", "company"), ("Batteries", "topic")], 1)
    assert [s["group"] for s in secs] == ["Acme Motors"] * 4 + ["Batteries"] * 4
    assert secs[0]["title"] == "Overview" and "What is Acme Motors?" in secs[0]["qs"]
    assert secs[4]["title"] == "Overview" and secs[5]["title"] == "Origins and history"
    assert len(dr.outline([("X", "company")], 4)) == len(dr.COMPANY_ASPECTS)


def test_subject_of_strips_filler():
    assert dr.subject_of("Tell me about solid-state batteries") == "solid-state batteries"
    assert dr.subject_of("Research quantum computing please") == "quantum computing"


def test_split_article_restores_the_name_and_drops_references():
    parts = dr.split_article(ARTICLE["text"], ARTICLE["title"])
    heads = [h for h, _ in parts]
    assert heads == ["", "History", "Controversies"]
    assert parts[0][1].startswith("Acme Motors is an Italian sports car maker")


def test_glance_and_timeline():
    rows = dict(dr.glance(ARTICLE))
    assert rows["In one line"].startswith("Acme Motors is an Italian")
    assert rows["Founded"] == "1950" and rows["Founder"] == "Anna Rossi"
    assert rows["Headquarters"].startswith("Modena")
    years = [y for y, _ in dr.timeline(ARTICLE)]
    assert years == sorted(years) and 1950 in years and 2015 in years and 2000 not in years   # no citation line


def test_evidence_prefers_the_aspects_own_section():
    sec = dr.outline([("Acme Motors", "company")], 4)[6]
    assert sec["title"] == "Challenges and controversies"
    ev = dr.evidence(sec, sec["qs"][0], ARTICLE, [{"title": "News site", "url": "https://x.com/a", "content": "Acme won an award."}])
    assert ev.splitlines()[0].startswith("In 2015 Acme Motors recalled")
    assert "Acme won an award." in ev and "News site" not in ev        # snippets go in without site names


def test_keep_supported_filters():
    seen = []
    ctx = "Acme Motors was founded in 1950 by Anna Rossi in Modena."
    kept = dr.keep_supported("Acme Motors was founded in 1950 by Anna Rossi. It was founded in 1951. "
                             "I don't know who runs it. Modena, Italy. Read the latest Acme news ...", ctx, seen)
    assert kept == ["Acme Motors was founded in 1950 by Anna Rossi."]
    # a near-repeat later in the report is dropped
    assert dr.keep_supported("Acme Motors was founded by Anna Rossi in 1950.", ctx, seen) == []
    assert dr.keep_supported("Its products: - cars - shoes - hats and more things.", ctx, []) == []


def test_build_long_report():
    secs = dr.outline([("Acme Motors", "company")], 1)
    for s in secs:
        s["text"], s["sources"], s["quotes"] = "", [], dr.quotes(s, ARTICLE)
    secs[0]["text"] = "Acme Motors makes sports cars."
    secs[0]["sources"] = [{"file": "03-Knowledge/companies/Acme.md"}, {"url": ARTICLE["url"], "title": "Acme Motors (Wikipedia)"}]
    web = {"Acme Motors": [{"title": "Acme news", "url": "https://news.example/acme", "content": "Acme opened a museum."}]}
    md, srcs = dr.build_long_report("Tell me about Acme Motors", secs, "- Acme Motors makes sports cars.",
                                    {"citations": "numbers"}, lambda f: "Acme", "Dec 10, 2026", {"Acme Motors": ARTICLE}, web)
    for part in ("## Key findings", "## Contents", "| At a glance | |", "## Overview", "**From the sources**",
                 "## Timeline", "## Sources", "## Collected findings", "Acme opened a museum."):
        assert part in md, part
    assert "Acme Motors makes sports cars. [1](note:03-Knowledge/companies/Acme.md)[\\[2\\]](https://en.wikipedia" in md
    assert "Rion had nothing it could stand behind here" in md          # empty parts say so
    assert [s["n"] for s in srcs] == [1, 2] and srcs[1]["url"] == ARTICLE["url"]
    assert "SOURCES_PLACEHOLDER" not in md and "2 sources" in md


def test_keep_supported_drift_guards():
    ctx = ("Henry Ford was 39 years old when he founded the Ford Motor Company in 1903. Henry Ford purchased the "
           "Lincoln Motor Company in 1922, in order to compete for the luxury segment.")
    keep = lambda a: dr.keep_supported(a, ctx, [], topic="Ford Motor Company", founded="1903")  # noqa: E731
    assert keep("Ford Motor Company is 39 years old.") == []                      # too thin
    assert keep("Ford Motor Company was founded in 1922 by Henry Ford.") == []    # contradicts the article
    assert keep("He purchased the Lincoln Motor Company in 1922.") == []          # opens with a pronoun
    assert keep("Some of its problems include: 1. Henry Ford purchased Lincoln in 1922.") == []   # a list
    assert keep("Ford Motor Company built rockets on Mars for the Lincoln moon program.") == []  # not in context
    assert keep("Henry Ford purchased the Lincoln Motor Company in 1922 to compete for the luxury segment. "
                "A. B. C. D. E. F. G. H.") == ["Henry Ford purchased the Lincoln Motor Company in 1922 to compete for the luxury segment."]


def test_framed_and_quotes_dedupe():
    assert dr.framed("What is solid-state batteries used for?", "pacemakers, RFIDs, wearables") == \
        "Uses of solid-state batteries include pacemakers, RFIDs, wearables."
    assert dr.framed("What is X used for?", "X is used for cars.") == "X is used for cars."   # already a sentence
    secs = dr.outline([("Acme Motors", "company")], 1)
    on_page = {"Acme Motors is an Italian sports car maker headquartered in Modena, Italy."}
    first = dr.quotes(secs[0], ARTICLE, skip=on_page)
    assert first and not any(q.startswith("Acme Motors is an Italian") for q in first)
    again = dr.quotes(secs[0], ARTICLE, skip=on_page)
    assert not set(first) & set(again)                                   # quoted once per page
