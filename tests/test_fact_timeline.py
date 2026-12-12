"""Facts that change over time (gem #27): dated frontmatter values in src/fact_lookup.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fact_lookup import FactStore, _timeline, _when, pick  # noqa: E402

ACME = """---
type: company
industry: Automotive
founded: 1950
founders: Anna Rossi
headquarters: Modena, Italy (1950-1968); Maranello, Italy (1968-)
ceo: Anna Rossi (1950-1980); Luca Bianchi (1980-1999); Marta Verdi (2001-present)
parent: Grande Auto (since 1999)
known_for: the Rocket coupe (1975)
---

# Acme Motors

A sports car maker.
"""

BETA = """---
type: company
industry: Software
founded: 1990
founders: Bo Berg
headquarters: Oslo, Norway
---

# Beta Systems
"""


def store(tmp_path, acme=ACME):
    d = tmp_path / "companies"
    d.mkdir()
    (d / "Acme-Motors.md").write_text(acme)
    (d / "Beta-Systems.md").write_text(BETA)
    return FactStore(companies_dir=str(d), products_dir=str(tmp_path / "none"),
                     use_known_for=False, short_names=False)


def test_timeline_parsing():
    assert _timeline("A (2006-2014); B (2020-)") == [("A", 2006, 2014), ("B", 2020, None)]
    assert _timeline("B (2020-present); A (2006–2014)") == [("A", 2006, 2014), ("B", 2020, None)]
    assert _timeline("X (since 1999)") == [("X", 1999, None)]
    # an ordinary value with a year in brackets is not a history
    assert _timeline("the Rocket coupe (1975)") is None
    assert _timeline("Dearborn, Michigan, USA") is None
    # one undated segment makes the whole value plain
    assert _timeline("A (2006-2014); B") is None
    assert _timeline("A (2014-2006)") is None


def test_when_and_pick():
    tl = [("A", 2006, 2014), ("B", 2014, 2017), ("C", 2020, None)]
    assert pick(tl, ("now", None)) == ("C", 2020, None)
    assert pick(tl, ("year", 2010)) == ("A", 2006, 2014)
    assert pick(tl, ("year", 2014)) is None          # handover year: two answers, abstain
    assert pick(tl, ("year", 2018)) is None          # a gap
    assert pick(tl, ("year", 2000)) is None          # before anything we know
    assert pick(tl, ("first", None)) == ("A", 2006, 2014)
    assert pick(tl, ("prev", None)) == ("B", 2014, 2017)
    assert _when("Who was the CEO in 2015?", "ceo") == ("year", 2015)
    assert _when("Who was CEO before 2015?", "ceo") == ("year", 2014)
    assert _when("Who was the first CEO?", "ceo") == ("first", None)
    assert _when("Who was the previous CEO?", "ceo") == ("prev", None)
    assert _when("Who is the CEO?", "ceo") == ("now", None)
    # founding facts never change: time words don't matter
    assert _when("Was it founded before 1960?", "founded") == ("now", None)


def test_current_and_past_answers(tmp_path):
    fs = store(tmp_path)
    a = fs.answer("Who is the CEO of Acme Motors?")
    assert a["answer"] == "Acme Motors's CEO is Marta Verdi (since 2001)." and a["until"] is None
    assert fs.answer("Who was the CEO of Acme Motors in 1990?")["answer"] == \
        "In 1990, Acme Motors's CEO was Luca Bianchi (1980–1999)."
    assert fs.answer("Who was the first CEO of Acme Motors?")["answer"].startswith("Acme Motors's first CEO was Anna Rossi")
    assert "Luca Bianchi" in fs.answer("Who was the previous CEO of Acme Motors?")["answer"]
    assert fs.answer("Where is Acme Motors headquartered?")["answer"] == \
        "Acme Motors is headquartered in Maranello, Italy (since 1968)."
    assert "Modena" in fs.answer("Where was Acme Motors headquartered in 1960?")["answer"]
    assert fs.answer("Who owns Acme Motors?")["answer"] == "Acme Motors is owned by Grande Auto (since 1999)."
    # a plain value is kept whole, and founding facts are untouched
    assert fs.answer("What is Acme Motors known for?")["answer"] == "Acme Motors is known for the Rocket coupe (1975)."
    assert fs.answer("When was Acme Motors founded?")["answer"] == "Acme Motors was founded in 1950."


def test_abstains_when_time_is_unknown(tmp_path):
    fs = store(tmp_path)
    assert fs.answer("Who was the CEO of Acme Motors in 2000?") is None      # gap 1999-2001
    assert fs.answer("Who was the CEO of Acme Motors in 1980?") is None      # handover year
    assert fs.answer("Who owned Acme Motors in 1990?") is None               # before the first owner we know
    # Beta has only today's HQ: a question about the past must not get it as history
    assert fs.answer("Where was Beta Systems headquartered in 1995?") is None
    assert fs.answer("Where is Beta Systems headquartered?")["answer"] == "Beta Systems is headquartered in Oslo, Norway."
    assert fs.answer("Who is the CEO of Beta Systems?") is None              # no ceo field at all


def test_years_inside_names_are_not_dates(tmp_path):
    fs = store(tmp_path, ACME.replace("A sports car maker.", "A sports car maker.\n\n- [[Acme-Rocket-2023]]"))
    a = fs.answer("Where is the maker of the Acme Rocket 2023 headquartered?")
    assert a and "Maranello" in a["answer"]


def test_bracketed_heading_names_and_longest_match(tmp_path):
    """Gem #30: '# Alphabet (Google)' answers to each name; 'Google' inside 'Google DeepMind' is not Alphabet."""
    d = tmp_path / "companies"
    d.mkdir()
    (d / "Alphabet-Google.md").write_text("---\ntype: company\nfounded: 1998\nfounders: Larry Page\n"
                                          "headquarters: Mountain View\n---\n\n# Alphabet (Google)\n")
    (d / "Google-DeepMind.md").write_text("---\ntype: company\nfounded: 2010\nfounders: Demis Hassabis\n"
                                          "headquarters: London\n---\n\n# Google DeepMind\n")
    fs = FactStore(companies_dir=str(d), products_dir=str(tmp_path / "none"), use_known_for=False, short_names=False)
    assert fs.answer("Who founded Google?")["entities"] == ["alphabet-google"]
    assert fs.answer("When was Alphabet founded?")["answer"] == "Alphabet (Google) was founded in 1998."
    assert fs.answer("Who founded Google DeepMind?")["entities"] == ["google-deepmind"]
    assert fs.entities_in("Is Google DeepMind part of Alphabet?") == ["google-deepmind", "alphabet-google"]
