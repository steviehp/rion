"""Idle-time dream cards (gem #20): src/dreams.py on a small made-up vault."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import dreams  # noqa: E402
from src.fact_lookup import FactStore  # noqa: E402


def company(name, industry, founded, hq, founders):
    return (f"---\ntype: company\nindustry: {industry}\nfounded: {founded}\nfounders: {founders}\n"
            f"headquarters: {hq}\n---\n\n# {name}\n\nA company.\n")


COMPANIES = {
    "Alpha-Motors": company("Alpha Motors", "Automotive", 1910, "Detroit, Michigan, USA", "Ann Lee"),
    "Beta-Cars": company("Beta Cars", "Automotive (luxury)", 1950, "Munich, Germany", "Bo Berg"),
    "Gamma-Auto": company("Gamma Auto", "Automotive", 1990, "Stuttgart, Germany", "Cy Dunn and Ann Lee"),
    "Delta-AI": company("Delta AI", "Artificial intelligence", 2020, "Toronto, Canada & Berlin, Germany", "Di Fox"),
    "Echo-Bank": company("Echo Bank", "Banking & finance", 1880, "Lansing, Michigan", "Ed Gray"),
    "Foxtrot-Trucks": company("Foxtrot Trucks", "Automotive (trucks)", 1935, "Flint, Michigan, USA", "Fay Hall"),
}


def make_vault():
    d = Path(tempfile.mkdtemp())
    for stem, text in COMPANIES.items():
        p = d / "03-Knowledge/companies" / f"{stem}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (d / "02-Projects").mkdir()
    (d / "02-Projects/Plan.md").write_text("# Plan\n\nBeta Cars was founded in 1949 by a tinkerer.\n")
    return d


def run(vault, **kw):
    return dreams.dream(str(vault), today="2026-12-11", report=str(vault / "report.md"),
                        state=str(vault / "state.json"), **kw)


def card(vault, slug):
    return dreams.body_of((vault / "Dreams" / f"{slug}.md").read_text())


def test_rankings_places_and_founders():
    v = make_vault()
    res = run(v)
    assert res["cards"] == len(list((v / "Dreams").glob("*.md")))
    cars = card(v, "car-makers-oldest-first")
    assert "the oldest in your notes is Alpha Motors, founded in 1910; the newest is Gamma Auto" in cars
    germany = card(v, "headquartered-in-germany")
    assert "Beta Cars (Munich)" in germany and "Delta AI (Berlin)" in germany   # a second location counts
    assert "Echo Bank (Lansing)" in card(v, "headquartered-in-michigan")       # state without ", USA"
    assert "Ann Lee founded or co-founded 2 companies" in card(v, "people-who-founded-several-companies")


def test_small_groups_get_no_card():
    v = make_vault()
    run(v)
    assert not (v / "Dreams/ai-companies-oldest-first.md").exists()            # one AI company
    assert not (v / "Dreams/headquartered-in-canada.md").exists()


def test_rewrites_only_on_change_and_removes_stale_cards():
    v = make_vault()
    run(v)
    again = run(v)
    assert again["written"] == [] and again["unchanged"] == again["cards"]
    (v / "03-Knowledge/companies/Gamma-Auto.md").unlink()
    third = run(v, store=FactStore(str(v / "03-Knowledge/companies")))
    assert "car-makers-oldest-first.md" in third["written"]                    # newest is now Beta Cars
    assert "Gamma Auto" not in card(v, "car-makers-oldest-first")
    assert "headquartered-in-germany.md" in third["removed"]                     # down to two companies
    assert "people-who-founded-several-companies.md" in third["removed"]


def test_mismatch_report():
    v = make_vault()
    res = run(v)
    assert res["mismatches"] == 1
    rep = (v / "report.md").read_text()
    assert "Plan.md: says Beta Cars was founded in 1949; Beta-Cars.md says 1950." in rep
    assert json.loads((v / "state.json").read_text())["mismatches"] == 1


def test_mismatch_skips_years_that_belong_to_another_company():
    v = make_vault()
    (v / "02-Projects/Mixup.md").write_text(
        "# Mixups\n\nThe model said Alpha Motors is in Munich (Beta Cars) or was founded in 1950 (Beta Cars).\n"
        "Then Gamma Auto, unlike Echo Bank, was founded in 1880.\n")
    run(v)
    rep = (v / "report.md").read_text()
    assert "Mixup.md" not in rep
    assert "Plan.md: says Beta Cars was founded in 1949" in rep


def test_sync_plan_adds_new_and_replaces_changed_cards():
    v = make_vault()
    run(v)
    add, stale = dreams.sync_plan(str(v), [])
    assert {a["file"] for a in add} == {f"Dreams/{p.name}" for p in (v / "Dreams").glob("*.md")}
    meta = [{"file": a["file"], "text": a["text"]} for a in add]
    meta[0]["text"] = "old text"
    meta.append({"file": "Dreams/gone.md", "text": "x"})
    add2, stale2 = dreams.sync_plan(str(v), meta)
    assert stale2 == {meta[0]["file"], "Dreams/gone.md"}
    assert [a["file"] for a in add2] == [meta[0]["file"]]


def test_only_many_note_questions_use_dream_cards():
    for q in ["Which car company is the oldest?", "What companies are based in Japan?", "List the AI labs",
              "Who founded more than one company?", "How many companies are in Germany?"]:
        assert dreams.asks_many(q), q
    for q in ["Who founded the maker of the PCs?", "When was BMW founded?", "What is SFT?"]:
        assert not dreams.asks_many(q), q


def test_fact_table_hands_group_rankings_to_search():
    v = make_vault()
    (v / "03-Knowledge/companies/Beta-Cars.md").write_text(
        COMPANIES["Beta-Cars"] + "\nBuilds a [[Car]].\n")                       # "car" becomes a Beta alias
    fs = FactStore(str(v / "03-Knowledge/companies"))
    assert fs.entities_in("Which car company is the oldest?") == ["beta-cars"]
    assert fs.answer("Which car company is the oldest?") is None
    assert fs.answer("When was Beta Cars founded?")["answer"] == "Beta Cars was founded in 1950."
    assert "Alpha Motors" in fs.answer("Which is older, Alpha Motors or Beta Cars?")["answer"]
