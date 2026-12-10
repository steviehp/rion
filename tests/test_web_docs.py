"""Documents and Research helpers (src/web_docs.py)."""
import tempfile
import unittest
from pathlib import Path

from src import web_docs as wd


def same(f):
    return f


class TopicsTest(unittest.TestCase):
    def test_question_order(self):
        self.assertEqual(wd.topics_in("Compare Mercedes and Ford", ["Ford Motor Company", "Mercedes-Benz"], [], same),
                         ["Mercedes-Benz", "Ford Motor Company"])

    def test_notes_named_in_the_question_are_added(self):
        notes = [{"file": "Transformers"}, {"file": "Unrelated"}]
        self.assertEqual(wd.topics_in("Explain transformers", [], notes, same), ["Transformers"])

    def test_display_entity(self):
        self.assertEqual(wd.display_entity("land-rover"), "Land Rover")
        self.assertEqual(wd.display_entity("Mercedes-Benz"), "Mercedes-Benz")


class NotesTest(unittest.TestCase):
    def test_memory_cards_are_listed_by_heading(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "Remembered").mkdir()
            Path(d, "Remembered", "where-is-cc3694.md").write_text("---\ntype: remembered\n---\n# Where is Toyota?\nToyota City.")
            Path(d, "Ford-Motor-Company.md").write_text("# Ford\n")
            titles = {n["file"]: n["title"] for n in wd.list_notes(Path(d))}
        self.assertEqual(titles["Remembered/where-is-cc3694.md"], "Where is Toyota?")
        self.assertEqual(titles["Ford-Motor-Company.md"], "Ford Motor Company")    # other notes: by file name


class SkillsTest(unittest.TestCase):
    def test_parses_frontmatter_and_skips_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "README.md").write_text("---\nname: x\n---\nignored")
            Path(d, "about.md").write_text("---\nname: about\ndescription: Tell me about it\n---\nTell me about {input}.")
            Path(d, "broken.md").write_text("no frontmatter")
            Path(d, "odd.md").write_text("---\nname: odd\naction: rm-rf\n---\nx {input}")
            skills = {s["name"]: s for s in wd.list_skills(Path(d))}
        self.assertEqual(sorted(skills), ["about", "odd"])
        self.assertEqual(skills["about"]["template"], "Tell me about {input}.")
        self.assertEqual(skills["odd"]["action"], "prompt")      # unknown actions fall back safely

    def test_repo_skills_parse(self):
        names = {s["name"] for s in wd.list_skills(Path(__file__).resolve().parent.parent / "skills")}
        self.assertTrue({"about", "compare", "research"} <= names)


if __name__ == "__main__":
    unittest.main()
