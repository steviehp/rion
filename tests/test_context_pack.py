"""Sentence-level context packing (src/context_pack.py)."""
import unittest

from src import context_pack as cp


def words(t: str) -> int:              # stand-in tokenizer: about 1 token per word
    return len(t.split())


FORD0 = ("# Ford Motor Company ## Overview\nFord Motor Company is a Automotive company headquartered in "
         "Dearborn, Michigan, USA. An American automaker that pioneered assembly-line production. ## Facts\n"
         "- Name: Ford Motor Company\n- Industry: Automotive\n- Founded: 1903\n- Founders: Henry Ford\n"
         "- Headquarters: Dearborn, Michigan, USA ## Notes\nFord Motor Company was founded in 1903 by Henry "
         "Ford, and is headquartered in Dearborn, Michigan, USA. It is best\nknown for the Model T, Mustang, and F-150.")
FORD1 = ("## Notes\nFord Motor Company was founded in 1903 by Henry Ford, and is headquartered in Dearborn, "
         "Michigan, USA. It is best\nknown for the Model T, Mustang, and F-150.\n\n## Models\n"
         + "\n".join(f"- Ford-Model-{i}" for i in range(30)))
TOYOTA = ("# Toyota ## Overview\nToyota is a Japanese automaker headquartered in Toyota City. ## Facts\n"
          "- Founded: 1937\n- Founders: Kiichiro Toyoda")
RESULTS = [(FORD0, "companies/Ford-Motor-Company.md", 0.9), (FORD1, "companies/Ford-Motor-Company.md", 0.8),
           (TOYOTA, "companies/Toyota.md", 0.7)]


class SplitUnits(unittest.TestCase):
    def test_sentences_items_and_headings(self):
        us = cp.split_units(FORD0, "f", 0)
        texts = [u.text for u in us]
        self.assertIn("- Founded: 1903", texts)
        self.assertFalse(any(t.startswith("#") or "Overview" == t for t in texts))
        self.assertTrue(us[0].opener and not us[0].item)
        # the mid-sentence line break is joined, not split
        self.assertIn("It is best known for the Model T, Mustang, and F-150.", texts)

    def test_abbreviations_dont_split(self):
        us = cp.split_units("Apple Inc. was founded in 1976. It is in Cupertino.", "a", 0)
        self.assertEqual([u.text for u in us], ["Apple Inc. was founded in 1976.", "It is in Cupertino."])

    def test_opener_only_when_chunk_starts_the_note(self):
        self.assertFalse(any(u.opener for u in cp.split_units(FORD1, "f", 1)))


class Pack(unittest.TestCase):
    def test_answer_survives_a_small_budget(self):
        out = cp.pack("When was Ford founded?", RESULTS, 40, words, entities=["Ford Motor Company"])
        self.assertIn("1903", out)
        self.assertLessEqual(words(out), 40)

    def test_overlap_is_deduplicated(self):
        out = cp.pack("When was Ford founded?", RESULTS, 400, words)
        self.assertEqual(out.count("was founded in 1903 by Henry Ford"), 1)

    def test_irrelevant_list_is_dropped_before_facts(self):
        out = cp.pack("When was Ford founded?", RESULTS, 60, words)
        self.assertNotIn("Ford-Model-29", out)

    def test_both_entities_get_room(self):
        out = cp.pack("Which was founded first, Ford or Toyota?", RESULTS, 60, words,
                      entities=["Ford Motor Company", "Toyota"])
        self.assertIn("1903", out)
        self.assertIn("1937", out)

    def test_the_named_note_beats_a_lookalike_line(self):
        # Cycle 100 B: "Where is Boeing headquartered?" answered Hawthorne (SpaceX's HQ, the higher-ranked chunk)
        spacex = ("# SpaceX ## Facts\n- Headquarters: Hawthorne, California, USA\n- Founded: 2002 by Elon Musk", "SpaceX.md", 0.9)
        boeing = ("## Facts\n- Industry: Aerospace\n- Headquarters: Arlington, Virginia, USA", "Boeing.md", 0.8)
        out = cp.pack("Where is Boeing headquartered?", [spacex, boeing], 12, words)
        self.assertIn("Arlington", out)
        self.assertNotIn("Hawthorne", out)

    def test_focus_leaves_out_unnamed_notes(self):
        q = "When was Toyota founded?"
        self.assertIn("# Ford", cp.pack(q, RESULTS, 400, words))
        self.assertNotIn("# Ford", cp.pack(q, RESULTS, 400, words, focus=True))
        # a question that names no retrieved note keeps them all
        self.assertIn("# Toyota", cp.pack("Who makes the Corolla?", RESULTS, 400, words, focus=True))

    def test_stemming_meets_the_notes_wording(self):
        self.assertEqual(cp.terms("headquartered headquarters"), ["headquart", "headquart"])
        self.assertEqual(set(cp.terms("founded founder founders")), {"found"})

    def test_titles_and_original_order(self):
        out = cp.pack("Tell me about Ford", RESULTS[:1], 400, words)
        self.assertTrue(out.startswith("# Ford Motor Company\n"))
        self.assertLess(out.index("headquartered"), out.index("Founded: 1903"))

    def test_title_falls_back_to_file_name(self):
        out = cp.pack("models", [(FORD1, "x/Ford-Motor-Company.md", 1.0)], 400, words)
        self.assertTrue(out.startswith("# Ford Motor Company\n"))

    def test_ordering(self):
        q = "When was Toyota founded?"
        first = cp.pack(q, RESULTS, 400, words, order="best_first")
        last = cp.pack(q, RESULTS, 400, words, order="best_last")
        self.assertTrue(first.startswith("# Toyota"))
        self.assertTrue(last.rstrip().split("\n\n")[-1].startswith("# Toyota"))

    def test_tiny_budget_still_returns_something(self):
        out = cp.pack("Ford", [("# Ford\n" + "word " * 200 + ".", "f.md", 1.0)], 10, words)
        self.assertTrue(out.startswith("# Ford"))
        self.assertLessEqual(words(out), 12)

    def test_empty(self):
        self.assertEqual(cp.pack("q", [], 100, words), "")
        self.assertEqual(cp.pack("q", RESULTS, 0, words), "")


if __name__ == "__main__":
    unittest.main()
