"""Long-term memory cards (src/memory_cards.py). Writes only to a temp vault."""
import tempfile
import unittest
from pathlib import Path

from src import memory_cards as mc


class Parsing(unittest.TestCase):
    def test_remember_phrases(self):
        self.assertTrue(mc.is_remember("Remember that my sister's birthday is March 3"))
        self.assertTrue(mc.is_remember("please remember: I live in Austin"))
        self.assertFalse(mc.is_remember("Do you remember Ford?"))
        self.assertFalse(mc.is_remember("remember"))
        self.assertFalse(mc.is_remember("Remember when we talked about Ford?"))
        self.assertFalse(mc.is_remember("remember what I said about Toyota"))
        self.assertFalse(mc.is_remember("Remember that time in Austin?"))
        self.assertFalse(mc.is_remember("remember me"))
        self.assertEqual(mc.strip_lead("Remember that I live in Austin"), "I live in Austin")

    def test_keys(self):
        self.assertEqual(mc.key_of("My sister's birthday is March 3."), "my sister's birthday is")
        self.assertEqual(mc.key_of("I live in Austin"), "i live")
        self.assertEqual(mc.key_of("I live in Denver now"), mc.key_of("I live in Austin"))
        self.assertEqual(mc.key_of("Coffee, black, two sugars, please, thanks"), "coffee black two sugars please")

    def test_render_parse_roundtrip(self):
        card = {"type": "remembered", "status": "active", "key": "i live", "since": "2026-12-10", "until": "",
                "source": "chat x", "question": "", "body": "# I live in Austin\nI live in Austin."}
        back = mc.parse(mc.render(card))
        self.assertEqual({k: back[k] for k in card}, card)


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_new_card_is_written(self):
        card, action = mc.remember(self.vault, "remember that my sister's birthday is March 3", today="2026-12-10")
        self.assertEqual(action, "new")
        self.assertEqual(mc.fact_of(card), "My sister's birthday is March 3.")
        on_disk = mc.list_cards(self.vault)
        self.assertEqual(len(on_disk), 1)
        self.assertEqual(on_disk[0]["since"], "2026-12-10")
        self.assertTrue(on_disk[0]["file"].startswith("Remembered/my-sister-s-birthday-is-"))

    def test_duplicate_is_not_written_twice(self):
        mc.remember(self.vault, "My sister's birthday is March 3")
        _card, action = mc.remember(self.vault, "remember that my sister's birthday is March 3.")
        self.assertEqual(action, "same")
        self.assertEqual(len(mc.list_cards(self.vault)), 1)

    def test_a_changed_fact_closes_the_old_one(self):
        old, _ = mc.remember(self.vault, "I live in Austin", today="2026-01-01")
        new, action = mc.remember(self.vault, "I live in Denver", today="2026-12-10")
        self.assertEqual(action, "replaced")
        cards = {c["file"]: c for c in mc.list_cards(self.vault)}
        self.assertEqual(cards[old["file"]]["status"], "superseded")
        self.assertEqual(cards[old["file"]]["until"], "2026-12-10")
        self.assertEqual(cards[new["file"]]["status"], "active")

    def test_answer_cards_are_keyed_by_question(self):
        card, _ = mc.remember(self.vault, "Ford was founded in 1903.", question="When was Ford founded?")
        self.assertTrue(card["body"].startswith("# When was Ford founded?\n"))
        self.assertEqual(mc.fact_of(card), "Ford was founded in 1903.")

    def test_answers_to_different_questions_dont_replace_each_other(self):
        mc.remember(self.vault, "Toyota City, Japan.", question="Where is Toyota headquartered?")
        _c, action = mc.remember(self.vault, "Dearborn, Michigan.", question="Where is Ford headquartered?")
        self.assertEqual(action, "new")
        self.assertEqual({c["status"] for c in mc.list_cards(self.vault)}, {"active"})
        _c, action = mc.remember(self.vault, "Dearborn, MI, USA.", question="Where is Ford headquartered?")
        self.assertEqual(action, "replaced")

    def test_forget_is_a_soft_delete(self):
        card, _ = mc.remember(self.vault, "I live in Austin")
        mc.forget(self.vault, card["file"], today="2026-12-11")
        [c] = mc.list_cards(self.vault)
        self.assertEqual((c["status"], c["until"]), ("forgotten", "2026-12-11"))
        for bad in ("../secrets.md", "Remembered/../../x.md", "03-Knowledge/Ford.md", "Remembered/missing.md"):
            with self.assertRaises(ValueError):
                mc.forget(self.vault, bad)

    def test_empty_is_refused(self):
        with self.assertRaises(ValueError):
            mc.remember(self.vault, "remember that ")

    def test_sync_plan(self):
        a, _ = mc.remember(self.vault, "I live in Austin")
        b, _ = mc.remember(self.vault, "My cat is called Miso")
        meta = [{"file": "03-Knowledge\\Ford.md", "status": ""},
                {"file": a["file"], "status": "active"},
                {"file": "Remembered/deleted-abc123.md", "status": "active"}]
        mc.forget(self.vault, a["file"])
        add, changes, remove = mc.sync_plan(self.vault, meta)
        self.assertEqual([x["file"] for x in add], [b["file"]])
        self.assertEqual(changes, {a["file"]: "forgotten"})
        self.assertEqual(remove, {"Remembered/deleted-abc123.md"})


if __name__ == "__main__":
    unittest.main()


class PastFacts(unittest.TestCase):
    """Gem #27: a replaced card comes back, labelled, when the question asks about the past."""

    def test_asks_past(self):
        for q in ("Where did I use to live?", "What was my old address?", "Where did I work in 2024?",
                  "What did I drive before?"):
            self.assertTrue(mc.asks_past(q, today="2026-12-11"), q)
        for q in ("Where do I live?", "What is my sister's birthday?", "What are my plans for 2027?",
                  "What did I say about 2026?"):
            self.assertFalse(mc.asks_past(q, today="2026-12-11"), q)

    def test_past_label(self):
        self.assertEqual(mc.past_label({"since": "2025-03-01", "until": "2026-12-10"}),
                         "[No longer true: remembered 2025-03-01, replaced 2026-12-10] ")
        self.assertEqual(mc.past_label({}), "[No longer true] ")

    def test_retriever_shows_replaced_cards_only_for_past_questions(self):
        import contextlib
        import io
        import numpy as np
        import torch
        with contextlib.redirect_stdout(io.StringIO()):
            from backend.run_rag import VaultRetriever

        class Enc:
            def encode(self, texts, convert_to_numpy=True):
                return np.array([[1.0, 0.0]] * len(texts), dtype="float32")

        r = VaultRetriever.__new__(VaultRetriever)
        r.metadata = [
            {"file": "Remembered/a.md", "text": "I live in Austin.", "type": "remembered", "status": "superseded",
             "since": "2025-03-01", "until": "2026-12-10", "key": "i live"},
            {"file": "Remembered/b.md", "text": "I live in Denver.", "type": "remembered", "status": "active",
             "key": "i live"},
            {"file": "Remembered/c.md", "text": "I live in Reno.", "type": "remembered", "status": "forgotten",
             "key": "i live"},
            {"file": "Remembered/d.md", "text": "I drive a Mazda.", "type": "remembered", "status": "active",
             "key": "i drive"},
        ]
        r.embeddings = torch.nn.functional.normalize(
            torch.tensor([[1.0, 0.0], [0.9, 0.4], [1.0, 0.05], [0.5, 0.9]]), dim=1)
        r.device, r.exclude_types, r.encoder = torch.device("cpu"), set(), Enc()
        now = r.search("Where do I live?", k=4)
        self.assertEqual([f for _t, f, _s in now], ["Remembered/b.md", "Remembered/d.md"])
        past = r.search("Where did I use to live?", k=4)
        # the old card comes back, the card that replaced it steps aside, an unrelated active card stays,
        # and a forgotten card never shows
        self.assertEqual([f for _t, f, _s in past], ["Remembered/a.md", "Remembered/d.md"])
        self.assertTrue(past[0][0].startswith("[No longer true: remembered 2025-03-01, replaced 2026-12-10] I live in Austin"))
