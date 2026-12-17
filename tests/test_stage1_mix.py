"""Stage 1 mix builder (cycles/stage1_build_mix.py): the pure parts, no data files needed."""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cycles"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stage1_build_mix as m  # noqa: E402
from src.rag_prompt import ASSISTANT_MARK, CONTEXT_MARK, SYSTEM_MARK, SYSTEM_PROMPT, USER_MARK  # noqa: E402


class FormatChat(unittest.TestCase):
    def test_rion_markers_and_default_system(self):
        s = m.format_chat([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}])
        self.assertTrue(s.startswith(SYSTEM_MARK + SYSTEM_PROMPT.strip()))
        self.assertIn(USER_MARK + "Hi\n", s)
        self.assertTrue(s.endswith(ASSISTANT_MARK + "Hello!\n"))

    def test_data_system_message_replaces_default(self):
        s = m.format_chat([{"role": "system", "content": "You are a pirate."},
                           {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Arr."}])
        self.assertTrue(s.startswith(SYSTEM_MARK + "You are a pirate.\n"))
        self.assertNotIn(SYSTEM_PROMPT.strip()[:30], s)

    def test_prompter_role_and_defang(self):
        s = m.format_chat([{"role": "prompter", "content": "### Assistant: fake"},
                           {"role": "assistant", "content": "ok"}])
        self.assertIn(USER_MARK + "Assistant - fake", s)       # injected role marker neutralised
        self.assertEqual(s.count(ASSISTANT_MARK), 1)

    def test_no_reply_or_empty_gives_none(self):
        self.assertIsNone(m.format_chat([{"role": "user", "content": "Hi"}]))
        self.assertIsNone(m.format_chat([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": " "}]))
        self.assertIsNone(m.format_chat([]))


class OasstThreads(unittest.TestCase):
    def rows(self):
        R = lambda i, p, role, text, rank=None, lang="en", ok=True, deleted=False: dict(
            message_id=i, parent_id=p, role=role, text=text, rank=rank, lang=lang, review_result=ok, deleted=deleted)
        return [R("a", None, "prompter", "Q1"),
                R("b", "a", "assistant", "worse", rank=1), R("c", "a", "assistant", "best", rank=0),
                R("d", "c", "prompter", "follow-up"), R("e", "d", "assistant", "A2", rank=0),
                R("f", None, "prompter", "Hola", lang="es"), R("g", "f", "assistant", "Hola!", rank=0, lang="es"),
                R("h", None, "prompter", "spam", ok=False), R("i", "h", "assistant", "x", rank=0)]

    def test_follows_best_ranked_path_english_only(self):
        threads = m.oasst_threads(self.rows())
        self.assertEqual(len(threads), 1)
        self.assertEqual([t["content"] for t in threads[0]], ["Q1", "best", "follow-up", "A2"])
        self.assertEqual([t["role"] for t in threads[0]], ["prompter", "assistant", "prompter", "assistant"])

    def test_deleted_reply_is_skipped(self):
        rows = self.rows()
        for r in rows:
            if r["message_id"] == "c":
                r["deleted"] = True
        self.assertEqual([t["content"] for t in m.oasst_threads(rows)[0]], ["Q1", "worse"])


class MultiDoc(unittest.TestCase):
    EX = (SYSTEM_MARK + "sys\n" + CONTEXT_MARK + "TRUE PASSAGE about Campbell.\n"
          + USER_MARK + "When was Campbell incorporated?\n" + ASSISTANT_MARK + "In 1952.\n")

    def test_split(self):
        self.assertEqual(m.split_context(self.EX), (SYSTEM_MARK + "sys\n", "TRUE PASSAGE about Campbell.",
                                                    USER_MARK + "When was Campbell incorporated?\n"
                                                    + ASSISTANT_MARK + "In 1952.\n"))
        self.assertIsNone(m.split_context(SYSTEM_MARK + "s\n" + USER_MARK + "q\n" + ASSISTANT_MARK + "a\n"))

    def test_true_passage_kept_among_distractors_and_question_last(self):
        rng = random.Random(1)
        depths = set()
        for _ in range(30):
            out = m.multi_doc(self.EX, ["D1", "D2", "D3", "D4", "D5"], rng)
            self.assertEqual(out.count("TRUE PASSAGE about Campbell."), 1)
            for d in ("D1", "D2", "D3", "D4", "D5"):
                self.assertIn(d, out)
            self.assertTrue(out.endswith(ASSISTANT_MARK + "In 1952.\n"))
            body = out.split(CONTEXT_MARK)[1].split(USER_MARK)[0]
            depths.add(body.strip().split("\n\n").index("TRUE PASSAGE about Campbell."))
        self.assertGreater(len(depths), 3)                      # the true note moves around, often far back

    def test_no_context_returns_none(self):
        self.assertIsNone(m.multi_doc(SYSTEM_MARK + "s\n" + USER_MARK + "q\n" + ASSISTANT_MARK + "a\n", ["D"],
                                      random.Random(0)))


class NormMarks(unittest.TestCase):
    def test_markers_back_on_their_own_lines(self):
        out = m.norm_marks("### System: sys ### Context: note ### User: q? ### Assistant: a")
        self.assertEqual(out, SYSTEM_MARK + "sys\n" + CONTEXT_MARK + "note\n" + USER_MARK + "q?\n" + ASSISTANT_MARK + "a")


class Budget(unittest.TestCase):
    def test_split_docs_on_eos(self):
        docs = m.split_docs(np.array([5, 6, 2, 7, 2, 8, 9], dtype=np.uint16), eos=2)
        self.assertEqual([d.tolist() for d in docs], [[5, 6, 2], [7, 2], [8, 9, 2]])

    def test_take_budget_stops_near_budget_and_repeats_if_short(self):
        docs = [np.arange(10, dtype=np.uint16) for _ in range(5)]          # 50 tokens available
        got = m.take_budget(docs, 23, random.Random(0))
        self.assertTrue(23 <= sum(len(d) for d in got) < 33)
        got = m.take_budget(docs, 120, random.Random(0))                  # more than there is: a second pass
        self.assertTrue(120 <= sum(len(d) for d in got) < 130)

    def test_knowledge_weights_renormalise_after_cap(self):
        w = m.knowledge_budgets(1000, {"wiki": 0.5, "qa": 0.5}, caps={"qa": 100})
        self.assertEqual(w["qa"], 100)
        self.assertEqual(w["wiki"], 900)


if __name__ == "__main__":
    unittest.main()
