"""Hot/Warm conversation memory (src/memory.py)."""
import unittest

from src.memory import ConversationMemory, is_followup


class ConversationMemoryTest(unittest.TestCase):
    def test_hot_keeps_the_last_turns(self):
        m = ConversationMemory(hot_max=2)
        for i in range(3):
            m.add_turn(f"q{i}", f"a{i}")
        self.assertEqual(m.hot, [("q1", "a1"), ("q2", "a2")])

    def test_smalltalk_and_empty_answers_are_skipped(self):
        m = ConversationMemory()
        m.add_turn("hi", "hello", route="smalltalk")
        m.add_turn("q", "  ")
        self.assertEqual(m.hot, [])

    def test_demote_moves_topics_to_warm(self):
        m = ConversationMemory()
        m.add_turn("When was Ford founded?", "1903")
        m.demote(["Ford", "Ford", ""])
        self.assertEqual(m.hot, [])
        self.assertEqual(m.warm, ["Ford"])
        self.assertIn("Ford", m.warm_note())

    def test_clear(self):
        m = ConversationMemory()
        m.demote(["Ford"])
        m.clear()
        self.assertIsNone(m.warm_note())


class FollowupTest(unittest.TestCase):
    def test_anaphora_is_a_followup(self):
        self.assertTrue(is_followup("When was it founded?"))
        self.assertTrue(is_followup("What about Toyota?"))

    def test_a_new_question_is_not(self):
        self.assertFalse(is_followup("When was Toyota founded?"))


if __name__ == "__main__":
    unittest.main()
