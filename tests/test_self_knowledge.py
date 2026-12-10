"""Rion answering questions about itself (src/self_knowledge.py, Mouth step 1b)."""
import unittest

from src import mouth, self_knowledge as sk

SELF = ["what are you?", "who are you", "what can you do?", "who made you?", "what version are you?",
        "can you search the web?", "tell me about yourself", "are you chatgpt?", "what model are you?",
        "hey rion, what are you?", "how big are you", "what is rion", "can you read pdfs?", "how do you work?",
        "who are you really", "what are you running on?"]
NOT_SELF = ["can you search the web for lego", "can you tell me about lego", "who founded ikea",
            "tell me about porsche", "what are tariffs", "how are you?", "what are you doing about ford",
            "are you sure?", "what are you up to"]


class SelfKnowledge(unittest.TestCase):
    def test_self_questions_are_caught(self):
        for q in SELF:
            self.assertTrue(sk.is_about_me(q), q)
            t = mouth.parse(q)
            self.assertEqual((t["route"], t.get("about_me")), ("rag", True), q)

    def test_other_questions_are_not(self):
        for q in NOT_SELF:
            self.assertFalse(sk.is_about_me(q), q)
            self.assertFalse(mouth.parse(q).get("about_me"), q)

    def test_block_has_live_facts(self):
        ctx = sk.context("checkpoints/rion-500m-rag-mt2/best.pt", 512_000_000, web=True, speech=True)
        self.assertTrue(ctx.startswith("# About Rion"))
        self.assertIn(f"version {sk.version()}", ctx)
        self.assertIn("512 million parameter language model (rion-500m-rag-mt2)", ctx)
        self.assertIn("speech into text", ctx)
        self.assertIn("Web search is turned off", sk.context(web=False))

    def test_exact_facts_are_direct(self):
        kw = dict(ckpt="checkpoints/rion-500m-rag-mt2/best.pt", n_params=512_000_000, web=True, speech=True)
        self.assertIn(sk.version(), sk.direct("what version are you?", **kw))
        self.assertIn("512 million", sk.direct("how big are you", **kw))
        self.assertIn("Steve", sk.direct("who made you?", **kw))
        self.assertTrue(sk.direct("are you chatgpt?", **kw).startswith("No."))
        self.assertTrue(sk.direct("can you search the web?", **kw).startswith("Yes."))
        self.assertTrue(sk.direct("can you search the web?", **dict(kw, web=False)).startswith("Not right now"))
        for q in ("what are you?", "tell me about yourself", "who are you"):
            self.assertIsNone(sk.direct(q, **kw), q)          # open-ended: the model answers

    def test_training_pairs(self):
        pairs = sk.qa_pairs(n_params=4_000_000_000)
        self.assertIn(("How big are you?", "I run on a 4.0 billion parameter language model."), pairs)


if __name__ == "__main__":
    unittest.main()
