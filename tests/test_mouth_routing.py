"""Router (src/mouth.py): requests phrased as commands, and greetings with a real question after them,
must reach retrieval (and so the vault-then-web lookup), not open chat. No vault vocabulary here,
so names Rion has never seen ("lego") are what's tested."""
import unittest

from src import mouth

RAG = ["tell me about porsche", "tell me about lego", "Explain photosynthesis", "please describe the eiffel tower",
       "what about tesla", "hey who founded ikea", "thanks, tell me about bmw", "ok thanks, when was lego founded",
       "i wonder when lego was founded", "could you summarize the history of nintendo",
       "how are tariffs affecting nvidia?", "great, now tell me about lego", "ok so explain transformers"]
SMALLTALK = ["hi", "hey rion", "thanks so much", "ok cool", "good morning rion", "thank you!", "lol", "nice one",
             "yes please", "bye", "Hi, how are you?", "hey whats up", "how is it going?", "Thanks, that was helpful!",
             "got it, makes sense", "perfect, thanks!", "that helps"]


class Routing(unittest.TestCase):
    def test_requests_reach_retrieval(self):
        for q in RAG:
            self.assertEqual(mouth.parse(q)["route"], "rag", q)

    def test_greetings_stay_smalltalk(self):
        for q in SMALLTALK:
            self.assertEqual(mouth.parse(q)["route"], "smalltalk", q)

    def test_other_routes_unchanged(self):
        self.assertEqual(mouth.parse("what is 17 * 23")["route"], "calc")
        self.assertEqual(mouth.parse("search the web for lego")["route"], "web")
        self.assertEqual(mouth.parse("hey look up the latest spacex launch")["route"], "web")


if __name__ == "__main__":
    unittest.main()
