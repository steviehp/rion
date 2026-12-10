"""Vault-then-web decision (src/lookup_gate.py) and the SearXNG client (src/web_search.py).
No network: the client test fakes SearXNG's JSON."""
import io
import json
import unittest
from unittest import mock

from src import lookup_gate as lg
from src import web_search as ws

FORD = "# Ford Motor Company\n- Founded: 1903\n- Founders: Henry Ford companies/Ford-Motor-Company.md"
DISNEY = "# The Walt Disney Company\n- Founded: 1923\n- Founders: Walt Disney, Roy O. Disney"


class Gate(unittest.TestCase):
    def test_key_terms(self):
        self.assertEqual(lg.key_terms("Who founded IKEA?"), ["ikea"])
        self.assertEqual(lg.key_terms("who developed BERT?"), ["bert"])
        self.assertEqual(lg.key_terms("when was lego founded"), ["lego"])
        self.assertEqual(lg.key_terms("What is Nvidia's stock price today?"), ["nvidia"])

    def test_vault_covers_it(self):
        self.assertEqual(lg.decide("When was Ford Motor Company founded?", [FORD])[0], "vault")

    def test_wrong_note_goes_to_web(self):
        # the retriever returns the nearest "founded" note even when it's about someone else
        where, why = lg.decide("When was Lego founded?", [DISNEY])
        self.assertEqual(where, "web")
        self.assertIn("lego", why)

    def test_nothing_retrieved_goes_to_web(self):
        self.assertEqual(lg.decide("Who painted the Mona Lisa?", [])[0], "web")

    def test_time_sensitive_always_web(self):
        self.assertEqual(lg.decide("What is Ford's stock price today?", [FORD])[0], "web")
        self.assertEqual(lg.decide("Who won the most recent Super Bowl?", [FORD])[0], "web")

    def test_refusal(self):
        for a in ["I do not know. The context does not contain that information.",
                  "I don't know who founded it.", "The notes don't mention that.", "I couldn't find that."]:
            self.assertTrue(lg.is_refusal(a), a)
        for a in ["Ford was founded in 1903 by Henry Ford.", "Lego is a Danish toy company."]:
            self.assertFalse(lg.is_refusal(a), a)


class Client(unittest.TestCase):
    def test_search_parses_and_dedupes(self):
        body = {"results": [
            {"title": "LEGO history", "url": "https://www.lego.com/history", "content": "Jan 25, 2018 ... Founded in 1932 by Ole Kirk Christiansen.", "engines": ["duckduckgo"]},
            {"title": "dup", "url": "https://www.lego.com/history", "content": "same page again"},
            {"title": "empty", "url": "https://x.example", "content": ""},
            {"title": "<b>Lego</b> - Wikipedia", "url": "https://en.wikipedia.org/wiki/Lego", "content": "Lego is a line of toys."},
        ]}
        fake = mock.MagicMock()
        fake.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
        with mock.patch("urllib.request.urlopen", return_value=fake) as uo:
            res = ws.search("when was lego founded", n=5)
        self.assertIn("format=json", uo.call_args[0][0].full_url)
        # reference sites first, then the rest in search order
        self.assertEqual([r["url"] for r in res], ["https://en.wikipedia.org/wiki/Lego", "https://www.lego.com/history"])
        self.assertEqual(res[1]["content"], "Founded in 1932 by Ole Kirk Christiansen.")
        self.assertEqual(res[0]["title"], "Lego - Wikipedia")

    def test_domain_filters_match_whole_domains(self):
        self.assertTrue(ws._on("https://old.reddit.com/r/x", ws.SKIP_DOMAINS))
        self.assertTrue(ws._on("https://x.com/someone", ws.SKIP_DOMAINS))
        self.assertFalse(ws._on("https://www.netflix.com/about", ws.SKIP_DOMAINS))
        self.assertFalse(ws._on("https://www.dropbox.com", ws.SKIP_DOMAINS))
        self.assertTrue(ws._on("https://www.nasa.gov/mars", ws.PREFER_DOMAINS))

    def test_unreachable_raises(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                ws.search("anything")

    def test_context_shape_and_budget(self):
        res = [{"title": f"T{i}", "url": f"https://www.site{i}.com/a", "content": "word " * 100} for i in range(5)]
        ctx = ws.to_context(res, max_chars=900)
        self.assertTrue(ctx.startswith("# T0 (site0.com)\n"))
        self.assertLessEqual(len(ctx), 900)


if __name__ == "__main__":
    unittest.main()
