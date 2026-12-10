"""Vault-then-web decision (src/lookup_gate.py) and the SearXNG client (src/web_search.py).
No network: the client test fakes SearXNG's JSON."""
import io
import json
import tempfile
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

    def test_web_must_say_what_was_asked(self):
        mars = ["Mars (mythology): the Roman god of war", "Moons of Mars: Phobos and Deimos orbit Earth's neighbour"]
        self.assertEqual(lg.unanswered("What is the capital of Mars?", mars), ["capital"])
        self.assertEqual(lg.unanswered("Who founded Siemens?", ["Werner von Siemens was the founder of Siemens"]), [])
        self.assertEqual(lg.unanswered("Look up the latest news about OpenAI", ["OpenAI ships a model"]), [])
        self.assertEqual(lg.unanswered("Where is Heineken headquartered?", ["Heineken's headquarters are in Amsterdam"]), [])

    def test_refusal(self):
        for a in ["I do not know. The context does not contain that information.",
                  "I don't know who founded it.", "The notes don't mention that.", "I couldn't find that."]:
            self.assertTrue(lg.is_refusal(a), a)
        for a in ["Ford was founded in 1903 by Henry Ford.", "Lego is a Danish toy company."]:
            self.assertFalse(lg.is_refusal(a), a)


class Client(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self._patches = [mock.patch.object(ws, "CACHE_DIR", self._dir.name), mock.patch.object(ws, "_cool_until", 0.0),
                         mock.patch.object(ws, "MIN_GAP_S", 0.0), mock.patch.dict(ws._cache, clear=True)]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._dir.cleanup()

    def _fake(self, body):
        fake = mock.MagicMock()
        fake.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
        return fake

    def test_wikipedia_fallback_when_searxng_is_blocked(self):
        blocked = {"results": [], "unresponsive_engines": [["brave", "Suspended: too many requests"]]}
        wiki = {"query": {"pages": {"1": {"index": 1, "title": "Huawei", "extract": "Huawei was founded in 1987 by Ren Zhengfei."},
                                    "2": {"index": 2, "title": "Ren Zhengfei", "extract": "Ren Zhengfei founded Huawei in 1987."}}}}
        with mock.patch("urllib.request.urlopen", side_effect=[self._fake(blocked), self._fake(wiki)]):
            res = ws.search("who founded huawei", n=3)
        self.assertEqual(res[0]["url"], "https://en.wikipedia.org/wiki/Huawei")
        self.assertGreater(ws._cool_until, 0)          # SearXNG is left alone for a while
        # second time: from the disk cache, no network at all
        ws._cache.clear()
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            self.assertEqual(ws.search("Who founded  Huawei", n=3)[0]["title"], "Huawei - Wikipedia")

    def test_unreachable_everywhere_raises(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
            with self.assertRaises(RuntimeError):
                ws.search("who founded nobody corp")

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

    def test_domain_match_is_whole_domain(self):
        self.assertTrue(ws._on("https://x.com/someone", ("x.com",)))
        self.assertFalse(ws._on("https://www.netflix.com/about", ("x.com",)))
        self.assertTrue(ws._on("https://www.nasa.gov/mars", ws.PREFER_DOMAINS))
        self.assertFalse(ws._on("https://old.reddit.com/r/x", ws.SKIP_DOMAINS))   # forums go through the cross-check


def _r(url, content, title="t"):
    return {"title": title, "url": url, "content": content}


class CrossCheck(unittest.TestCase):
    def test_lone_claim_is_dropped_when_others_agree(self):
        res = [_r("https://www.reddit.com/r/x", "Lego was founded in 1950 by Bob Builder."),
               _r("https://www.lego.com/a", "Founded in 1932 by Ole Kirk Christiansen."),
               _r("https://en.wikipedia.org/wiki/Lego", "In 1932 Ole Kirk Christiansen founded the company."),
               _r("https://www.britannica.com/x", "Ole Kirk Christiansen started it in 1932.")]
        out = ws.cross_check(res, "when was lego founded")
        self.assertNotIn("https://www.reddit.com/r/x", [r["url"] for r in out])
        self.assertGreaterEqual(ws.agreement(out), ws.MIN_AGREEMENT)

    def test_reddit_kept_when_backed_up(self):
        res = [_r("https://www.reddit.com/r/x", "It was 1932, Ole Kirk Christiansen."),
               _r("https://www.lego.com/a", "Founded in 1932 by Ole Kirk Christiansen."),
               _r("https://en.wikipedia.org/wiki/Lego", "In 1932 Ole Kirk Christiansen founded the company.")]
        self.assertIn("https://www.reddit.com/r/x", [r["url"] for r in ws.cross_check(res, "when was lego founded")])

    def test_disagreement_scores_low(self):
        res = [_r("https://www.reddit.com/r/wb", "Arestopolis is the capital city."),
               _r("https://dc.fandom.com/x", "Ma'aleca'andra is the name of its capital."),
               _r("https://novel.example/y", "Mangala became the administrative capital.")]
        out = ws.cross_check(res, "what is the capital of mars")
        self.assertLess(ws.agreement(out), ws.MIN_AGREEMENT)

    def test_same_site_does_not_vouch_for_itself(self):
        res = [_r("https://a.example/1", "Zorblax was founded in 1888."), _r("https://a.example/2", "Zorblax: 1888.")]
        self.assertEqual(ws.agreement(ws.cross_check(res, "when was zorblax founded")), 0.0)

    def test_unreachable_raises(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                ws.search("anything")

    def test_context_shape_and_budget(self):
        res = [{"title": f"T{i}", "url": f"https://www.site{i}.com/a", "content": "word " * 100} for i in range(5)]
        ctx = ws.to_context(res, max_chars=900)
        self.assertTrue(ctx.startswith("# T0\n"))
        self.assertLessEqual(len(ctx), 900)


if __name__ == "__main__":
    unittest.main()
