"""Edge cases found in the v0.27.1 bug pass over the built gems (#20, #27, #31, #33)."""
import importlib.util
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from src import cloud_llm, dreams, lessons, memory_cards as mc, usage_log

spec = importlib.util.spec_from_file_location(
    "morning_digest", Path(__file__).resolve().parent.parent / "scripts/morning_digest.py")
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)


class MemoryKeys(unittest.TestCase):
    def test_many_valued_facts_keep_their_thing(self):
        self.assertNotEqual(mc.key_of("I like pizza"), mc.key_of("I like jazz"))
        self.assertNotEqual(mc.key_of("I am vegetarian"), mc.key_of("I am 30 years old"))
        self.assertNotEqual(mc.key_of("I have a dog"), mc.key_of("I have two kids"))
        # still one at a time where it should be
        self.assertEqual(mc.key_of("I am 30 years old"), mc.key_of("I am 31 years old"))
        self.assertEqual(mc.key_of("I have a dog"), mc.key_of("I have two dogs"))
        self.assertEqual(mc.key_of("I live in Austin"), mc.key_of("I live in Denver now"))
        self.assertEqual(mc.key_of("My sister's birthday is March 3"), "my sister's birthday is")

    def test_second_like_does_not_replace_the_first(self):
        with tempfile.TemporaryDirectory() as v:
            mc.remember(v, "I like pizza", today="2026-12-01")
            _, action = mc.remember(v, "I like jazz", today="2026-12-02")
            self.assertEqual(action, "new")
            active = [c for c in mc.list_cards(v) if c.get("status") == "active"]
            self.assertEqual(len(active), 2)
            _, action = mc.remember(v, "I live in Austin", today="2026-12-02")
            _, action = mc.remember(v, "I live in Denver", today="2026-12-03")
            self.assertEqual(action, "replaced")

    def test_windows_line_endings_keep_status(self):
        card = mc.parse("---\r\ntype: remembered\r\nstatus: forgotten\r\nkey: i live\r\n---\r\n# x\r\nI live here.")
        self.assertEqual((card["status"], card["key"]), ("forgotten", "i live"))


class DreamPlaces(unittest.TestCase):
    def test_georgia_country_and_state(self):
        self.assertEqual(dreams._places("Tbilisi, Georgia"), [("Georgia", "", "Tbilisi")])
        self.assertEqual(dreams._places("Atlanta, Georgia"), [("USA", "Georgia", "Atlanta")])

    def test_and_inside_a_country_name(self):
        self.assertEqual(dreams._places("Port of Spain, Trinidad and Tobago"),
                         [("Trinidad and Tobago", "", "Port of Spain")])
        self.assertEqual(dreams._places("Austin, Texas and Berlin, Germany"),
                         [("USA", "Texas", "Austin"), ("Germany", "", "Berlin")])

    def test_cards_keep_georgias_apart(self):
        class Store:
            facts, display, stem = {}, {}, {}
        s = Store()
        for i, (name, hq) in enumerate([("A1", "Atlanta, Georgia"), ("A2", "Savannah, Georgia"),
                                        ("A3", "Atlanta, Georgia"), ("T1", "Tbilisi, Georgia"),
                                        ("T2", "Batumi, Georgia"), ("T3", "Tbilisi, Georgia")]):
            s.facts[name] = {"headquarters": hq, "founded": str(1990 + i)}
            s.display[name] = s.stem[name] = name
        cards = {c["slug"]: c for c in dreams.build(s)}
        self.assertIn("T1", cards["headquartered-in-georgia"]["text"])
        self.assertNotIn("A1", cards["headquartered-in-georgia"]["text"])
        self.assertIn("A1", cards["headquartered-in-georgia-usa"]["text"])


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class CloudEdges(unittest.TestCase):
    CFG = {"enabled": True, "url": "https://api.example.com/v1", "model": "m-1"}

    def _ask(self, payload=None, error=None, k="sk-secret"):
        seen = {}

        def opener(req, timeout):
            seen["req"] = req
            if error:
                raise error
            return FakeResp(json.dumps(payload).encode())
        with mock.patch.object(cloud_llm, "key", return_value=k):
            return cloud_llm.ask(self.CFG, "Who?", opener=opener), seen

    def test_key_is_not_forwarded_on_redirect(self):
        _, seen = self._ask({"choices": [{"message": {"content": "Yes."}}]})
        req = seen["req"]
        self.assertEqual(req.unredirected_hdrs.get("Authorization"), "Bearer sk-secret")
        self.assertNotIn("Authorization", req.headers)

    def test_echoed_key_is_hidden(self):
        body = io.BytesIO(json.dumps({"error": {"message": "Incorrect API key: sk-secret"}}).encode())
        err = urllib.error.HTTPError("https://api.example.com", 401, "no", {}, body)
        with self.assertRaises(RuntimeError) as cm:
            self._ask(error=err)
        self.assertNotIn("sk-secret", str(cm.exception))
        self.assertIn("[key]", str(cm.exception))

    def test_null_content_is_an_error(self):
        with self.assertRaises(RuntimeError) as cm:
            self._ask({"choices": [{"message": {"content": None}}]})
        self.assertIn("empty", str(cm.exception))

    def test_key_file_uses_first_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "cloud_key")
            p.write_text("﻿sk-one\nsomething else\n", encoding="utf-8")
            with mock.patch.object(cloud_llm, "KEY_PATH", p), mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(cloud_llm.key(), "sk-one")


class SmallOnes(unittest.TestCase):
    def test_odd_stats_event_does_not_crash(self):
        t = usage_log.Turn("chat", "q")
        t.see({"type": "stats", "tps": "fast"})
        t.see({"type": "stats", "tps": None})
        self.assertEqual(t.record("ok", 1)["tps"], 0.0)

    def test_accented_topics(self):
        self.assertEqual(lessons.topics("When was École Polytechnique founded?"), ["École Polytechnique"])
        self.assertEqual(lessons.topics("Who owns Škoda?"), ["Škoda"])

    def test_digest_dreams_line_has_no_note_text(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "data").mkdir()
            Path(d, "data/dreams_state.json").write_text(json.dumps({"cards": 9, "mismatches": 1}))
            Path(d, "data/dreams_report.md").write_text("- x.md: says Porsche was founded in 1931; porsche.md says 1948.\n")
            with mock.patch.object(md, "R", Path(d)):
                line = md.dreams()
        self.assertNotIn("Porsche", line)
        self.assertIn("1 thing", line)

    def test_digest_send_fails_cleanly(self):
        with mock.patch.dict("os.environ", {"RION_NTFY_TOPIC": "t"}), \
                mock.patch.object(md.urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")):
            self.assertFalse(md.send("hi"))


if __name__ == "__main__":
    unittest.main()


# ---- round two (v0.27.2) ---------------------------------------------------------------------------
class RoundTwo(unittest.TestCase):
    def test_after_a_year(self):
        from src.fact_lookup import _when
        self.assertEqual(_when("Who was CEO after 2015?", "ceo"), ("year", 2016))

    def test_old_down_votes_are_not_this_months_lesson(self):
        turns = [dict(ts="2026-12-10T09:00:00", kind="chat", q="q", route="vault", outcome="answered", secs=1.0)] * 10
        rated = [{"rating": -1, "ts": "2025-01-01T00:00:00"}, {"rating": -1, "ts": "2026-12-11T00:00:00"}]
        self.assertEqual(lessons.build(turns, rated)["rated_down"], 1)

    def test_stopped_turn(self):
        self.assertEqual(usage_log.Turn("chat", "q").record("half an ans", 1, stopped=True)["outcome"], "stopped")

    def test_own_note_in_dreams_is_kept_and_not_indexed(self):
        with tempfile.TemporaryDirectory() as v:
            Path(v, "Dreams").mkdir()
            Path(v, "Dreams/my-idea.md").write_text("# My idea\nSomething I wrote.\n")
            Path(v, "Dreams/old-card.md").write_text("---\ntype: dreamed\n---\n\n# Old\nstale\n")

            class Store:
                facts, display, stem = {}, {}, {}
            r = dreams.dream(v, today="2026-12-13", store=Store(), report=str(Path(v, "r.md")),
                             state=str(Path(v, "s.json")))
            self.assertEqual(r["removed"], ["old-card.md"])
            self.assertTrue(Path(v, "Dreams/my-idea.md").exists())
            add, stale = dreams.sync_plan(v, [])
            self.assertEqual(add, [])

    def test_hand_edited_card_is_reindexed(self):
        with tempfile.TemporaryDirectory() as v:
            c, _ = mc.remember(v, "My cat is called Miso")
            meta = [{"file": c["file"], "status": "active", "text": c["body"]}]
            self.assertEqual(mc.sync_plan(v, meta), ([], {}, set()))
            p = Path(v, c["file"])
            p.write_text(p.read_text().replace("Miso", "Mochi"))
            add, changes, remove = mc.sync_plan(v, meta)
            self.assertEqual(([a["file"] for a in add], remove), ([c["file"]], {c["file"]}))
            self.assertIn("Mochi", add[0]["text"])

    def test_report_evidence_and_links(self):
        from src import deep_report as dr
        sec = {"group": "Ford", "title": "Recent news", "keys": (), "web": "Ford news", "qs": []}
        ev = dr.evidence(sec, "q", None, [{"content": "x " * 900}, {"content": "Ford sold more trucks."}])
        self.assertIn("Ford sold more trucks.", ev)
        self.assertEqual(dr._md_url("https://en.wikipedia.org/wiki/Ford_(company"), "https://en.wikipedia.org/wiki/Ford_%28company")
        self.assertEqual(dr._md_text("A [b]\nc"), "A \\[b\\] c")

    def test_about_me_does_not_swallow_questions(self):
        from src.self_knowledge import is_about_me
        for q in ("what do you know about Ferrari?", "how do you work out compound interest",
                  "what can you do with python"):
            self.assertFalse(is_about_me(q), q)
        for q in ("what do you know?", "how do you work?", "what can you do?"):
            self.assertTrue(is_about_me(q), q)

    def test_bad_web_cache_file(self):
        from src import web_search as ws
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ws, "CACHE_DIR", d), \
                mock.patch.dict(ws._cache, {}, clear=True):
            ws._cache_file("k").write_text(json.dumps({"results": []}))     # no "t"
            self.assertIsNone(ws._cache_get("k", 100))

    def test_broken_pdf(self):
        from src.pdf_import import pdf_to_markdown
        with self.assertRaises(ValueError):
            pdf_to_markdown(b"%PDF-1.4\n" + b"\x00garbage" * 50)

    def test_settings_numbers(self):
        from src import web_docs as wd
        self.assertEqual(wd.clean_research({"depth": float("nan")})["depth"], wd.RESEARCH_SPEC["depth"][3])
        self.assertFalse(wd.clean_research({"usage_log": "false"})["usage_log"])
        self.assertEqual(wd.clean_answer("<thinking>half a thought"), "")
        self.assertEqual(wd.clean_answer("<thinking>a</thinking> Ford."), "Ford.")
        from backend.rion_web import clean_live
        with self.assertRaises(ValueError):
            clean_live({"temp": float("nan")})
