"""Gem #31 (usage log + lessons) and gem #33 part two (ask the cloud when stuck)."""
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cloud_llm, lessons, usage_log  # noqa: E402


def turn(q="When was Ford founded?", route="vault", outcome="answered", secs=1.0, tools=(), kind="chat", **kw):
    return dict(ts="2026-12-13T09:00:00", kind=kind, q=q, route=route, outcome=outcome, secs=secs,
                tools=list(tools), sources=0, web=0, thought_retry=False, **kw)


class UsageTurn(unittest.TestCase):
    def run_events(self, events, kind="chat", answer="Ford was founded in 1903."):
        t = usage_log.Turn(kind, "q")
        for ev in events:
            t.see(ev)
        return t.record(answer, 1.234)

    def test_routes(self):
        self.assertEqual(self.run_events([{"type": "source", "file": "a.md", "score": .5}])["route"], "vault")
        self.assertEqual(self.run_events([{"type": "websource", "url": "u", "title": "t"}])["route"], "web")
        # the vault refused, then the web answered: counts as a web retry, not plain web
        self.assertEqual(self.run_events([{"type": "source"}, {"type": "reset"}, {"type": "websource"}])["route"], "web-retry")
        self.assertEqual(self.run_events([{"type": "fact", "field": "founded", "entities": "ford"}])["route"], "fact")
        self.assertEqual(self.run_events([{"type": "note", "text": "[gate: comparison question -> parametric]"}])["route"], "no-retrieval")
        self.assertEqual(self.run_events([])["route"], "none")
        self.assertEqual(self.run_events([{"type": "source"}], kind="file")["route"], "file")

    def test_tools_and_flags(self):
        r = self.run_events([{"type": "tool", "phase": "start", "server": "fs", "tool": "read"},
                             {"type": "tool", "phase": "end", "server": "fs", "tool": "read"},
                             {"type": "note", "text": "[thought-only answer -> plain retry]"},
                             {"type": "stats", "tokens": 9, "tps": 41.27}])
        self.assertEqual(r["tools"], ["fs.read"])          # start only, not counted twice
        self.assertTrue(r["thought_retry"])
        self.assertEqual(r["tps"], 41.3)
        self.assertEqual(r["secs"], 1.23)

    def test_outcomes(self):
        self.assertEqual(usage_log.outcome("Ford was founded in 1903."), "answered")
        self.assertEqual(usage_log.outcome("I don't know. The context does not say."), "refused")
        self.assertEqual(usage_log.outcome("I do not know."), "refused")
        self.assertEqual(usage_log.outcome("I searched the web, but nothing I found answers that"), "refused")
        self.assertEqual(usage_log.outcome("   "), "empty")
        self.assertEqual(usage_log.outcome("x", error=True), "error")
        # "know" inside a normal answer isn't a refusal
        self.assertEqual(usage_log.outcome("Ferrari is known for racing."), "answered")
        self.assertEqual(self.run_events([{"type": "error", "message": "boom"}])["outcome"], "error")

    def test_question_is_cut_to_200(self):
        self.assertEqual(len(usage_log.Turn("chat", "x" * 999).record("a", 1)["q"]), 200)

    def test_load_skips_old_and_broken_lines(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "2026-12.jsonl"
            f.write_text("\n".join([json.dumps(turn() | {"ts": "2026-10-01T00:00:00"}),
                                    json.dumps(turn() | {"ts": "2026-12-12T00:00:00"}),
                                    '{"ts": "2026-12-12', "[1, 2]", ""]))
            got = usage_log.load(30, now=datetime(2026, 12, 13), folder=Path(d))
            self.assertEqual([g["ts"] for g in got], ["2026-12-12T00:00:00"])

    def test_save_writes_a_month_file(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(usage_log, "DIR", Path(d)):
            usage_log.save(turn())
            files = list(Path(d).glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["q"], "When was Ford founded?")


class Lessons(unittest.TestCase):
    def test_topics(self):
        self.assertEqual(lessons.topics("When was Mercedes Benz founded?"), ["Mercedes Benz"])
        self.assertEqual(lessons.topics("Tell me about Rolls Royce and Bank of America"), ["Rolls Royce", "Bank of America"])
        self.assertEqual(lessons.topics("what is it?"), [])
        self.assertEqual(lessons.topics(""), [])
        self.assertEqual(lessons.topics("Who founded Ford? Who runs Ford?"), ["Ford"])   # no duplicates

    def test_too_few_turns(self):
        r = lessons.build([turn()] * 3)
        self.assertEqual(r["turns"], 3)
        self.assertEqual(len(r["tips"]), 1)
        self.assertIn("Lessons start after", r["tips"][0])

    def test_empty(self):
        r = lessons.build([])
        self.assertEqual(r["turns"], 0)
        self.assertIn("Only 0 chat turns", r["tips"][0])

    def test_vault_gaps(self):
        miss = [turn("When was Rivian founded?", route="web"), turn("Who runs Rivian?", outcome="refused"),
                turn("Is Rivian public?", route="web-retry")]
        r = lessons.build(miss + [turn()] * 10)
        self.assertEqual(r["gaps"][0]["topic"], "Rivian")
        self.assertEqual(r["gaps"][0]["count"], 3)
        self.assertTrue(any("note about Rivian" in t for t in r["tips"]))
        # a topic missed only once is not a pattern
        r = lessons.build([turn("When was Lucid founded?", route="web")] + [turn()] * 10)
        self.assertEqual(r["gaps"], [])

    def test_file_turns_are_not_vault_gaps(self):
        r = lessons.build([turn("Summarize Acme", kind="file", route="file", outcome="refused")] * 3 + [turn()] * 10)
        self.assertEqual(r["gaps"], [])

    def test_unused_tools_and_retries(self):
        ts = [turn(tools=["fs.read"]) for _ in range(5)] + [turn(route="web-retry", outcome="refused") for _ in range(6)] + \
             [turn() for _ in range(3)]
        for t in ts[-3:]:
            t["thought_retry"] = True
        r = lessons.build(ts, model_tools=["fs.read", "fs.search", "web.fetch"])
        self.assertEqual(r["tools_never_used"], ["fs.search", "web.fetch"])
        tips = " ".join(r["tips"])
        self.assertIn("never called 2", tips)
        self.assertIn("rescued only 0 of 6", tips)
        self.assertIn("Thinking mode", tips)

    def test_slow_route(self):
        r = lessons.build([turn(secs=1)] * 10 + [turn(route="web", secs=9, q="x")] * 3)
        self.assertTrue(any('"web" answers are the slowest' in t for t in r["tips"]))

    def test_bad_records_dont_crash(self):
        r = lessons.build([{}, {"secs": "slow"}, {"tools": None, "q": None}] + [turn()] * 10)
        self.assertEqual(r["turns"], 13)

    def test_rated_down(self):
        r = lessons.build([turn()] * 10, rated=[{"rating": -1, "kind": "research"}, {"rating": -1, "kind": "file"},
                                                 {"rating": 1, "kind": "file"}])
        self.assertEqual(r["rated_down"], 2)
        self.assertTrue(any("rated 2 answers down" in t for t in r["tips"]))


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class Cloud(unittest.TestCase):
    CFG = {"enabled": True, "url": "https://api.example.com/v1", "model": "m-1"}

    def test_urls(self):
        self.assertEqual(cloud_llm.check_url("https://api.example.com/v1/"), "https://api.example.com/v1")
        self.assertEqual(cloud_llm.check_url("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434/v1")
        self.assertEqual(cloud_llm.check_url("http://192.168.1.5:11434/v1"), "http://192.168.1.5:11434/v1")
        self.assertEqual(cloud_llm.check_url("http://100.101.1.2/v1"), "http://100.101.1.2/v1")   # Tailscale
        self.assertEqual(cloud_llm.check_url(""), "")
        for bad in ("http://api.example.com/v1", "ftp://x/v1", "javascript:alert(1)", "https://user:pw@x.com/v1", "nohost"):
            with self.assertRaises(ValueError, msg=bad):
                cloud_llm.check_url(bad)

    def test_clean_cfg(self):
        c = cloud_llm.clean_cfg({"enabled": 1, "url": "https://a.b/v1", "model": "  x   y "})
        self.assertEqual(c, {"enabled": True, "url": "https://a.b/v1", "model": "x y"})
        self.assertEqual(cloud_llm.clean_cfg({"model": "z"}, c)["url"], "https://a.b/v1")   # keeps the rest
        self.assertEqual(cloud_llm.clean_cfg(None), cloud_llm.DEFAULT)
        with self.assertRaises(ValueError):
            cloud_llm.clean_cfg({"model": 'a"b'})

    def test_ready(self):
        with mock.patch.object(cloud_llm, "key", return_value=""):
            self.assertFalse(cloud_llm.ready(dict(self.CFG, enabled=False))[0])
            self.assertFalse(cloud_llm.ready(dict(self.CFG, model=""))[0])
            ok, why = cloud_llm.ready(self.CFG)
            self.assertFalse(ok)
            self.assertIn("cloud_key", why)
            self.assertTrue(cloud_llm.ready(dict(self.CFG, url="http://localhost:11434/v1"))[0])   # Ollama, no key
        with mock.patch.object(cloud_llm, "key", return_value="sk-test"):
            self.assertTrue(cloud_llm.ready(self.CFG)[0])

    def test_key_file_and_env(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cloud_key"
            with mock.patch.object(cloud_llm, "KEY_PATH", p), mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(cloud_llm.key(), "")
                p.write_text("  sk-file \n")
                self.assertEqual(cloud_llm.key(), "sk-file")
                with mock.patch.dict("os.environ", {"RION_CLOUD_KEY": "sk-env"}):
                    self.assertEqual(cloud_llm.key(), "sk-env")

    def test_endpoint(self):
        self.assertEqual(cloud_llm.endpoint("https://a/v1"), "https://a/v1/chat/completions")
        self.assertEqual(cloud_llm.endpoint("https://a/v1/chat/completions"), "https://a/v1/chat/completions")

    def ask(self, opener, q="Who founded Rivian?"):
        with mock.patch.object(cloud_llm, "key", return_value="sk-secret"):
            return cloud_llm.ask(self.CFG, q, opener=opener)

    def test_ask_sends_only_the_question(self):
        seen = {}

        def opener(req, timeout):
            seen["url"], seen["body"], seen["auth"] = req.full_url, json.loads(req.data), req.get_header("Authorization")
            return FakeResp(json.dumps({"model": "m-1-0613", "choices": [{"message": {"content": " RJ Scaringe. "}}]}).encode())

        r = self.ask(opener, "Who   founded\nRivian?")
        self.assertEqual(r["text"], "RJ Scaringe.")
        self.assertEqual(r["model"], "m-1-0613")
        self.assertEqual(seen["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(seen["auth"], "Bearer sk-secret")
        msgs = seen["body"]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertEqual(msgs[1]["content"], "Who founded Rivian?")

    def test_content_parts(self):
        r = self.ask(lambda req, timeout: FakeResp(json.dumps(
            {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]}).encode()))
        self.assertEqual(r["text"], "ab")
        self.assertEqual(r["model"], "m-1")

    def test_errors_are_readable_and_hide_the_key(self):
        def http_err(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 401, "no", {}, io.BytesIO(b'{"error": {"message": "bad key"}}'))

        def unreachable(req, timeout):
            raise urllib.error.URLError("refused")

        cases = [http_err, unreachable, lambda req, timeout: FakeResp(b"<html>"),
                 lambda req, timeout: FakeResp(b'{"choices": []}')]
        for opener in cases:
            with self.assertRaises(RuntimeError) as cm:
                self.ask(opener)
            msg = str(cm.exception)
            self.assertTrue(msg)
            self.assertNotIn("sk-secret", msg)
        with self.assertRaises(RuntimeError) as cm:
            self.ask(http_err)
        self.assertIn("401", str(cm.exception))

    def test_not_ready_and_empty(self):
        with self.assertRaises(RuntimeError):
            cloud_llm.ask(dict(self.CFG, enabled=False), "q", opener=mock.Mock())
        with self.assertRaises(ValueError), mock.patch.object(cloud_llm, "key", return_value="k"):
            cloud_llm.ask(self.CFG, "   ", opener=mock.Mock())


class WebRoutes(unittest.TestCase):
    """The new routes on the real Handler (nothing written to disk, nothing sent anywhere)."""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import ThreadingHTTPServer
        from backend import rion_web
        cls.w = rion_web
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), rion_web.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers={"Host": f"127.0.0.1:{self.w.PORT}", "Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, json.loads(r.read() or b"{}")
        c.close()
        return out

    def setUp(self):
        self.patches = [mock.patch.object(self.w.WORKER, "persist"), mock.patch.object(usage_log, "save"),
                        mock.patch.object(self.w.WORKER, "cloud", dict(cloud_llm.DEFAULT))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_cloud_off_by_default(self):
        status, body = self.req("POST", "/api/cloud", {"message": "Who founded Rivian?"})
        self.assertEqual(status, 409)
        self.assertIn("off", body["error"])
        status, body = self.req("POST", "/api/cloud", {"message": "  "})
        self.assertEqual(status, 400)

    def test_cloud_settings_validate(self):
        status, _ = self.req("POST", "/api/settings", {"cloud": {"url": "http://evil.example.com/v1"}})
        self.assertEqual(status, 409)                  # rejected like any bad setting
        self.assertEqual(self.w.WORKER.cloud["url"], "")
        status, _ = self.req("POST", "/api/settings", {"cloud": {"enabled": True, "url": "https://a.example/v1", "model": "m"}})
        self.assertEqual(status, 200)
        status, s = self.req("GET", "/api/settings")
        self.assertEqual(s["cloud"]["url"], "https://a.example/v1")
        self.assertEqual(set(s["cloud"]), {"enabled", "url", "model", "ready", "why", "has_key", "key_path"})

    def test_cloud_answer(self):
        self.w.WORKER.cloud.update(enabled=True, url="https://a.example/v1", model="m")
        with mock.patch.object(cloud_llm, "ask", return_value={"text": "RJ Scaringe.", "model": "m", "ms": 5}), \
                mock.patch.object(cloud_llm, "key", return_value="sk-test"):
            status, body = self.req("POST", "/api/cloud", {"message": "Who founded Rivian?"})
        self.assertEqual((status, body["text"]), (200, "RJ Scaringe."))
        rec = usage_log.save.call_args[0][0]
        self.assertEqual((rec["route"], rec["outcome"]), ("cloud", "answered"))

    def test_lessons_route(self):
        with mock.patch.object(lessons, "load", return_value={"turns": 0, "tips": []}) as ld:
            status, body = self.req("GET", "/api/lessons")
        self.assertEqual(status, 200)
        self.assertIn("enabled", body)
        ld.assert_called_once()


if __name__ == "__main__":
    unittest.main()
