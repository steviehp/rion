"""v0.28.0: date and time answered from the clock (src/date_tool.py), and tool results that say when
they were cut and how to get the rest (src/tool_shell.py, src/tool_dispatch.py)."""
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import date_tool  # noqa: E402

NOW = datetime(2026, 12, 13, 19, 5)          # a Sunday


def ans(q, founded=None):
    return date_tool.answer(q, now=NOW, founded=founded)


class Today(unittest.TestCase):
    def test_date_and_day(self):
        for q in ("what is the date today?", "What's today's date", "what's the date", "what day is it?",
                  "what day is today", "what is today's date?", "today's date?"):
            self.assertEqual(ans(q), "Today is Sunday, December 13, 2026.", q)

    def test_time(self):
        for q in ("what time is it?", "What's the time", "what time is it right now", "current time?"):
            self.assertEqual(ans(q), "It's 7:05 PM on Sunday, December 13, 2026.", q)

    def test_year_and_month(self):
        self.assertEqual(ans("what year is it?"), "It's 2026.")
        self.assertEqual(ans("what month is it"), "It's December 2026.")


class Arithmetic(unittest.TestCase):
    def test_weekday_of_a_date(self):
        self.assertEqual(ans("what day of the week is january 1 2027?"), "January 1, 2027 is a Friday.")
        self.assertEqual(ans("What day was July 4, 1776?"), "July 4, 1776 was a Thursday.")
        self.assertEqual(ans("what day is christmas this year"), "December 25, 2026 is a Friday.")

    def test_days_until(self):
        self.assertEqual(ans("how many days until christmas?"), "12 days until Christmas (Friday, December 25, 2026).")
        self.assertEqual(ans("how many days till new year's"), "19 days until New Year's Day (Friday, January 1, 2027).")
        self.assertEqual(ans("how many days until march 3?"), "80 days until March 3, 2027 (a Wednesday).")
        self.assertEqual(ans("days until 2027-01-01"), "19 days until January 1, 2027 (a Friday).")
        self.assertEqual(ans("how many days until december 13"), "That's today.")

    def test_days_since_and_between(self):
        self.assertEqual(ans("how many days since january 1?"), "346 days since January 1, 2026.")
        self.assertEqual(ans("how many days between march 3 2026 and june 1 2026?"),
                         "90 days between March 3, 2026 and June 1, 2026.")
        self.assertEqual(ans("how many days ago was 12/1/2026"), "12 days since December 1, 2026.")

    def test_years_ago(self):
        self.assertEqual(ans("how many years ago was 1903?"), "1903 was 123 years ago.")
        self.assertEqual(ans("how long ago was 1969"), "1969 was 57 years ago.")

    def test_how_old_uses_the_founding_year(self):
        self.assertEqual(ans("how old is Ford?", founded=lambda q: ("Ford", 1903)),
                         "Ford was founded in 1903, so it's about 123 years old.")
        self.assertIsNone(ans("how old is the universe?", founded=lambda q: None))
        self.assertIsNone(ans("how old is Ford?"))          # no fact store: leave it to the model


class Abstains(unittest.TestCase):
    """Questions that only look like date questions go to notes and the web as before."""

    def test_not_date_questions(self):
        for q in ("what day did World War 2 end?", "what time does the store open?", "when was Ford founded?",
                  "what is the date of the Ford IPO?", "how many days does it take to build a Model T?",
                  "what happened today in the news?", "who is the CEO today?", "how old is my sister?",
                  "how many days until the launch?", "what day is the meeting?", ""):
            self.assertIsNone(ans(q), q)

    def test_bad_dates(self):
        self.assertIsNone(ans("what day of the week is february 30 2027?"))
        self.assertIsNone(ans("how many days until 13/45/2026?"))


class CutOffNotices(unittest.TestCase):
    """A tool that returns only part of something says so, and says how to get the rest."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        Path(self.d, "big.md").write_text("".join(f"line {i}\n" for i in range(1, 501)))
        Path(self.d, "small.md").write_text("one\ntwo\n")
        for i in range(80):
            Path(self.d, f"n{i:02d}.md").write_text("ford\n" * 3)
        self.env = mock.patch.dict(os.environ, {"RION_SHELL_ROOT": self.d})
        self.env.start()
        from src import tool_shell
        self.sh = tool_shell

    def tearDown(self):
        self.env.stop()

    def test_read_says_where_it_stopped(self):
        out = self.sh._read("big.md")
        self.assertTrue(out.startswith("line 1\n"))
        self.assertIn("line 200", out)
        self.assertNotIn("line 201", out)
        self.assertTrue(out.endswith("[lines 1-200 of 500; next: big.md:201-400]"), out[-80:])

    def test_read_range_and_end(self):
        out = self.sh._read("big.md:450-600")
        self.assertTrue(out.endswith("[lines 450-500 of 500]"), out[-60:])
        self.assertEqual(self.sh._read("small.md"), "one\ntwo")          # whole file: no notice

    def test_grep_and_find_give_totals(self):
        out = self.sh._grep("ford")
        self.assertTrue(out.endswith("[first 50 of 240 matches; narrow it with ford::<file pattern>]"), out[-90:])
        out = self.sh._find("*.md")
        self.assertTrue(out.endswith("[first 50 of 82 files]"), out[-40:])

    def test_ls_gives_total(self):
        with mock.patch.object(self.sh, "MAX_ENTRIES", 10):
            out = self.sh._ls("")
        self.assertTrue(out.endswith("[first 10 of 82 entries]"), out[-40:])

    def test_dispatcher_says_how_much_was_cut(self):
        from src.tool_dispatch import ToolSpec, TurnBudget, dispatch, register
        register(ToolSpec("big_out_test", lambda a: "x" * 5000, trust="trusted", timeout_s=1,
                          max_arg_chars=10, max_out_chars=1000))
        res = dispatch("big_out_test", "", TurnBudget())
        self.assertIn('error="RESULT_TRUNCATED: showing 1000 of 5000 characters"', res)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------------------------------
# v0.29.0: a repeated tool call. Tools that only read (same input -> same answer) reuse the first result
# and say so; tools whose answer changes or that do something run every time, up to 3 in a row.

class RepeatCalls(unittest.TestCase):
    def setUp(self):
        from src import tool_dispatch as td
        self.td = td
        self.runs = {"pure": 0, "live": 0}

        def pure(a):
            self.runs["pure"] += 1
            return "same"

        def live(a):
            self.runs["live"] += 1
            return f"run {self.runs['live']}"
        td.register(td.ToolSpec("pure_test", pure, trust="trusted", timeout_s=1, max_arg_chars=50, max_out_chars=100))
        td.register(td.ToolSpec("live_test", live, trust="verify", timeout_s=1, max_arg_chars=50, max_out_chars=100,
                                pure=False))

    def test_read_only_repeat_reuses_and_says_so(self):
        b = self.td.TurnBudget()
        first = self.td.dispatch("pure_test", "x", b)
        self.assertEqual(first, "<result>same</result>")
        again = self.td.dispatch("pure_test", " x ", b)          # spacing doesn't make it a new call
        self.assertEqual(self.runs["pure"], 1)
        self.assertTrue(again.startswith("<result>same</result>"))
        self.assertIn('error="REPEAT: same call as before', again)

    def test_live_tool_runs_every_time_up_to_three_in_a_row(self):
        b = self.td.TurnBudget()
        outs = [self.td.dispatch("live_test", "go", b) for _ in range(3)]
        self.assertEqual(outs, ["<result>run 1</result>", "<result>run 2</result>", "<result>run 3</result>"])
        fourth = self.td.dispatch("live_test", "go", b)
        self.assertEqual(self.runs["live"], 3)
        self.assertIn('error="REPEAT_BLOCKED', fourth)

    def test_a_different_call_in_between_resets_the_streak(self):
        b = self.td.TurnBudget(max_calls=20)
        for _ in range(3):
            self.td.dispatch("live_test", "go", b)
        self.td.dispatch("live_test", "other", b)
        self.assertEqual(self.td.dispatch("live_test", "go", b), "<result>run 5</result>")

    def test_failures_are_not_reused(self):
        state = {"n": 0}

        def flaky(a):
            state["n"] += 1
            if state["n"] == 1:
                raise OSError("busy")
            return "ok"
        self.td.register(self.td.ToolSpec("flaky_test", flaky, trust="trusted", timeout_s=1, max_arg_chars=9,
                                          max_out_chars=9))
        b = self.td.TurnBudget()
        self.assertIn("TOOL_ERROR", self.td.dispatch("flaky_test", "", b))
        self.assertEqual(self.td.dispatch("flaky_test", "", b), "<result>ok</result>")

    def test_which_tools_are_live(self):
        from src import tool_shell  # noqa: F401  (registers the shell tools)
        reg = self.td._REGISTRY
        self.assertTrue(reg["calc"].pure and reg["read"].pure and reg["grep"].pure)
        self.assertFalse(reg["now"].pure)                     # the clock moves

    def test_mcp_tools_follow_the_servers_read_only_flag(self):
        from src import tool_mcp_bridge as br
        tools = [{"server": "s", "name": "get", "model_name": "s_get", "model_ok": True, "read_only": True},
                 {"server": "s", "name": "add", "model_name": "s_add", "model_ok": True, "read_only": False}]
        with mock.patch.object(br, "_req", return_value={"tools": tools}):
            br.register_all()
        reg = self.td._REGISTRY
        self.assertTrue(reg["s_get"].pure)
        self.assertFalse(reg["s_add"].pure)
        self.assertFalse(reg["mcp"].pure)                     # the generic caller can reach any tool

    def test_tool_time_is_counted(self):
        b = self.td.TurnBudget()
        self.td.dispatch("pure_test", "y", b)
        self.assertGreaterEqual(b.tool_s, 0.0)
        self.assertEqual(b.calls, 1)


# ---------------------------------------------------------------------------------------------------
# v0.29.0: per-turn prompt log. How long the prompt was, how long reading it took, how full the context
# got and whether old turns were dropped -- the baseline gem #41 (cache reuse, compaction) is measured on.

class PromptLog(unittest.TestCase):
    STATS = {"tokens": 812, "prefill_ms": 140, "ctx": 2048, "dropped": 1, "tool_calls": 2, "tool_ms": 35}

    def test_line_round_trip(self):
        from src import usage_log
        line = usage_log.prompt_line(self.STATS)
        self.assertEqual(line, "  [prompt] tokens=812 prefill_ms=140 ctx=2048 dropped=1 tool_calls=2 tool_ms=35")
        self.assertEqual(usage_log.parse_prompt_line(line), self.STATS)
        self.assertIsNone(usage_log.parse_prompt_line("  [prompt] tokens=abc"))
        self.assertIsNone(usage_log.parse_prompt_line("the answer is [prompt] tokens=1"))

    def test_web_app_turns_the_line_into_an_event(self):
        from backend.rion_web import RagWorker as Worker
        ev = Worker._classify(None, usage_log_line := "  [prompt] tokens=812 prefill_ms=140 ctx=2048 dropped=1 "
                                                     "tool_calls=2 tool_ms=35")
        self.assertEqual(ev, {"type": "prompt", **self.STATS}, usage_log_line)

    def test_turn_record_keeps_it(self):
        from src import usage_log
        t = usage_log.Turn("chat", "q")
        t.see({"type": "prompt", **self.STATS})
        rec = t.record("an answer", 1.0)
        self.assertEqual(rec["prompt"], {**self.STATS, "fill": 0.4})       # 812 / 2048, 2 places
        self.assertNotIn("prompt", usage_log.Turn("chat", "q").record("a", 1.0))   # tool-only turn: no prompt
        t2 = usage_log.Turn("chat", "q")
        t2.see({"type": "prompt", "tokens": "x"})                           # odd event: ignored, no crash
        self.assertNotIn("prompt", t2.record("a", 1.0))

    def test_lessons_sum_it_up(self):
        from src import lessons
        turns = [{"route": "vault", "outcome": "answered", "secs": 2.0,
                  "prompt": {"tokens": 800 + i * 100, "prefill_ms": 100 + i * 10, "ctx": 2048, "dropped": int(i < 4),
                             "tool_calls": 0, "tool_ms": 0, "fill": 0.4}} for i in range(10)]   # lessons start at 10
        out = lessons.build(turns + [{"route": "fact", "outcome": "answered", "secs": 0.0}])
        self.assertEqual(out["prompt"], {"turns": 10, "median_tokens": 1250, "median_prefill_ms": 145,
                                         "max_fill": 0.83, "trimmed": 4})
        self.assertTrue(any("older turns" in tip for tip in out["tips"]), out["tips"])
        self.assertEqual(lessons.build([])["prompt"], {"turns": 0})


# ---------------------------------------------------------------------------------------------------
# v0.29.1: the fact store declined "In what year did X start?" (Cycle 108: all 20 such questions declined,
# while it was right on every one it answered). Its founded pattern only knew "found".

class FoundedWording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.fact_lookup import FactStore
        cls.store = FactStore()

    def ans(self, q):
        hit = self.store.answer(q)
        return hit and (hit["field"], hit["answer"])

    def test_start_began_established(self):
        for q in ("In what year did Ford Motor Company start?", "When did Nvidia start?", "what year did ferrari begin",
                  "When was Boeing established?", "When did Netflix get started?", "When was Toyota incorporated?",
                  "In which year was Spotify established?", "when did starbucks begin?"):
            hit = self.ans(q)
            self.assertTrue(hit and hit[0] == "founded", (q, hit))
        self.assertIn("1903", self.ans("In what year did Ford Motor Company start?")[1])

    def test_still_declines_other_shapes(self):
        for q in ("When did Ford start making the Model T?", "When did Nvidia start selling GPUs?",
                  "Where did Ferrari start?", "When did the Ford strike start?"):
            hit = self.ans(q)
            self.assertFalse(hit and hit[0] == "founded", (q, hit))

    def test_who_started_still_means_founders(self):
        self.assertEqual(self.ans("Who started Nvidia?")[0], "founders")


# ---------------------------------------------------------------------------------------------------
# v0.29.2: code-review fixes.

class ReviewFixes(unittest.TestCase):
    def test_how_old_only_for_the_company_itself(self):
        from src.fact_lookup import FactStore
        f = date_tool.founded_from(FactStore())
        self.assertIn("1903", ans("how old is Ford?", founded=f))
        self.assertIn("1903", ans("how old is the Ford Motor Company?", founded=f))
        for q in ("how old is ChatGPT?", "how old is the CEO of Ford?", "how old is the Ford Mustang?"):
            self.assertIsNone(ans(q, founded=f), q)

    def test_grep_cap_stops_the_whole_walk(self):
        from src import tool_shell
        d = tempfile.mkdtemp()
        for sub in ("a", "b", "c"):
            os.makedirs(os.path.join(d, sub))
            Path(d, sub, "x.md").write_text("ford\n" * 20)
        seen = []
        real_walk = os.walk

        def walk(root):
            for item in real_walk(root):
                seen.append(item[0])
                yield item
        with mock.patch.dict(os.environ, {"RION_SHELL_ROOT": d}), \
                mock.patch.object(tool_shell, "MAX_COUNT", 10), mock.patch.object(tool_shell, "MAX_HITS", 3), \
                mock.patch.object(tool_shell.os, "walk", walk):
            out = tool_shell._grep("ford")
        self.assertIn("of 10+ matches", out)
        self.assertLessEqual(len(seen), 2, seen)          # the root, then the first folder: stop there

    def test_repeat_key_keeps_inner_spaces(self):
        from src import tool_dispatch as td
        td.register(td.ToolSpec("echo_test", lambda a: f"[{a}]", trust="trusted", timeout_s=1,
                                max_arg_chars=20, max_out_chars=50))
        b = td.TurnBudget()
        self.assertEqual(td.dispatch("echo_test", "a  b", b), "<result>[a  b]</result>")
        self.assertEqual(td.dispatch("echo_test", "a b", b), "<result>[a b]</result>")       # not a repeat
        self.assertIn("REPEAT", td.dispatch("echo_test", " a b ", b))                        # ends only

    def test_lessons_skip_odd_ctx(self):
        from src import lessons
        turns = [{"route": "vault", "outcome": "answered", "secs": 1.0,
                  "prompt": {"tokens": 400, "prefill_ms": 100, "ctx": ctx}} for ctx in ("1024", None, 0, 1024)]
        self.assertEqual(lessons.build(turns)["prompt"]["max_fill"], 0.39)
