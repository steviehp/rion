"""Rated answers as training data (src/traces.py). Writes only to a temp folder."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import traces


class TracesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(traces, "DIR", Path(self.tmp.name))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_log_rate_load(self):
        a = traces.log("file", "q", "ctx", "answer")
        self.assertIsNone(traces.log("file", "q", None, "  "))
        self.assertEqual(traces.load()[0]["rating"], 0)
        traces.rate(a, 5)                             # clamped to 1
        traces.rate(a, -1)                            # the latest rating wins
        self.assertEqual(traces.load()[0]["rating"], -1)

    def test_group_rating_applies_to_parts(self):
        g = traces.new_id()
        traces.log("research", "q1", "c", "a1", group=g)
        traces.log("research", "q2", "c", "a2", group=g)
        traces.rate(g, 1)
        self.assertEqual(traces.stats()["up"], 2)

    def test_bad_ids_and_torn_lines(self):
        with self.assertRaises(ValueError):
            traces.rate("../../etc", 1)
        traces.log("file", "q", None, "a")
        f = next(Path(self.tmp.name).glob("*.jsonl"))
        f.write_text(f.read_text() + '{"id": "half')       # a crash mid-write
        self.assertEqual(len(traces.load()), 1)


if __name__ == "__main__":
    unittest.main()
