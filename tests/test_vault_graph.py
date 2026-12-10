"""PPR graph boost (src/vault_graph.py): wraps the module's own self-test. CPU only."""
import contextlib
import io
import unittest

from src import vault_graph


class VaultGraphTest(unittest.TestCase):
    def test_selftest(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = vault_graph._selftest()
        self.assertTrue(ok, out.getvalue())


if __name__ == "__main__":
    unittest.main()
