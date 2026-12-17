"""Aligned training windows (cycles/aligned_windows.py): whole documents packed into fixed rows."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cycles"))
import aligned_windows as aw  # noqa: E402

EOS, PAD = 2, 3


def doc(n, start=10):
    return np.r_[np.arange(start, start + n - 1), EOS].astype(np.uint16)


class Pack(unittest.TestCase):
    def test_rows_are_full_length_and_docs_stay_whole(self):
        docs = [doc(n, 10 + i) for i, n in enumerate([7, 5, 3, 9, 2, 6])]
        rows = aw.pack_rows(docs, row_len=10, pad=PAD)
        self.assertEqual(rows.shape[1], 10)
        flat = [r[r != PAD] for r in rows]
        found = []
        for r in flat:                                   # each row = whole docs back to back
            cuts = np.flatnonzero(r == EOS) + 1
            found += [tuple(x) for x in np.split(r, cuts) if len(x)]
        self.assertEqual(sorted(found), sorted(tuple(d) for d in docs))

    def test_best_fit_wastes_little(self):
        rng = np.random.default_rng(0)
        docs = [doc(int(n)) for n in rng.integers(20, 400, 2000)]
        rows = aw.pack_rows(docs, row_len=1025, pad=PAD)
        self.assertLess((rows == PAD).mean(), 0.03)

    def test_long_doc_is_split_into_row_sized_pieces(self):
        rows = aw.pack_rows([doc(25)], row_len=10, pad=PAD)
        kept = np.concatenate([r[r != PAD] for r in rows])
        self.assertEqual(sorted(kept.tolist()), sorted(doc(25).tolist()))
        self.assertEqual(int((rows == PAD).sum()), 3 * 10 - 25)


class Batch(unittest.TestCase):
    def test_whole_rows_and_pads_ignored(self):
        rows = np.array([[5, 6, EOS, PAD, PAD], [7, 8, 9, 10, EOS]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "train.bin")
            rows.tofile(f)
            mm = np.memmap(f, dtype=np.uint16, mode="r")
            np.random.seed(0)
            seen = set()
            for _ in range(20):
                x, y = aw.aligned_batch(mm, 2, 4, torch.device("cpu"), pad=PAD)
                self.assertEqual(tuple(x.shape), (2, 4))
                for xi, yi in zip(x.tolist(), y.tolist()):
                    seen.add(tuple(xi))
                    if xi[0] == 5:
                        self.assertEqual(yi, [6, EOS, -1, -1])    # pad targets are ignored by the loss
                    else:
                        self.assertEqual((xi, yi), ([7, 8, 9, 10], [8, 9, 10, EOS]))
            self.assertEqual(seen, {(5, 6, EOS, PAD), (7, 8, 9, 10)})  # windows start at row starts only


if __name__ == "__main__":
    unittest.main()
