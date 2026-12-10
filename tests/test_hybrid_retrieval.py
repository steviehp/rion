"""Hybrid keyword + vector chunk ranking (VaultRetriever.enable_bm25, Cycle 103), on a tiny fake index."""
import contextlib
import io
import unittest

import torch

with contextlib.redirect_stdout(io.StringIO()):
    from run_rag import VaultRetriever


class _Enc:
    def encode(self, texts, convert_to_numpy=True):
        import numpy as np
        return np.array([[1.0, 0.0]] * len(texts), dtype="float32")     # every query looks the same


def _retriever():
    r = VaultRetriever.__new__(VaultRetriever)
    r.metadata = [{"file": "notes/Gardening.md", "text": "Tomatoes like sun."},
                  {"file": "notes/Zorbalite.md", "text": "A rare mineral found in caves."},
                  {"file": "notes/Cooking.md", "text": "Boil water first."}]
    # the embeddings prefer Gardening, then Cooking; Zorbalite is last
    r.embeddings = torch.nn.functional.normalize(torch.tensor([[1.0, 0.1], [0.8, 0.6], [0.9, 0.3]]), dim=1)
    r.device, r.exclude_types, r.encoder = torch.device("cpu"), set(), _Enc()
    return r


class Hybrid(unittest.TestCase):
    def test_dense_only_misses_the_rare_name(self):
        r = _retriever()
        self.assertEqual(r.search("what is zorbalite?", k=1)[0][1], "notes/Gardening.md")

    def test_keyword_score_brings_it_up_and_cosine_is_still_reported(self):
        r = _retriever().enable_bm25(0.3)
        (text, f, score), = r.search("what is zorbalite?", k=1)
        self.assertEqual(f, "notes/Zorbalite.md")
        self.assertAlmostEqual(score, float(r.embeddings[1, 0]), places=5)   # raw cosine, not the fused rank

    def test_no_keyword_match_changes_nothing(self):
        r = _retriever().enable_bm25(0.3)
        self.assertEqual([x[1] for x in r.search("hello there", k=3)],
                         ["notes/Gardening.md", "notes/Cooking.md", "notes/Zorbalite.md"])

    def test_weight_zero_is_off(self):
        r = _retriever().enable_bm25(0)
        self.assertEqual(r.search("what is zorbalite?", k=1)[0][1], "notes/Gardening.md")


if __name__ == "__main__":
    unittest.main()
