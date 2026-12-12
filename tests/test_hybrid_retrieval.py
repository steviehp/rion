"""Hybrid keyword + vector chunk ranking (VaultRetriever.enable_bm25, Cycle 103), on a tiny fake index."""
import contextlib
import io
import unittest

import torch

with contextlib.redirect_stdout(io.StringIO()):
    from backend.run_rag import VaultRetriever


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

    def test_a_question_that_names_a_note_finds_it_even_at_zero_cosine(self):
        r = _retriever()
        r.metadata.append({"file": "notes/Decision-003-Tiny-Data.md", "text": "We picked a small dataset."})
        r.embeddings = torch.cat([r.embeddings, torch.tensor([[0.0, 1.0]])])   # cosine 0 with every query
        # Zorbalite's cosine (0.8) would exactly tie this note's rank (0.3 + NAMED_BONUS); topk breaks ties
        # differently per platform, so move Zorbalite off the tie
        r.embeddings[1] = torch.nn.functional.normalize(torch.tensor([0.7, 0.7]), dim=0)
        r.enable_bm25(0.3, title_w=1.0)
        res = r.search("what was decision 003 about?", k=3)
        hit = [x for x in res if x[1] == "notes/Decision-003-Tiny-Data.md"]
        self.assertEqual(len(hit), 1)                                          # ranked into the top 3
        self.assertAlmostEqual(hit[0][2], 0.0, places=5)                       # still reports raw cosine
        kept = r.keep(res, "what was decision 003 about?", 0.30)
        self.assertEqual([x[1] for x in kept if x[2] < 0.30], ["notes/Decision-003-Tiny-Data.md"])
        self.assertEqual(r.keep(res, "what is gardening about 003?", 0.30), [x for x in res if x[2] >= 0.30])

    def test_weight_zero_is_off(self):
        r = _retriever().enable_bm25(0)
        self.assertEqual(r.search("what is zorbalite?", k=1)[0][1], "notes/Gardening.md")


if __name__ == "__main__":
    unittest.main()
