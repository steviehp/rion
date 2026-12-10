"""
encoders.py -- pick the vault embedding model by name (futureplans.md Gem #11: model2vec).

    "all-MiniLM-L6-v2"                 sentence-transformers BERT encoder (default; GPU if given)
    "model2vec:minishlab/potion-base-8M"  model2vec static embeddings: a token-embedding lookup +
                                       mean pool, CPU-only, no transformer forward pass

The index records which encoder built it (index["encoder"]); retrievers load the same one, so a
query is never embedded into a different space than the chunks. Indexes without the key were
built with MiniLM.
"""
import numpy as np

DEFAULT_ENCODER = "all-MiniLM-L6-v2"


class _Model2Vec:
    def __init__(self, name):
        from model2vec import StaticModel
        self.name = name
        self.model = StaticModel.from_pretrained(name)

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, **_):
        return np.asarray(self.model.encode(list(texts), show_progress_bar=show_progress_bar),
                          dtype=np.float32)


def load_encoder(name=None, device="cpu"):
    """Object with .encode(list[str], convert_to_numpy=True) -> float32 ndarray [n, dim]."""
    name = name or DEFAULT_ENCODER
    if name.startswith("model2vec:"):
        return _Model2Vec(name.split(":", 1)[1])     # static lookup: always CPU, 0 VRAM
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=str(device))


def index_encoder(index):
    """Encoder name recorded in a loaded vault index dict."""
    return index.get("encoder") or DEFAULT_ENCODER
