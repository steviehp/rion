"""
vault_graph.py -- HippoRAG-style Personalized PageRank over rion_memory/'s [[wikilinks]]
(futureplans.md Gem #9).

Flat cosine retrieval can only find notes whose text resembles the question. "Who founded the
maker of the Claude model family?" resembles Claude.md, but the founder lives in Anthropic.md,
one [[link]] away. PPR seeds a random walk at the best cosine notes and lets probability mass
flow along the link graph, so linked notes gain score without a second retrieval call.

    nodes   indexed notes (one per file in vault_index.pt)
    edges   [[Target]] / [[Target|alias]] links between indexed notes, undirected, deduped
    seed    the top `seeds` notes by max-chunk cosine, weighted by their cosine
    walk    p = (1 - d) * seed + d * P^T p   (P = row-normalised adjacency), `iters` steps
    boost   chunk_score += weight * ppr(note) / max(ppr)

Degree normalisation keeps hubs honest: a note linked from 200 car pages hands each of them
1/200th of its mass, so [[Rion]] or [[Toyota]] cannot swamp every query.

Self-test:  python -m src.vault_graph
"""
import os
import re

import torch

_LINK_RE = re.compile(r"\[\[([^\]|#]+)")


def _key(name):
    return name.strip().lower().replace(" ", "-")


class VaultGraph:
    def __init__(self, files, edges, chunk_note):
        """files: [note path]; edges: set of (i, j); chunk_note: LongTensor [n_chunks] -> note id."""
        self.files = files
        self.n = len(files)
        self.chunk_note = chunk_note
        A = torch.zeros(self.n, self.n)
        for i, j in edges:
            if i != j:
                A[i, j] = A[j, i] = 1.0
        self.degree = A.sum(1)
        self.P = A / self.degree.clamp_min(1.0).unsqueeze(1)  # row-normalised; isolated rows stay 0
        self.n_edges = int(A.sum().item() // 2)

    @classmethod
    def from_index(cls, metadata, vault_root="rion_memory"):
        files = sorted({m["file"].replace("\\", "/") for m in metadata})
        fid = {f: i for i, f in enumerate(files)}
        by_name = {}
        for f in files:
            by_name.setdefault(_key(os.path.basename(f)[:-3]), fid[f])
        chunk_note = torch.tensor([fid[m["file"].replace("\\", "/")] for m in metadata], dtype=torch.long)
        edges = set()
        for f in files:
            path = os.path.join(vault_root, f)
            if not os.path.exists(path):
                continue
            text = open(path, encoding="utf-8", errors="ignore").read()
            src = fid[f]
            for t in _LINK_RE.findall(text):
                dst = by_name.get(_key(t))
                if dst is not None and dst != src:
                    edges.add((min(src, dst), max(src, dst)))
        return cls(files, edges, chunk_note)

    def to(self, device):
        self.P = self.P.to(device)
        self.chunk_note = self.chunk_note.to(device)
        return self

    def ppr(self, chunk_scores, seeds=5, damping=0.5, iters=20):
        """Note-level PPR vector from chunk cosine scores (masked chunks may be -inf)."""
        note = torch.full((self.n,), float("-inf"), device=chunk_scores.device)
        note = note.scatter_reduce(0, self.chunk_note, chunk_scores, reduce="amax", include_self=True)
        finite = torch.isfinite(note)
        if not finite.any():
            return torch.zeros_like(note)
        k = min(seeds, int(finite.sum()))
        top = torch.topk(torch.where(finite, note, torch.full_like(note, -1e9)), k)
        seed = torch.zeros_like(note)
        seed[top.indices] = top.values.clamp_min(1e-6)
        seed = seed / seed.sum()
        p = seed.clone()
        PT = self.P.T
        for _ in range(iters):
            p = (1 - damping) * seed + damping * (PT @ p)
        return p

    def boost(self, chunk_scores, weight=0.1, **kw):
        """chunk_scores + weight * normalised PPR of each chunk's note (ranking only)."""
        if weight <= 0:
            return chunk_scores
        p = self.ppr(chunk_scores, **kw)
        p = p / p.max().clamp_min(1e-12)
        return chunk_scores + weight * p[self.chunk_note]


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        ok &= bool(cond)

    # 4 notes: Claude -- Anthropic, Hub links to everything, Iso alone. 1 chunk per note.
    files = ["Claude.md", "Anthropic.md", "Hub.md", "Iso.md"]
    edges = {(0, 1), (0, 2), (1, 2), (2, 3)}
    g = VaultGraph(files, edges, torch.arange(4))
    s = torch.tensor([0.60, 0.20, 0.10, 0.25])        # question looks like Claude, answer in Anthropic
    flat_top2 = torch.topk(s, 2).indices.tolist()
    boosted_top2 = torch.topk(g.boost(s, weight=0.3, seeds=1), 2).indices.tolist()
    check("flat top-2 misses the linked answer note", 1 not in flat_top2)
    check("PPR pulls the 1-hop note into top-2", 1 in boosted_top2)
    check("seed note stays first", boosted_top2[0] == 0)
    check("weight 0 is a no-op", torch.equal(g.boost(s, weight=0.0), s))
    m = torch.tensor([0.6, float("-inf"), 0.1, 0.25])
    check("masked chunks stay masked", torch.isinf(g.boost(m, weight=0.3, seeds=1)[1]).item())
    p = g.ppr(s, seeds=4)
    check("PPR is a distribution", abs(p.sum().item() - 1.0) < 1e-4)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
