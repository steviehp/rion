"""
faiss_indexer.py — Build and maintain a FAISS vector index over the rion_memory vault.

Scans all .md files, chunks by ## section headings, embeds with all-MiniLM-L6-v2,
and saves the index to data/rion_index.faiss + data/rion_index_meta.json.

Usage (standalone):
    python src/faiss_indexer.py              # build index once
    python src/faiss_indexer.py --watch      # build + watch for .md changes

Importable:
    from src.faiss_indexer import build_index, load_index
"""

from __future__ import annotations
import argparse
import json
import re
import time
from pathlib import Path

PROJECT_DIR   = Path(__file__).parent.parent
VAULT_DIR     = PROJECT_DIR / "rion_memory"
INDEX_PATH    = PROJECT_DIR / "data" / "rion_index.faiss"
META_PATH     = PROJECT_DIR / "data" / "rion_index_meta.json"
MODEL_NAME    = "all-MiniLM-L6-v2"
MAX_CHUNK     = 600   # chars per chunk — keeps embeddings focused
MIN_CHUNK     = 40    # skip tiny fragments


# ── Chunking ──────────────────────────────────────────────────────────────────

def _chunk_md(text: str, source: str) -> list[dict]:
    """Split a markdown file into section chunks at ## headings."""
    chunks = []
    # Split on any ## heading (captures heading as the start of each chunk)
    parts = re.split(r"\n(?=#{1,3} )", text)
    for part in parts:
        part = part.strip()
        if len(part) < MIN_CHUNK:
            continue
        # If a chunk is too long, split further at blank lines
        if len(part) > MAX_CHUNK:
            sub = part.split("\n\n")
            acc = ""
            for s in sub:
                if len(acc) + len(s) < MAX_CHUNK:
                    acc = (acc + "\n\n" + s).strip()
                else:
                    if len(acc) >= MIN_CHUNK:
                        chunks.append({"text": acc, "source": source})
                    acc = s
            if len(acc) >= MIN_CHUNK:
                chunks.append({"text": acc, "source": source})
        else:
            chunks.append({"text": part, "source": source})
    return chunks


def _collect_chunks(vault_dir: Path) -> list[dict]:
    chunks = []
    for md_file in sorted(vault_dir.rglob("*.md")):
        # Skip template files and .obsidian
        if ".obsidian" in md_file.parts or md_file.parent.name == "Templates":
            continue
        text = md_file.read_text(encoding="utf-8", errors="ignore")
        rel = str(md_file.relative_to(vault_dir))
        chunks.extend(_chunk_md(text, rel))
    return chunks


# ── Index build ───────────────────────────────────────────────────────────────

def build_index(vault_dir: Path = VAULT_DIR,
                index_path: Path = INDEX_PATH,
                meta_path: Path = META_PATH) -> int:
    """Embed all vault chunks and write the FAISS index. Returns chunk count."""
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "Missing dependencies. Run:\n"
            "  pip install faiss-cpu sentence-transformers --break-system-packages"
        )

    import numpy as np

    print(f"Scanning vault: {vault_dir}")
    chunks = _collect_chunks(vault_dir)
    if not chunks:
        print("No chunks found — is the vault populated?")
        return 0

    print(f"Embedding {len(chunks)} chunks with {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True,
                              normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]  # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine sim
    index.add(embeddings)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    meta_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Index saved → {index_path}  ({len(chunks)} chunks, dim={dim})")
    return len(chunks)


def load_index(index_path: Path = INDEX_PATH, meta_path: Path = META_PATH):
    """Load and return (faiss_index, chunks_list). Raises if index not built yet."""
    try:
        import faiss
    except ImportError:
        raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu --break-system-packages")

    if not index_path.exists():
        raise FileNotFoundError(
            f"Index not found at {index_path}. Run: python src/faiss_indexer.py"
        )
    index = faiss.read_index(str(index_path))
    chunks = json.loads(meta_path.read_text(encoding="utf-8"))
    return index, chunks


# ── Watch mode ────────────────────────────────────────────────────────────────

def _watch(vault_dir: Path, poll_seconds: int = 5):
    print(f"Watch mode: polling {vault_dir} every {poll_seconds}s")
    last_mtime = 0.0
    while True:
        latest = max(
            (f.stat().st_mtime for f in vault_dir.rglob("*.md")
             if ".obsidian" not in f.parts),
            default=0.0
        )
        if latest > last_mtime:
            last_mtime = latest
            print(f"\n[{time.strftime('%H:%M:%S')}] Change detected — rebuilding index...")
            try:
                build_index(vault_dir)
            except Exception as e:
                print(f"Index build failed: {e}")
        time.sleep(poll_seconds)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index over rion_memory vault")
    parser.add_argument("--watch", action="store_true", help="Rebuild on vault changes")
    parser.add_argument("--vault", default=str(VAULT_DIR), help="Path to vault directory")
    parser.add_argument("--poll", type=int, default=5, help="Watch poll interval (seconds)")
    args = parser.parse_args()

    vault = Path(args.vault)
    build_index(vault)
    if args.watch:
        _watch(vault, args.poll)
