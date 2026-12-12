"""
search_vault.py  --  Obsidian notes GPU-accelerated CuPy search engine.

Loads a saved index file, encodes the user query via sentence-transformers,
calculates similarity matrix scores on the GPU using cupy GEMM, and displays the top results.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for src/
import time
import argparse
import torch
import cupy as cp
from sentence_transformers import SentenceTransformer

def load_index(index_path):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file not found at: {index_path}. Run run_vault_indexer.py first.")
    print(f"Loading vector index: {index_path} ...")
    index = torch.load(index_path, map_location="cpu", weights_only=False)
    
    # Extract tensor and convert to numpy for cupy transfer
    embeddings_np = index["embeddings"].numpy()
    metadata = index["metadata"]
    for m in metadata:  # indexes built on Windows store '\' paths
        m["file"] = m["file"].replace("\\", "/")

    # Load into GPU memory via CuPy
    print(f"Transferring {embeddings_np.shape[0]} embeddings (dim={embeddings_np.shape[1]}) to GPU VRAM...")
    gpu_embeddings = cp.asarray(embeddings_np)
    
    # Normalize vectors for cosine similarity computation
    norms = cp.linalg.norm(gpu_embeddings, axis=1, keepdims=True)
    # Prevent divide by zero
    norms[norms == 0] = 1e-12
    gpu_embeddings_norm = gpu_embeddings / norms

    from src.encoders import index_encoder
    return gpu_embeddings_norm, metadata, index_encoder(index)

def main():
    parser = argparse.ArgumentParser(description="Query the Obsidian vault using fast GPU CuPy search")
    parser.add_argument("--query", type=str, required=True,
                        help="The query statement to search for")
    parser.add_argument("--index", type=str, default="data/vault_index.pt",
                        help="Path to the vault_index.pt file")
    parser.add_argument("--k", type=int, default=3,
                        help="Number of nearest neighbors to retrieve")
    args = parser.parse_args()
    
    # 1. Load the index into CuPy GPU VRAM
    gpu_emb, metadata, encoder_name = load_index(args.index)
    
    # 2. Load the embedding model (can run on cpu or cuda, cuda matches indexing)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedding model on {device} to encode query...")
    from src.encoders import load_encoder
    model = load_encoder(encoder_name, device)
    
    # 3. Encode user query
    q_emb = model.encode([args.query], convert_to_numpy=True)
    
    # 4. Transfer query to CuPy GPU memory and normalize
    q_gpu = cp.asarray(q_emb)
    q_norm = cp.linalg.norm(q_gpu, axis=1, keepdims=True)
    q_norm[q_norm == 0] = 1e-12
    q_gpu = q_gpu / q_norm
    
    # 5. Measure query latency of exact CuPy GEMM search
    t_start = time.perf_counter()
    # Cosine Similarity is simply dot product between normalized vectors
    # q_gpu: (1, D), gpu_emb: (N, D). Compute q_gpu @ gpu_emb.T -> shape (1, N)
    scores = cp.dot(q_gpu, gpu_emb.T)[0]
    
    # Retrieve top-k index values
    top_indices = cp.argsort(-scores)[:args.k].tolist()
    top_scores = scores[top_indices].tolist()
    t_end = time.perf_counter()
    
    search_time_ms = (t_end - t_start) * 1000.0
    
    print("\n" + "=" * 60)
    print(f"SEARCH RESULTS for query: {args.query!r}")
    print(f"Retrieval GPU compute time: {search_time_ms:.4f} ms")
    print("=" * 60 + "\n")
    
    for idx, (rank, doc_idx) in enumerate(zip(range(1, args.k + 1), top_indices)):
        meta = metadata[doc_idx]
        score = top_scores[idx]
        print(f"[{rank}] File: {meta['file']} (Score: {score:.4f})")
        print("-" * 50)
        # Indent chunk text for console formatting and print safely
        indented_text = "\n".join("    " + line for line in meta['text'].splitlines())
        # Strip Byte Order Mark (\ufeff) if present
        indented_text = indented_text.replace('\ufeff', '')
        try:
            print(indented_text)
        except UnicodeEncodeError:
            print(indented_text.encode('ascii', errors='replace').decode('ascii'))
        print("-" * 50 + "\n")

if __name__ == "__main__":
    main()
