"""
run_vault_indexer.py  --  Obsidian notes chunker and embedding indexing utility.

Scans a local directory for Markdown notes, splits them into semantic paragraph-aligned chunks,
generates dense vector embeddings using sentence-transformers, and saves the index to disk.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for src/
import argparse
import re
import torch
from sentence_transformers import SentenceTransformer

def chunk_text(text, max_chars=600, overlap=100):
    # Normalize line endings and split into paragraphs
    paragraphs = re.split(r'\n\s*\n', text.strip())
    chunks = []
    current_chunk = []
    current_length = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        # If a single paragraph is too large, split it by sentence
        if len(para) > max_chars:
            sentences = re.split(r'(?<=[.!?])\s+', para)
            for sent in sentences:
                if current_length + len(sent) > max_chars and current_chunk:
                    chunks.append(" ".join(current_chunk))
                    # Retain last sentence for overlap
                    current_chunk = current_chunk[-1:] if overlap > 0 else []
                    current_length = sum(len(s) for s in current_chunk)
                current_chunk.append(sent)
                current_length += len(sent)
        else:
            if current_length + len(para) > max_chars and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                # Simple overlap logic: carry over last element if it exists
                current_chunk = current_chunk[-1:] if overlap > 0 else []
                current_length = sum(len(p) for p in current_chunk)
            current_chunk.append(para)
            current_length += len(para)
            
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
        
    return chunks

def build_index(vault_path, output_path, title_prefix=False, encoder=None):
    from src.encoders import load_encoder, DEFAULT_ENCODER
    encoder = encoder or DEFAULT_ENCODER
    print(f"Loading embedding model: {encoder} ...")
    # Enable CUDA acceleration if available (model2vec encoders are CPU-only regardless)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_encoder(encoder, device)
    print(f"Model loaded" + ("" if encoder.startswith("model2vec:") else f" on device: {device}"))
    
    print(f"Scanning vault path: {vault_path} ...")
    vault_root = Path(vault_path) if hasattr(vault_path, 'glob') else os.path.abspath(vault_path)
    
    all_chunks = []
    all_metadata = []
    
    SKIP_DIRS = {".obsidian", "Attachments", "Templates"}
    for root, dirs, files in os.walk(vault_root):
        # Prune non-knowledge dirs from RAG scope: dotfolders, underscore fixtures/scratch
        # (_fixtures/cars are synthetic; _thinking is scratch), and template/attachment dirs.
        dirs[:] = [d for d in dirs if not d.startswith((".", "_")) and d not in SKIP_DIRS]
        for f in files:
            if f.endswith(".md"):
                file_path = os.path.join(root, f)
                rel_path = os.path.relpath(file_path, vault_root).replace("\\", "/")  # portable across OSes
                
                try:
                    with open(file_path, "r", encoding="utf-8") as file_handle:
                        content = file_handle.read()
                        
                    # Skip files without actual contents
                    if not content.strip():
                        continue
                        
                    # Parse + strip frontmatter; keep type/status as chunk metadata for filtered retrieval
                    fm_type, fm_status = "", ""
                    if content.startswith("---"):
                        end_idx = content.find("---", 3)
                        if end_idx != -1:
                            fm = content[3:end_idx]
                            content = content[end_idx + 3:]
                            for line in fm.splitlines():
                                m = re.match(r'\s*(type|status)\s*:\s*(.+)', line, re.I)
                                if m:
                                    if m.group(1).lower() == "type":
                                        fm_type = m.group(2).strip().lower()
                                    else:
                                        fm_status = m.group(2).strip().lower()

                    chunks = chunk_text(content)
                    # Contextual chunking: 72.3% of chunks do not contain the
                    # name of the note they came from ("was founded in 1949 by
                    # Adi Dassler" with no "Adidas" anywhere), so they embed
                    # poorly against an entity query AND arrive at the model as
                    # a fact with no subject. Prefixing the title fixes both.
                    title = os.path.splitext(os.path.basename(rel_path))[0].replace("-", " ")
                    for idx, chunk in enumerate(chunks):
                        text = f"{title}. {chunk}" if title_prefix else chunk
                        all_chunks.append(text)
                        all_metadata.append({
                            "file": rel_path,
                            "chunk_index": idx,
                            "text": text,
                            "type": fm_type,
                            "status": fm_status,
                        })
                except Exception as e:
                    print(f"Warning: Failed to process {rel_path} ({e})")
                    
    if not all_chunks:
        print("No document chunks found. Indexing aborted.")
        return
        
    print(f"Found {len(all_chunks)} text chunks. Generating embeddings...")
    embeddings = model.encode(all_chunks, show_progress_bar=True, convert_to_numpy=True)
    
    # Save the index to disk
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save({
        "embeddings": torch.tensor(embeddings, dtype=torch.float32),
        "metadata": all_metadata,
        "encoder": encoder,   # retrievers embed queries with the same model (src/encoders.py)
    }, output_path)
    
    print(f"Successfully saved vault index with {len(all_chunks)} chunks to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a vector index of a folder of markdown files")
    parser.add_argument("--vault", type=str, default="rion_memory",
                        help="Path to Obsidian vault folder")
    parser.add_argument("--title-prefix", action="store_true",
                        help="prefix every chunk with its note title before "
                             "embedding (72%% of chunks otherwise never name "
                             "their own subject)")
    parser.add_argument("--output", type=str, default="data/vault_index.pt",
                        help="Output path for the generated vector index file")
    parser.add_argument("--encoder", type=str, default=None,
                        help="embedding model: all-MiniLM-L6-v2 (default) or "
                             "model2vec:minishlab/potion-base-8M (CPU static, 0 VRAM)")
    args = parser.parse_args()

    build_index(args.vault, args.output, title_prefix=args.title_prefix, encoder=args.encoder)
