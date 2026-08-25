---
type: knowledge
description: A specialized database designed to store, index, and query high-dimensional vector embeddings efficiently.
domain: databases, information_retrieval
confidence: 100
---

# Concept: Vector Database

## Definition

A Vector Database is a specialized data management system designed to store, manage, and rapidly query high-dimensional vector embeddings, which represent the semantic meaning of unstructured data like text, images, or audio.

## Context

Traditional databases index data by exact values or keywords. In contrast, vector databases use mathematical distance metrics to find items that are semantically similar. They are a core infrastructure component for [[Concept-Retrieval-Augmented-Generation|Retrieval-Augmented Generation]] ([[Concept-Retrieval-Augmented-Generation|RAG]]).

## How It Works

1. **Storage**: High-dimensional vectors (e.g., 384 dimensions for `all-MiniLM-L6-v2`, 1536 for [[OpenAI]] embeddings) are stored alongside metadata.
2. **Indexing**: To avoid slow brute-force $O(N)$ searches, vector databases build specialized indices:
   - **HNSW (Hierarchical Navigable Small World)**: A multi-layer graph-based index for fast approximate nearest neighbor (ANN) search.
   - **IVF (Inverted File Index)**: Clustered partitions that narrow down the search space.
3. **Querying**: The query is embedded, and the database calculates distance using metrics like:
   - **Cosine Similarity**: Measures the cosine of the angle between vectors.
   - **L2 (Euclidean) Distance**: Measures the straight-line distance between points.
   - **Dot Product**: Measures magnitude and direction.

## Examples

- [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]] (Facebook AI Similarity Search): A library for efficient similarity search. [[Rion]] uses [[FAISS-Obsidian-Integration]]-Integration|[[FAISS-Obsidian-Integration]] for indexing its [[FAISS-Obsidian-Integration]] vault.
- Pinecone, Milvus, Qdrant: Production-grade cloud vector databases.

## Related Concepts

- [[Concept-kNN-Retrieval]]
- [[Concept-Retrieval-Augmented-Generation]]
- [[FAISS-Obsidian-Integration]]

## Contradictions

- Accuracy vs. Speed Tradeoff: Approximate nearest neighbor algorithms are fast but can miss the absolute closest neighbors (recall degradation).

## References

- Johnson et al. (2019) "Billion-scale similarity search with GPUs"
- `run_vault_indexer.py`
