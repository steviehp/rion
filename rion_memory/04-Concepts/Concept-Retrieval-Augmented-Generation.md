---
type: knowledge
description: A framework that enhances LLMs by retrieving relevant facts from an external knowledge base before generating responses.
domain: artificial_intelligence, information_retrieval
confidence: 100
---

# Concept: Retrieval-Augmented Generation (RAG)

## Definition

Retrieval-Augmented Generation (RAG) is an AI framework that optimizes the output of a [[Concept-Large-Language-Model|Large Language Model]] by querying an external, authoritative knowledge source outside its training data before generating a response.

## Context

Standard [[Concept-Large-Language-Model|LLMs]] suffer from hallucinations and outdated information because their knowledge is frozen in their parametric weights. RAG solves this by providing the model with a "search engine" to retrieve the most up-to-date and relevant context for a given query. [[Rion]] is explicitly designed as a RAG-first model, combining a parametric core with a decoupled non-parametric memory layer.

## How It Works

1. **Ingestion**: Documents are chunked, embedded using an embedding model, and indexed in a [[Concept-Vector-Database|vector database]].
2. **Retrieval**: The user query is embedded, and the [[Concept-Vector-Database|vector database]] is searched (e.g., using L2 or Cosine distance) to find the top-K most similar document chunks.
3. **Augmentation**: The retrieved text chunks are prepended or appended to the user's prompt as context.
4. **Generation**: The [[Concept-Large-Language-Model|LLM]] receives the prompt and the context, generating a grounded, factually accurate response.

## Examples

- `run_rag.py`: [[Rion]]'s interactive RAG chat script that queries the `data/vault_index.pt` [[Concept-Vector-Database|vector database]] before generating answers.
- `run_vault_indexer.py`: The script that chunks [[FAISS-Obsidian-Integration]] notes and builds the vector index for [[Rion]].

## Related Concepts

- [[Concept-kNN-Retrieval]]
- [[Concept-Vector-Database]]
- [[Rion-Architecture]]

## Contradictions

- Retrieval Latency: Querying the [[Concept-Vector-Database|vector database]] adds overhead, increasing the time-to-first-token (TTFT).
- Chunking Limits: Poor chunking strategies can lead to lost context or fragmented information being retrieved.

## References

- Lewis et al. (2020) "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- `run_rag.py`
