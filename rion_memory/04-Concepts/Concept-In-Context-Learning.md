---
type: concept
tags: [deep-learning, prompting]
---

# Concept: In-Context Learning (ICL)

## Definition
In-Context Learning (ICL) is a capability of large language models where they learn to perform a task simply by conditioning on a few input-output examples provided in the prompt, without any gradient updates or weight modifications.

## Context
ICL is the primary mechanism that makes [[Concept-Retrieval-Augmented-Generation|RAG]] systems work. By retrieving relevant documents and injecting them into the context, the model uses ICL to synthesize an accurate answer based on the retrieved information.

## How It Works
During pretraining on large corpora, the model learns to identify patterns, analogies, and task structures. At inference, the attention mechanism matches the query to the demonstration patterns in the prompt, completing the sequence accordingly.

## Related Concepts
- [[Concept-Retrieval-Augmented-Generation]]
- [[Concept-Chain-of-Thought]]
