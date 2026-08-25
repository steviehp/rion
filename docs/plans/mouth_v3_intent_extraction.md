# Mouth v3: Intent & Parameter Extraction Plan

## 1. Objective
Redesign the **Mouth model** task from a synthetic key-value associative memory task (which lacks semantic cues and collapses under noise) to a **Semantic Intent & Parameter Extractor**. 

The Mouth will ingest raw, conversational, and noisy user queries and grind them down into a clean, structured JSON command payload. This payload is written to the Unified Project Board for the Stomach (Stomach/CTO) to execute, achieving a massive prefill token reduction and isolating the core from conversational noise.

---

## 2. Task Formulation
The task is framed as an autoregressive translation task:
*   **Input**: `BOS <raw user query> SEP`
*   **Output**: `<JSON command payload> EOS`

### Example 1: Document Creation
*   **User Input**: *"I dont know how to write about a ferrari, can you write about the laferrari for me?"*
*   **Mouth Output**:
    ```json
    {
      "intent": "create_document",
      "subject": "Ferrari LaFerrari",
      "category": "car",
      "template": "car_profile"
    }
    ```

### Example 2: Coding Task
*   **User Input**: *"Hey, can you write a python function to check if a number is prime? Oh and make sure it has type hints and an lru cache please."*
*   **Mouth Output**:
    ```json
    {
      "intent": "generate_code",
      "language": "python",
      "task": "prime_check",
      "type_hints": true,
      "lru_cache": true
    }
    ```

### Example 3: Parent Entity Resolution (For RAG Topic-Shift)
*   **User Input**: *"okay what about the 718"*
*   **Mouth Output**:
    ```json
    {
      "intent": "answer_question",
      "route": "rag",
      "entities": ["porsche", "porsche-718-cayman"],
      "subject": "718"
    }
    ```
    *Note: The Mouth uses its semantic weights to resolve that '718' belongs to 'porsche', outputting the parent company so that the RAG controller can detect model-level and company-level context shifts during multi-turn chats.*

---

## 3. Why This Solves the Bottleneck

1.  **Leverages Semantic Embeddings**:
    Unlike the synthetic task (where the association between `Alice` and `dog` is completely random), conversational intent extraction relies on semantic meaning. Words like *"write"*, *"create"*, *"make"*, and *"code"* map naturally to specific intents in the vector space, making the task significantly easier for a small 27.3M model to learn.
2.  **Robustness to Distractors**:
    Conversational filler (e.g., *"I dont know how to..."*, *"Hey, can you..."*, *"Oh and make sure..."*) is ignored during parameter slot-filling because the model learns to attend only to the key nouns and directives.
3.  **Perfect Stomach Isolation**:
    The Stomach (500M) never sees the user's conversational preamble. It receives a clean, structured JSON instruction, eliminating prompt-injection risks and keeping the core's context window extremely short and focused.

---

## 4. Implementation Steps

### Phase 1: Synthetic Dataset Generation (`cycles/prep_mouth_v3_data.py`)
Generate a dataset of 10,000 examples containing:
*   **Templates**: 15–20 templates for common C-Suite tasks (writing profiles, generating code, querying history, running calculations).
*   **Noisy Preamble/Postamble**: Add random conversational filler (e.g., *"please"*, *"if you don't mind"*, *"yo"*).
*   **Target JSON**: The exact parameter mapping.

### Phase 2: Training the Mouth v3 Model (`cycles/train_mouth_v3.py`)
*   Train the **27.3M RionTransformer** on this dataset.
*   Evaluate on a held-out test set of unseen phrasings and entities to measure intent classification accuracy and slot-filling F1-score.

### Phase 3: C-Suite Integration
*   Integrate the Mouth v3 model into the C-Suite simulation.
*   The Mouth parses the user input $\rightarrow$ writes the JSON payload to `workspace.json` $\rightarrow$ the Stomach reads the JSON and generates the output.
