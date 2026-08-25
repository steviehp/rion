---
type: reference
source: docs/plans/attention_leakage_and_prior_overwrite.md
---

# Attention Leakage, Blending, & Prior Overwrite Diagnosis

## 1. Executive Summary
During interactive testing of the Rion-500M RAG serving loop, we encountered three distinct cognitive failure modes related to attention routing and model capacity limits. This document logs each failure, the attempted mitigations, the results, and the final architectural solutions (such as **Pre-fill Injection** and **Topic-Shift Pruning**).

---

## 2. Failure Diagnostics & Solutions

### A. Context Contamination (Attention Leakage)
*   **Symptom**: In a multi-turn chat, when the user shifted the topic (e.g., from *Porsche* to *Ferrari* to *Ford*), the model mixed up their headquarters, founding years, and specifications (e.g., stating Ford was founded in 1947 in Stuttgart).
*   **Root Cause**: The model's self-attention heads are too weak to isolate the current retrieved context from the historical turns in the prompt, causing "attention leakage."
*   **Attempted Mitigation 1**: Simple substring matching on company names inside the history pruner.
    *   *Result*: **FAILED**. Short queries (e.g., `"ford?"`) or plurals (e.g., `"ferraris"`) did not match the long folder stems (e.g., `"ford-motor-company"`), failing to trigger the topic shift.
*   **Attempted Mitigation 2**: Tokenized name-part matching (`get_mentioned_companies` helper).
    *   *Result*: **SUCCESS**. Properly matches `"ford"` to `"ford-motor-company"` and `"ferraris"` to `"ferrari"`, successfully clearing the history on topic shifts.

### B. Greeting Echoing (History Leaking)
*   **Symptom**: When starting the chat with `"good morning"`, Rion responded politely. On the second turn (*"what is a 911?"*), Rion echoed the greeting *"Good morning! How can I help you today?"* instead of answering the question.
*   **Root Cause**: The model has a strong repetition bias. Seeing a generic greeting in its history causes the attention heads to lock onto it and repeat it.
*   **Solution**: **Filler Turn Pruning**. Only append a turn to the conversation history if it was factual (i.e., it retrieved vault context or matched vault keywords). Greeting and filler turns are processed but never saved to `history`.

### C. Attention Blending (Frankenstein Cars)
*   **Symptom**: When asking `"what is a porsche 911"`, the retriever fetched three files (2020 Premium, 2020 SE, and 2017 Platinum). Rion blended their specifications, creating a "Frankenstein" car (a 1.5L FWD CVT 911 with 610 hp).
*   **Root Cause**: The attention heads could not maintain boundaries between the three similar documents in the context.
*   **Attempted Mitigation**: Wrapping each chunk in `<document title="...">` tags and adding system prompt instructions.
    *   *Result*: **FAILED**. The model still blended them due to 500M capacity limits.
*   **Solution**: **Selective Retrieval (k=1)**. For general queries, we restrict the retriever to `k=1`. With only one document in the context, blending is physically impossible.

### D. Prior Probability Overwrite (Year/Trim Stripping)
*   **Symptom**: Even with `k=1`, when the retrieved text started with *"The 2020 Porsche 911 Premium is..."*, Rion generated *"Porsche 911 is..."*, stripping the year and trim.
*   **Root Cause**: The model's internal weights have a very high prior probability for the generic phrase *"Porsche 911 is"*, which overrides the retrieved text.
*   **Attempted Mitigation**: Adding a dummy few-shot example to the `SYSTEM_PROMPT` (e.g., showing Model X with `100hp, FWD`).
    *   *Result*: **FAILED (Few-Shot Contamination)**. The model copied the dummy values (`100hp, FWD`) from the example instead of using the real Porsche specs.
*   **Proposed Solution**: **Pre-fill Injection (Prefix Constraining)**. Extract the year and trim from the retrieved file name and pre-populate the assistant's response with `"According to the {year} {trim} model, the "`. This forces the model to start with the correct, grounded tokens.

---

## 3. Pre-fill Injection Flow

```
[User Query]
     │
     ▼
[CFO retrieves top file: "Porsche-911-Premium-2020.md"]
     │
     ▼
[CIO extracts: Year="2020", Trim="Premium"]
     │
     ▼
[Generate Pre-fill String: "According to the 2020 Premium model, the "]
     │
     ▼
[Initialize decoding loop with Pre-fill tokens] ──► Model generates remaining specs
```
