---
type: reference
source: docs/plans/repetition_and_eos_diagnosis.md
---

# Repetition Loops and EOS Token Generation: Diagnosis & Mitigation Plan

## 1. Executive Summary
During interactive testing of the **[[Rion]]-500M-[[Concept-Retrieval-Augmented-Generation|RAG]]** model using the `run_rag.py` CLI, the model exhibited two classical failure modes of small-scale language models:
1. **Infinite Repetition Loops**: Getting locked into repeating phrases (e.g., *"It is a convertible and a [[Car]]. It is a convertible and a [[Car]]..."*).
2. **Failure to Emit EOS**: Failing to generate the End-of-Sequence (`<eos>`) token, causing the model to continue generating meaningless text until hitting the hard limit of `max_new_tokens=200`.

This document diagnoses the root causes of these behaviors across the tokenization, sampling, and training layers, and outlines a comprehensive plan for mitigation.

---

## 2. Root Cause Analysis

### A. The [[Concept-Self-Attention|Self-Attention]] "Echoing Trap" (Inference Layer)
The primary cause of the infinite repetition loop is the self-reinforcing nature of the [[Concept-Self-Attention|self-attention]] mechanism, combined with low-temperature decoding:
- **Mechanism**: When a transformer generates a phrase, those tokens are appended to its own context. In subsequent steps, the [[Concept-Self-Attention|self-attention]] heads attend to this immediate past. 
- **Deterministic Bias**: At a low temperature (e.g., `temp=0.3` by default), the token selection is highly deterministic. If a phrase is generated once, the attention weights bias the probability distribution to make the next tokens of that same phrase highly likely.
- **The Loop**: Once a repeating pattern is established in the context, the model's pattern-matching capability overrides its semantic reasoning. The most mathematically probable continuation of a repeating sequence is the sequence itself, locking the model in a loop.

### B. Tokenizer & Special Token Representation (Tokenization Layer)
[[Rion]] uses a custom SentencePiece tokenizer adapted from the TinyStories dataset.
- **No Control Tokens**: Unlike ChatML-style tokenizers, this tokenizer does not have reserved special tokens like `<|im_end|>` or `<|endoftext|>`. It relies on the default SentencePiece `</s>` (token ID `2`) as its End-of-Sequence (EOS) marker.
- **Literal vs. Control Split**: If the fine-tuning training dataset represented `</s>` as raw characters, the tokenizer would encode it as a sequence of individual subwords (`<`, `/`, `s`, `>`) instead of the single control token ID `2`. During inference, if the model predicts the literal text `</s>`, the generation loop (which checks for the integer `EOS_ID = 2`) will not terminate.

### C. Training Loss Masking & Convergence (Training Layer)
Emitting the EOS token is a high-level semantic behavior learned during the latter stages of fine-tuning.
- **Loss Masking**: During [[Concept-Retrieval-Augmented-Generation|RAG]] fine-tuning, the cross-entropy loss is typically calculated only on the assistant's response tokens. If the training script incorrectly masked out the EOS token (e.g., by setting its target label to `-100` to ignore it in the loss calculation), the model would receive no gradient signal telling it to predict `</s>` when a thought is complete.
- **Underfitting**: Smaller models (500M and below) require more training epochs to confidently predict the EOS token. If the model has not fully converged, the probability of the EOS token will remain low, allowing other tokens to dominate the distribution.

### D. Prompt Format Distribution Shift (Context Layer)
Language models are highly sensitive to prompt structure.
- **Formatting Mismatch**: During training, the turns are formatted as:
  ```markdown
  ### Assistant:
  {answer}</s>
  ```
- If the inference CLI introduces a distribution shift—such as omitting the trailing newline after `### Assistant:`, or failing to append the `</s>` token when reconstructing the conversation history—the model's attention maps will drift, leading to degenerate outputs.

---

## 3. Mitigation & Resolution Plan

### Phase 1: Inference-Level Adjustments (Immediate)

#### 1. Repetition Penalty implementation
Modify the `sample()` function in `run_rag.py` (for both standard and tool-aware streams) to apply a multiplicative repetition penalty (e.g., `1.15` or `1.2`):
- For any token ID that has already been generated in the current turn, divide its logit by the penalty factor (if positive) or multiply it (if negative).
- This breaks the self-attention loop, forcing the model to select new tokens and allowing it to naturally progress to its EOS token.

#### 2. Temperature and Top-P (Nucleus) Tuning
- Increase the default temperature to `0.6` or `0.7` for general chat, while keeping a lower temperature (`0.3`) specifically for strict RAG retrieval tasks.
- Enable Top-P (Nucleus) sampling (e.g., `top_p=0.9` or `0.95`) to truncate the long tail of low-probability tokens, introducing semantic variety without causing hallucinations.

---

### Phase 2: Training-Level Validation (Next Training Cycle)

#### 1. Verify Target Labels in `cycles/finetune_rag.py`
Inspect the fine-tuning script to ensure that:
- The physical token ID `2` (`</s>`) is appended to the end of every assistant response in the training tensors.
- The target mask for the loss calculation includes the EOS token (its target label is `2`, not `-100`), ensuring the model is penalized during training if it fails to predict when to stop.

#### 2. Prompt History Reconstruction
Ensure that when `run_rag.py` builds the prompt history, it appends the actual EOS token ID `2` at the end of each past assistant turn, matching the exact sequence of tokens the model saw during training.

---

## 4. Advanced Parser & Sampler Enhancements

To further assist the model with stopping and preventing runaway generation, we can implement the following advanced guardrails in the inference engine (`run_rag.py`):

### A. N-Gram Repetition Detector (Early Stopping Parser)
- **Concept**: A real-time text scanner that monitors n-gram repetition.
- **Mechanism**: If a sequence of $N$ words (e.g., $N=3$, such as *"and a car"*) is repeated $M$ times consecutively (e.g., $M=3$), the generation loop is terminated immediately.
- **Benefit**: Protects CPU cycles on edge hardware by stopping degenerate loops within 10–15 tokens.

### B. Length-Based EOS Logit Boosting (Exponential Decay)
- **Concept**: Artificially increasing the probability of the `<eos>` token as the response length grows.
- **Mechanism**: After a target length threshold (e.g., 100 tokens), we add a small, exponentially increasing value to the logit of `EOS_ID` (ID `2`) at each subsequent step:
  $$\text{logit}(\text{EOS}) \leftarrow \text{logit}(\text{EOS}) + \alpha \times (\text{current\_length} - \text{target\_length})$$
- **Benefit**: Guarantees the model wraps up its response naturally and emits `<eos>` before hitting the hard token limit.

### C. Punctuation-Based EOS Biasing
- **Concept**: Punctuation-based thought completion bias.
- **Mechanism**: When the model outputs a sentence-ending punctuation mark (`.`, `?`, `!`), we temporarily apply a small boost to the `EOS_ID` logit on the next step.
- **Benefit**: Encourages the model to stop at natural sentence boundaries.

### D. Stop-Token ID Matching (Token-Level Stopping)
- **Concept**: Low-level token stream matching for stop strings.
- **Mechanism**: Pre-encode the stop strings (like `### User:`) into their exact token ID sequences and check the raw token stream at each step.
- **Benefit**: Faster than text-based matching and prevents printing partial turn-marker characters (like `#`) to the screen.
