---
type: reference
source: docs/plans/architectural_brainstorming.md
---

# Architectural Brainstorming: Substrate, [[Concept-C-Suite-Architecture|C-Suite]], and Looping

This document organizes and critiques the key architectural ideas for [[Rion]], focusing on memory persistence, specialist division, and dynamic compute allocation.

---

## 1. Memory Persistence & Context Decay (Idea 1)
* **The Challenge**: Recurrent networks (like RNNs or SSMs) compress details into a single vector. While memory-efficient, they lose exact context (like names, numbers, or specific instructions) very quickly as the conversation goes on.
* **The Proposed Solution: Cold, Warm, and Hot Token Caching**:
  * Instead of relying on the recurrent state to memorize everything, we segment the context window into a hierarchical tier system that manages GPU VRAM, System RAM, and Local Disk dynamically.
  
### The Three-Tier Context System:
1. 🔥 **Hot Tokens (GPU VRAM - Active Cache)**:
   * **Location**: Active GPU memory cache.
   * **Contents**: The immediate active generation stream, the reasoning scratchpad, and the last 100–512 tokens.
   * **Retrieval Cost**: **0 ms (Instant)**.
2. 🌤️ **Warm Tokens (System RAM - Pre-computed KV-Cache)**:
   * **Location**: Host memory (RAM) or swap-ready cache.
   * **Contents**: System prompts, static subagent directives (CTO, CFO, CMO), and active workspace/[[FAISS-Obsidian-Integration]] notes loaded for the current task.
   * **Retrieval Cost**: **Low (PCIe bus transfer to VRAM without inference prefill cost)**.
3. ❄️ **Cold Tokens (Local Disk - Serialized Tensors / IDs)**:
   * **Location**: Disk / SSD stored as binary token IDs or pre-serialized Key-Value tensor files (`.kvc`).
   * **Contents**: Long-term chat logs, archival [[FAISS-Obsidian-Integration]] notes, and old, deactivated agent skills.
   * **Retrieval Cost**: **Higher (Disk read and conversion to Warm/Hot state)**.

### Key Mechanisms to Implement:
* **KV-Cache Serialization**: A custom Python/C++ pipeline that runs a document through the model once, extracts the Key-Value projection tensors, and writes them to a compact `.kvc` file on disk (Cold).
* **Hot-Loading Prefill**: Loading `.kvc` files directly into system RAM (Warm) and swapping them into the GPU's attention cache (Hot) when triggered, bypassing the prefill/decoding phase entirely.

---

## 2. Specialist Division: [[Concept-C-Suite-Architecture|C-Suite]] vs. [[Concept-Mixture-of-Experts|MoE]] (Idea 2)
* **The Challenge**: How do we specialized a tiny model for different tasks (writing, coding, database search) without bloating the weights?
* **The Solution (The [[Concept-C-Suite-Architecture|C-Suite]] Org Chart)**:
  * We use a single base model but run it in isolated threads with specialized roles (CTO, CFO, CMO).
  * They coordinate asynchronously using a hidden **Shared Project Board** (`.rion/internal/workspace.json`).
  * The CEO (Parent Model) acts as the moderator, handling the user interface and enforcing security boundaries (the NDA Sandbox) to prevent prompt injection or state confusion.
* **Key Tasks**:
  * Formulate the JSON schema for the project board.
  * Define the strict tool access boundaries for each role.

---

## 3. Dynamic Halting & Looping (Idea 3)
* **The Challenge**: How does the AI know *when* to loop and "think harder" about a task, and how do we train this capability without overcomplicating a small 250M model?
* **The Critique**: Teaching a small model to determine its own thinking depth (meta-cognition) is extremely difficult and prone to failure.
* **Proposed Mechanisms**:
  1. **Entropy-Gated Looping (Confidence-Triggered)**:
     * The system monitors the model's confidence (entropy) on token predictions.
     * If confidence is high, it outputs the token immediately.
     * If confidence drops below a threshold (indicating a difficult logical junction), the system automatically feeds the state back through the loop to let the model "ponder" before writing.
  2. **CEO-Dictated Depth (Parent Control)**:
     * The subagent does not decide when to loop. The CEO (Parent Model) evaluates the difficulty of the task up front and writes a parameter to the subagent's execution environment: `loop_count = 5`.
  3. **Token-Triggered Halt (Scratchpad)**:
     * The model is trained to output a special `<think>` token when it needs to write to an internal, hidden scratchpad. It loops and writes thoughts until it outputs a `<halt>` token, returning the final answer.
