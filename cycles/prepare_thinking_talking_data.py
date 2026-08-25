"""
prepare_thinking_talking_data.py -- Build the Thinking + Talking dataset for Qwen/RION.

Mixture:
  - 40% Thinking / CoT Traces (explicit <think>...</think> reasoning steps)
  - 35% Talking / Dialogue (natural multi-turn human conversation, no AI cliches)
  - 15% Deep Research & Multi-Hop RAG (grounded facts, context retrieval, citations)
  - 10% Structured Tool / JSON Function Calling (Crawl4AI scraping & search intents)

Outputs:
  data/sft_think_talk/train.jsonl
  data/sft_think_talk/val.jsonl
"""

import os
import sys
import json
import random
import argparse
from typing import List, Dict, Any

# Standard ChatML Template for Qwen & Rion
# <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n{think}\n</think>\n{response}<|im_end|>

SYSTEM_PROMPT = (
    "You are Rion, an advanced cognitive AI assistant. "
    "When solving complex problems, planning, or analyzing data, think carefully step-by-step "
    "inside <think>...</think> tags before delivering your concise, natural, and helpful response."
)

SAMPLE_THINKING_DATA = [
    {
        "user": "A company had a revenue of $120M in 2024. In 2025, revenue grew by 25%. In 2026, it decreased by 10%. What is the final 2026 revenue and overall growth from 2024?",
        "think": (
            "1. Identify initial revenue in 2024: $120M.\n"
            "2. Calculate 2025 revenue: $120M * (1 + 0.25) = $120M * 1.25 = $150M.\n"
            "3. Calculate 2026 revenue after 10% decrease: $150M * (1 - 0.10) = $150M * 0.90 = $135M.\n"
            "4. Compute overall percentage growth from 2024 to 2026: (($135M - $120M) / $120M) * 100% = ($15M / $120M) * 100% = 12.5%.\n"
            "5. Format final answer clearly with both numbers."
        ),
        "response": "In 2026, the company's revenue was **$135 million**, representing an overall net growth of **12.5%** compared to 2024."
    },
    {
        "user": "How should we coordinate the Mouth and CIO agents during an iterative multi-hop deep research cycle?",
        "think": (
            "1. Role definition:\n"
            "   - Mouth: Planner/Router. Decomposes user queries into sub-intents.\n"
            "   - CIO: Searcher/Scraper (using Crawl4AI) and semantic evaluator.\n"
            "2. Architecture flow:\n"
            "   - Step 1: Mouth analyzes user query, writes research plan JSON to blackboard.\n"
            "   - Step 2: CIO executes web/vault queries, scrapes content with Crawl4AI, evaluates gaps.\n"
            "   - Step 3: CIO returns synthesized chunk context or triggers a sub-query if confidence is low.\n"
            "3. Coordination mechanism: Asynchronous blackboard via workspace.json with memory-gated verification."
        ),
        "response": "The coordination follows a structured **Think-Search-Think** loop:\n1. **Mouth (Planner)** breaks down the user query into structured sub-intents and logs them to the project board.\n2. **CIO (Retriever)** executes search queries, renders pages with Crawl4AI, checks for semantic gaps, and retrieves additional hops if needed.\n3. **Stomach (Synthesizer)** consumes the curated facts to produce the cited final report."
    }
]

SAMPLE_TALKING_DATA = [
    {
        "user": "Hey, I've been staring at this bug for 3 hours and I'm losing my mind.",
        "think": "User is frustrated and fatigued from debugging. Needs empathetic, supportive, and calming response, then a clear offer to help systematically isolate the issue.",
        "response": "Take a deep breath and step away for five minutes if you need to—tunnel vision is real after three hours. Whenever you're ready, paste the error traceback or the unexpected behavior here, and we'll break it down together step by step."
    },
    {
        "user": "Can you explain what an eigenbasis is without using heavy math jargon?",
        "think": "Explain eigenbasis intuitively using the analogy of a coordinate grid aligned with the natural stretching directions of an object.",
        "response": "Imagine you're stretching a rubber sheet diagonally. If you use a regular square grid (horizontal and vertical), every point shifts in both X and Y at once. \n\nAn **eigenbasis** is simply rotating your grid so its axes point exactly along the directions of stretching. In that special coordinate system, the transformation becomes simple: each axis just stretches independently without mixing with the others."
    }
]

SAMPLE_RAG_DATA = [
    {
        "user": "Based on our project specs, what optimizer is used during Rion-2B growth?",
        "think": "Recall from specs: Rion-2B growth uses SOAP wrapped inside BAdam's BlockOptimizer for memory efficiency on single GPUs.",
        "response": "According to the Rion-2B growth specification, training uses **SOAP (Second-order Optimizer with Orthogonal Adaptive Preconditioners)** wrapped inside **BAdam's BlockOptimizer** to perform block-coordinate descent within 16 GB VRAM."
    }
]

SAMPLE_TOOL_DATA = [
    {
        "user": "Search for the latest benchmark results on SOAP optimizer vs AdamW.",
        "think": "The user wants a search query executed. Formulate structured tool call for the search engine.",
        "response": "```json\n{\n  \"action\": \"search_web\",\n  \"parameters\": {\n    \"query\": \"SOAP optimizer vs AdamW benchmark results Vyas 2024\"\n  }\n}\n```"
    }
]


def generate_dataset_mixture(output_dir: str, num_samples: int = 5000, val_split: float = 0.05):
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.jsonl")
    val_path = os.path.join(output_dir, "val.jsonl")

    samples = []
    
    # Weight distribution
    n_think = int(num_samples * 0.40)
    n_talk = int(num_samples * 0.35)
    n_rag = int(num_samples * 0.15)
    n_tool = num_samples - n_think - n_talk - n_rag

    for _ in range(n_think):
        base = random.choice(SAMPLE_THINKING_DATA)
        samples.append(base)

    for _ in range(n_talk):
        base = random.choice(SAMPLE_TALKING_DATA)
        samples.append(base)

    for _ in range(n_rag):
        base = random.choice(SAMPLE_RAG_DATA)
        samples.append(base)

    for _ in range(n_tool):
        base = random.choice(SAMPLE_TOOL_DATA)
        samples.append(base)

    random.shuffle(samples)

    split_idx = int(len(samples) * (1.0 - val_split))
    train_data = samples[:split_idx]
    val_data = samples[split_idx:]

    with open(train_path, "w", encoding="utf-8") as f:
        for ex in train_data:
            formatted = {
                "system": SYSTEM_PROMPT,
                "user": ex["user"],
                "think": ex["think"],
                "response": ex["response"],
                "text": f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{ex['user']}<|im_end|>\n<|im_start|>assistant\n<think>\n{ex['think']}\n</think>\n{ex['response']}<|im_end|>"
            }
            f.write(json.dumps(formatted) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for ex in val_data:
            formatted = {
                "system": SYSTEM_PROMPT,
                "user": ex["user"],
                "think": ex["think"],
                "response": ex["response"],
                "text": f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{ex['user']}<|im_end|>\n<|im_start|>assistant\n<think>\n{ex['think']}\n</think>\n{ex['response']}<|im_end|>"
            }
            f.write(json.dumps(formatted) + "\n")

    print(f"Dataset generated successfully:\n  Train: {len(train_data)} samples -> {train_path}\n  Val: {len(val_data)} samples -> {val_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/sft_think_talk", help="Output directory for jsonl datasets")
    parser.add_argument("--samples", type=int, default=1000, help="Number of samples to generate/pack")
    args = parser.parse_args()

    generate_dataset_mixture(args.output_dir, args.samples)
