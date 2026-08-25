---
type: reference
source: docs/plans/deep_research_architecture.md
---

# [[Rion]] Deep Research: Multi-Agent Search & Knowledge Integration Plan

## 1. Executive Summary
This document outlines the architectural design for introducing a **Deep Research** capability into the Rion cognitive architecture. Moving beyond traditional, single-pass [[Concept-Retrieval-Augmented-Generation|Retrieval-Augmented Generation]] ([[Concept-Retrieval-Augmented-Generation|RAG]]), Rion Deep Research implements an iterative **"Think-Search-Think"** loop. By leveraging a multi-agent workflow (Mouth, CIO, and Stomach), the system autonomously plans research, executes multi-hop web and vault searches, filters out noise, and synthesizes findings into a structured, fact-grounded knowledge base.

---

## 2. Industry Case Studies & Architecture

### A. [[OpenAI]] Deep Research ("Think-Search-Think")
*   **Workflow**: Employs o3-class reasoning models to maintain long chains of thought. It decomposes a query into a structured research plan, executes parallel searches, reads the full text of scraped pages, identifies information gaps, and backtracks/refines queries iteratively.
*   **Knowledge Integration**: Uses a combination of in-context synthesis (digested briefings) and agentic tool calls (MCP file search) to bridge web-scale data and private files.

### B. [[Perplexity-AI|Perplexity]] Pro & Perplexity Computer
*   **Search as Code (SaC)**: Exposes search primitives (deduplication, filtering, ranking) as code. The agent writes and executes code in a secure sandbox to orchestrate complex, multi-pass retrieval.
*   **Citation Gauntlet**: Implements a multi-stage pipeline (BM25 + dense embeddings) and a five-gate check evaluating semantic relevance, freshness, and authority before citing a source.
*   **Model Routing**: Routes specialized sub-tasks (e.g., math, translation, coding) across 20+ frontier models.

---

## 3. Rion Deep Research Architecture

Rion Deep Research divides the research, retrieval, and synthesis tasks across our [[Concept-C-Suite-Architecture|C-Suite]] agents, utilizing the **Mouth-Stomach** partition:

```
[User Query] 
     │
     ▼
[Mouth (Planner)] ──► Decomposes query, extracts intent & parameters
     │
     ▼
[CIO (Retriever)] ──► Iteratively queries Web & Vault, scrapes pages
     │
     ▼
[Session Vector DB] ─► Chunk-embeds scraped text on-the-fly
     │
     ▼
[Stomach (Stomach)] ──► Reads clean context & generates cited report
```

### A. The Mouth (Planner & Router)
*   **Role**: Ingests the raw, conversational user query and extracts the core research intent and key entities (using our keyword-filtering normalizer).
*   **Output**: Writes a structured research plan (in JSON format) to the Unified Project Board (`workspace.json`).

### B. The CIO (Chief Information Officer)
*   **Role**: Reads the research plan from the board and executes the search.
*   **Scraping Layer (Crawl4AI)**: Rather than using raw HTML scrapers, the CIO will integrate **Crawl4AI** as its primary scraping engine. 
    *   *Why Crawl4AI*: It runs Playwright in the background to render JavaScript-heavy pages, bypasses bot detection, and formats web pages into clean, LLM-ready **Markdown** or structured **JSON**, saving massive token space.
*   **Multi-Hop Loop**:
    1. Queries the SearXNG JSON API and local vault index.
    2. Uses **Crawl4AI** to scrape the full text of the top matching web pages.
    3. Analyzes the scraped text for semantic relevance.
    4. Identifies gaps in the information and generates refined sub-queries, looping until the research goals are satisfied.

### C. The Stomach (Reasoning & Synthesis)
*   **Role**: Ingests the clean, digested facts compiled by the CIO.
*   **Output**: Generates the final, citation-rich markdown report (formatted with [[FAISS-Obsidian-Integration|Obsidian]] WikiLinks) and saves it to the vault.

---

## 4. Visual GUI Automation (Future Path)
While Microsoft's **OmniParser** is highly regarded in the industry for screen parsing, it is designed for Vision-Language Models (VLMs) doing visual GUI desktop automation (translating screenshots into click/type coordinates). Since Rion is a local, text-only model running on edge hardware, visual screen parsing is out of scope. We will prioritize text-based crawling via Crawl4AI, but retain OmniParser in the roadmap for future multimodal versions of Rion.

---

## 5. Synthesis & Formatting Pipeline (Crawl4AI to Template)
To prevent raw, noisy web scraping from polluting the vault, all scraped data passes through a template-driven synthesis pipeline:
1.  **Scraping**: The CIO retrieves the raw, cleaned Markdown from Crawl4AI.
2.  **Target Template Selection**: The CIO identifies the category (e.g., Car, Company) and fetches the corresponding template from `16-Templates/` (e.g., `Template-Car-Profile.md`).
3.  **Synthesis (Stomach)**: The Stomach is prompted to fill out the template using the raw scrape. It extracts key parameters into the YAML frontmatter, formats sections, and wraps entities in `[[WikiLinks]]`.
4.  **Auto-Linking**: Rion's auto-linker runs over the generated text to ensure all key terms are bidirectionally connected before saving.

---

## 6. Match-or-Merge Gate (Deduplication & Enrichment)
To prevent duplicate files (e.g., creating a new `LaFerrari.md` when `Ferrari-LaFerrari-Base-2015.md` already exists), the CIO runs a **Match-or-Merge** check before writing:

```
[New Scraped Entity: "LaFerrari"]
              │
              ▼
    [CIO Vocabulary Check] ──(Fuzzy Match > 0.8?)
              │
      ┌───────┴───────┐
     YES              NO
      │               │
      ▼               ▼
  [MERGE]          [CREATE]
Merge new facts  Create a new
into existing    .md file using
note             the template
```

*   **Fuzzy Matching**: The CIO uses `difflib.get_close_matches` to match the scraped subject against the vault's active vocabulary (cutoff = 0.8).
*   **The CREATE Path**: If no match is found, a new note is generated via the Synthesis Pipeline.
*   **The MERGE Path**: If a match is found, the CIO does not overwrite the file. Instead, the Stomach is prompted to merge the new facts into the existing note (updating empty YAML fields, adding new specifications, and preserving all existing text and links).

---

## 7. Knowledge Integration Strategies

To incorporate new findings into Rion's active knowledge base during a research session, the system will employ three complementary strategies:

### 1. In-Context Briefings (Short-Term Memory)
*   The CIO summarizes scraped pages into a highly dense, bulleted "fact sheet."
*   This fact sheet is injected directly into the `### Context:` block of the Stomach's prompt, ensuring the reasoning model has immediate access to the data.

### 2. Dynamic Session Vector DB (Medium-Term Memory)
*   For large-scale research tasks, the CIO chunks and embeds the scraped web pages in real time using `all-MiniLM-L6-v2`.
*   These embeddings are stored in a temporary, session-specific in-memory [[Concept-Vector-Database|vector database]].
*   The Stomach queries this temporary database dynamically during generation, keeping its active context window short and preventing attention drift.

### 3. Structured State Serialization (Structured Memory)
*   The CIO extracts key-value parameters (e.g., specs, dates, relationships) and writes them directly to the `cio_variables` section of `workspace.json`.
*   The Stomach reads these variables as ground-truth parameters, ensuring 100% numerical and factual accuracy during code generation or profiling.

---

## 8. Implementation Roadmap

*   **Phase 1: Web Search & Scraper Tooling**
    *   Integrate the **SearXNG** metasearch engine by querying its local or public JSON API (`/search?q={query}&format=json`) to retrieve high-quality search result URLs.
    *   Integrate **Crawl4AI** as the asynchronous scraping engine to fetch and clean the text from those URLs.
    *   Expose these tools to the CIO agent as executable python functions.
*   **Phase 2: Match-or-Merge & Synthesis Engine**
    *   Implement the `difflib` fuzzy matching check in the CIO.
    *   Write the Stomach merge/synthesis prompts and test them on raw scrapes.
*   **Phase 3: Agentic Iteration Loop**
    *   Implement the loop in the CIO where it evaluates scraped text, identifies missing information, and refines its queries.
*   **Phase 4: Session Vector DB Integration**
    *   Build the in-memory vector store for session-specific web chunks, allowing RAG retrieval over live-scraped web data.
