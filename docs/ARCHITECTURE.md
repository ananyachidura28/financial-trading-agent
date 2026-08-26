# Technical Architecture Document

## High-Level Architecture

The **Financial Trading Research Assistant** is designed as a modular, decoupled agentic Retrieval-Augmented Generation (RAG) system with Hybrid Retrieval, Provider-Independent Tools, Evidence Verification, and Citation Auditing:

```text
User Question
    │
    ▼
FastAPI Server / CLI Interface
    │
    ▼
Financial Safety Input Guardrails (backend/app/rag/guardrails.py)
    │ (Intercepts Trade Execution & Advice Requests)
    │
    ▼
Conversational Context Reformulator (backend/app/rag/conversation.py)
    │ (Resolves Follow-Up Entity References e.g., "NVIDIA" -> "What about news?")
    │
    ▼
Research Planner (backend/app/agent/planner.py)
    │ (Formulates Structured ResearchPlan Selecting Minimal Tools)
    │
    ├───────────────────────────┼───────────────────────────┐
    ▼                           ▼                           ▼
financial_rag Tool          market_data Tool            news Tool
(backend/app/tools/)        (backend/app/tools/)        (backend/app/tools/)
Supabase Hybrid Search      Finnhub Stock Quote API     NewsAPI Headlines
    │                           │                           │
    └───────────────────────────┼───────────────────────────┘
                                ▼
                    Evidence Collection Layer (backend/app/agent/evidence.py)
                    (Converts Tool Observations into Structured EvidenceRecords)
                                │
                                ▼
                    Evidence Verification Layer (backend/app/agent/verifier.py)
                    (Deterministic Claim Numerical Audit against Evidence)
                                │
                                ▼
                    7-Section Answer Synthesis (backend/app/agent/synthesizer.py)
                    (Formats Grounded Gemini Report with Non-Advisory Disclaimer)
                                │
                                ▼
                    Citation Verification Layer (backend/app/agent/citation_verifier.py)
                    (Audits Document IDs, Page Numbers, Tickers & News URLs)
                                │
                                ▼
                    Audited Grounded Research Report + Sources
```

---

## Agentic Subsystem Components (`backend/app/agent/`)

### 1. Research Agent Orchestrator (`agent.py`)
- Manages the research loop: `Guardrails -> Reformulate -> Planner -> Tool Loop -> Evidence Collection -> Evidence Verification -> Answer Synthesis -> Citation Verification`.
- Maintains request-isolated `ResearchAgentState` containing zero secrets or API keys.
- Instruments `AgentPerformanceTracker` measuring LLM calls, embedding calls, external API calls, retrieval ops, context size, and wall-clock execution time (`AgentPerformanceMetrics`).

### 2. Provider-Independent Agent Tools (`backend/app/tools/`)
- Abstracted under `BaseTool` interface:
  - `financial_rag`: Executes Supabase Hybrid Search (pgvector + FTS) returning SEC filing disclosures and metadata.
  - `market_data`: Calls Finnhub API for real-time stock price metrics with mock baseline fallback.
  - `news`: Calls NewsAPI for financial news headlines with mock baseline fallback.

### 3. Research Planner (`planner.py`)
- Analyzes user query intent and constructs a Pydantic `ResearchPlan`:
  - `objective`: High-level research goal.
  - `planned_tools`: Ordered list of `PlannedToolCall` objects detailing `tool_name`, `purpose`, and `parameters`.
  - Avoids unnecessary tool calls (e.g. single-intent document questions invoke only `financial_rag`).

### 4. Structured Agent State (`state.py`)
- Pydantic model `ResearchAgentState` managing request lifecycle:
  - Tracks `task_id`, `original_question`, `normalized_question`, `research_plan`, `executed_tools`, `tool_results`, `evidence`, `remaining_tasks`, `final_answer`.
  - Enforces `max_iterations = 5` cap to prevent infinite loops.

### 5. Evidence Collection Layer (`evidence.py`)
- Converts raw `ToolResult` observations into typed `EvidenceRecord`s.
- Preserves rich metadata: `source`, `source_type` (`"document"`, `"market_data"`, `"news"`), `timestamp`, `page_number`, `url`, `tool_name`.
- Eliminates duplicate evidence while preserving metadata integrity.

### 6. Evidence Verification Layer (`verifier.py`)
- Audits numerical claims ($X, Y%) in draft answers against collected `EvidenceRecord`s deterministically.
- Flags unbacked numerical claims with `*(Note: Unverified against collected evidence)*` without incurring extra LLM calls.

### 7. Answer Synthesis Layer (`synthesizer.py`)
- Formats grounded reports into 7 standard sections:
  1. `### Executive Summary`
  2. `### Financial Information`
  3. `### Market Information`
  4. `### Recent News`
  5. `### Key Observations`
  6. `### Limitations & Uncertainty`
  7. `### Sources`
- Appends mandatory non-advisory financial compliance disclaimers.

### 8. Citation Verification Layer (`citation_verifier.py`)
- Audits `### Sources` section against retrieved tool metadata:
  - Document citations matched against RAG `document_id` and `page_number`.
  - Market citations matched against provider tickers.
  - News citations matched against news publishers and URLs.
- Strips hallucinated web URLs or unbacked citations, replacing them with `* None`.

---

## Core RAG & Hybrid Retrieval Components (`backend/app/rag/`)

### 1. Document Ingestion Pipeline (`ingest.py`)
- **Text Extraction**: `pypdf.PdfReader` extracts page-by-page text from PDF annual filings (`data/documents/`).
- **Sliding Window Chunking**: Text split into `chunk_size=1000` characters with `chunk_overlap=200`.
- **Vector Embeddings**: `embedder.py` generates 768-dimensional embeddings using `gemini-embedding-001`.
- **Supabase PostgreSQL Database**:
  - `embedding VECTOR(768)` with HNSW Cosine Index (`vector_cosine_ops`).
  - `content TEXT` with Full-Text Search GIN Index (`to_tsvector('english', content)`).

### 2. Query Analysis Layer (`query_analyzer.py`)
- Extracts entity, fiscal year, metric, and keyword metadata deterministically without extra LLM calls.

### 3. Hybrid Search Combination (`hybrid_retriever.py`)
- Blends vector cosine similarity search ($0.7$) with PostgreSQL Full-Text Keyword Search ($0.3$).
- Single-source fallback handling prevents pipeline errors if keyword or vector search returns empty.

### 4. Context Optimization & Token Management (`context_builder.py`)
- Filters candidate chunks below relevance threshold ($0.25$).
- Caps max context chunks ($5$) and total context characters ($8000$ chars).

---

## Financial Safety & Security Architecture

1. **Input Safety Interception**: Intercepts real trade ordering, brokerage connection, guaranteed returns, or buy/sell advice before tool execution.
2. **Log Secret Redaction**: `sanitize_log_message()` masks sensitive API keys (`GEMINI_API_KEY`, `FINNHUB_API_KEY`, `SUPABASE_KEY`) in logs and exception tracebacks.
3. **Metric Safety**: `AgentPerformanceMetrics.to_safe_dict()` guarantees zero sensitive tokens or secrets exist in serialized metrics.
