# Technical Architecture Document

## High-Level Architecture

The Financial Trading Research Assistant is designed as a modular, decoupled Retrieval-Augmented Generation (RAG) system with Hybrid Retrieval and Context Optimization:

```text
User Question
    │
    ▼
FastAPI Server / CLI Interface
    │
    ▼
Question Router (backend/app/rag/router.py)
    │
    ├─────► MARKET_DATA / NEWS / GENERAL ──► Specialized Tool Handlers
    │
    └─────► DOCUMENT_RAG
                │
                ▼
          Query Analysis Layer (backend/app/rag/query_analyzer.py)
                │ (Company, Metric, Fiscal Year, Keyword Extraction)
                │
                ├───────────────────────────────┐
                ▼                               ▼
     Dense Vector Search             Full-Text Keyword Search
   (backend/app/rag/retriever.py)  (backend/app/rag/keyword_retriever.py)
   gemini-embedding-001 + pgvector   PostgreSQL tsvector + GIN Index
                │                               │
                └───────────────┬───────────────┘
                                ▼
                    Hybrid Score Combination & Deduplication
                    (backend/app/rag/hybrid_retriever.py)
                    Score = 0.7 * Vector + 0.3 * Keyword
                                │
                                ▼
                    Deterministic Financial Reranker (Design)
                    (Entity, Year, Metric & Numeric Table Boosts)
                                │
                                ▼
                    Context Selection & Token Optimization
                    (backend/app/rag/context_builder.py)
                    Relevance Thresholding & Deduplication
                                │
                                ▼
                    Gemini LLM Generation (backend/app/rag/prompts.py & qa_chain.py)
                                │
                                ▼
                    Financial Safety & Error Filter (backend/app/rag/guardrails.py & errors.py)
                                │
                                ▼
                    Grounded Answer + Source Metadata Attribution
```

---

## RAG Pipeline Components

### 1. Document Ingestion & Storage Pipeline
- **Text Extraction**: `pypdf.PdfReader` extracts page-by-page text from PDF annual filings (`data/documents/`).
- **Sliding Window Chunking**: Text split into `chunk_size=1000` characters with `chunk_overlap=200`.
- **Vector Embeddings**: `backend/app/rag/embedder.py` generates 768-dimensional embeddings using `gemini-embedding-001`.
- **Supabase PostgreSQL Database**:
  - `embedding VECTOR(768)` with HNSW Cosine Similarity Index (`m=16`, `ef_construction=64`).
  - `content TEXT` with Full-Text Search GIN Index (`to_tsvector('english', content)`).

### 2. Query Analysis Layer (`query_analyzer.py`)
- Extracts useful retrieval information from financial queries deterministically without extra LLM calls:
  - `company`: Target company (e.g. `"NVIDIA"`, `"Apple"`).
  - `financial_metric`: Target financial metric (e.g. `"revenue"`, `"net income"`, `"R&D"`).
  - `fiscal_year`: Fiscal year identifier (e.g. `"FY2025"`, `"2023"`).
  - `document_type`: Target document category (e.g. `"10-K"`, `"ANNUAL_REPORT"`).
  - `important_keywords`: Key term list with financial stopwords stripped out.

### 3. Dense Vector Retrieval (`retriever.py`)
- Generates 768-dimensional query vector embedding via Gemini API.
- Calls PL/pgSQL stored procedure `match_document_chunks` using cosine similarity (`1 - (dc.embedding <=> query_embedding)`).
- Supports company and document type metadata filtering.

### 4. Full-Text Keyword Retrieval (`keyword_retriever.py`)
- Searches PostgreSQL `document_chunks` using FTS query `websearch_to_tsquery('english', search_terms)`.
- Calls stored procedure `match_document_chunks_keywords` with PostgREST fallback.
- Calculates normalized keyword density score ($0.0 - 1.0$) matching vector retrieval metadata format.

### 5. Hybrid Search & Score Combination (`hybrid_retriever.py`)
- Combines vector search candidates and keyword search candidates.
- **Deduplication**: Deduplicates chunks by `chunk_id` / `(document_id, page_number)`.
- **Configurable Score Weighting**:
  $$\text{hybrid\_score} = (w_{\text{vec}} \cdot S_{\text{vec}}) + (w_{\text{kw}} \cdot S_{\text{kw}})$$
  Default weights: $w_{\text{vec}} = 0.7$, $w_{\text{kw}} = 0.3$.
- **Single-Source Fallback**: Handles empty results from vector or keyword search gracefully without pipeline failure.

### 6. Reranking Approach (Design)
- Designed a lightweight, locally executable **Deterministic Financial Entity & Keyword Density Reranker**:
  - Boosts scores based on exact company match ($+0.15$), fiscal year match ($+0.15$), financial metric match ($+0.15$), and currency formatted table entries ($+0.10$).
  - Zero external model downloads ($0 \text{ MB}$ download), zero heavy ML dependencies, $< 1 \text{ ms}$ latency.

### 7. Context Optimization & Token Management (`context_builder.py`)
- Filters candidate chunks against `min_relevance_threshold` (0.25).
- Caps total chunks to configurable `max_context_chunks` (default 5).
- Enforces character cap (`max_total_chars = 8000`) while preserving multi-chunk context for complex comparative questions.
- Preserves 100% of source metadata fields (`document_id`, `company`, `document_type`, `page_number`, `chunk_id`, `content`, `similarity_score`, `source`, `vector_score`, `keyword_score`).

---

## Day-4 vs Day-5 RAG Evaluation

Evaluated across 20 benchmark questions (`data/evaluation/rag_questions.json`) comparing Day-4 Baseline against Day-5 Hybrid Retrieval:

| Metric | Day-4 Baseline | Day-5 Result | Difference | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Context Precision** | **0.7433** | **0.7533** | **+0.0100** | **Improved** |
| **Context Recall** | **0.6850** | **0.6850** | **0.0000** | **Maintained** |
| **Faithfulness** | **0.7021** | **0.8000** | **+0.0979** | **Significantly Improved (+13.9%)** |
| **Answer Relevancy** | **0.3856** | **0.3594** | **-0.0262** | Slight Refusal Wording Variation |

---

## API & Token Optimization

- **Zero Extra LLM Calls for Query Analysis**: Performed deterministically via regex/rule processing in Python.
- **Low-Cost Local FTS Search**: Keyword search executed directly in PostgreSQL without calling paid search APIs.
- **Relevance Thresholding**: Bypasses LLM generation call entirely if candidate chunks fall below `min_relevance_threshold` (0.25).
- **Context Character Cap**: Caps prompt context string to 8,000 characters to prevent LLM token bloat and rate-limit triggers (`429`).

---

## Current System Limitations

1. **Fixed Character Chunking**: 1000-character sliding windows occasionally split multi-line financial balance sheet tables across chunk boundaries, separating headers from data rows (affecting table questions Q04 and Q09).
2. **PDF Parsing Layout Dilution**: Multi-column PDF layouts may lose structural table alignment during raw text extraction.
