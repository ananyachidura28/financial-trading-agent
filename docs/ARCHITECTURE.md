# Technical Architecture Document

## High-Level Architecture

The Financial Trading Research Assistant is designed as a modular, decoupled Retrieval-Augmented Generation (RAG) system:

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
          Query Embedder (backend/app/rag/embedder.py)
                │
                ▼
          Supabase pgvector Similarity Search (backend/app/rag/retriever.py)
                │
                ▼
          Context & Source Extractor (backend/app/rag/qa_chain.py)
                │
                ▼
          Gemini LLM Generation (backend/app/rag/prompts.py)
                │
                ▼
          Financial Safety & Error Filter (backend/app/rag/guardrails.py & errors.py)
                │
                ▼
          Grounded Answer + Source Metadata Attribution
```

---

## RAG Pipeline

```text
PDF Document Filings
    │
    ▼
Text Extraction (pypdf)
    │
    ▼
Sliding Window Text Chunking (1000 chars, overlap 200)
    │
    ▼
Embedding Generation (gemini-embedding-001, 768 dims)
    │
    ▼
Supabase pgvector Storage (document_chunks table, HNSW cosine index)
    │
    ▼
Vector Similarity Search (match_document_chunks RPC function)
    │
    ▼
Relevant Context Chunks Filtered (similarity_threshold = 0.30)
    │
    ▼
Gemini LLM Prompt Synthesis (gemini-3.6-flash)
    │
    ▼
Structured Answer (Answer, Evidence, Sources, Limitations)
```

---

## Data Flow

1. **Ingestion Flow**:
   - `backend/app/rag/ingest.py` reads PDF filings from `data/documents/`.
   - Text extracted using `pypdf.PdfReader` per page.
   - Text split into chunks of `chunk_size=1000` characters with `chunk_overlap=200`.
   - Embeddings generated via `backend/app/rag/embedder.py` using `gemini-embedding-001` (768 output dimensions).
   - Inserted into Supabase `document_chunks` table with metadata (`company`, `document_id`, `document_type`, `page_number`, `chunk_id`, `source`, `embedding`).

2. **Query Processing & Retrieval Flow**:
   - User inputs natural language query.
   - `backend/app/rag/router.py` classifies intent (`DOCUMENT_RAG`, `MARKET_DATA`, `NEWS`, `GENERAL`).
   - If query is part of a conversation, `backend/app/rag/conversation.py` reformulates follow-up queries into standalone search strings using recent history.
   - Query embedded into a 768-dimensional vector.
   - `retrieve_relevant_chunks()` executes Supabase RPC function `match_document_chunks(query_embedding, match_threshold, match_count, filter_company, filter_document_type)`.
   - Retrieved chunks ordered deterministically by `-similarity_score`, `chunk_id`, `document_id`.

3. **Grounded Synthesis & Safety Flow**:
   - Chunks checked against `relevance_threshold` (0.30). If top score $< 0.30$, pipeline returns insufficient context notice without calling Gemini LLM.
   - Grounded RAG prompt built using `FINANCIAL_RAG_SYSTEM_PROMPT` in `backend/app/rag/prompts.py`.
   - `gemini-3.6-flash` generates structured response.
   - Response validated via `validate_answer_guardrails()`.
   - Log output scrubbed for API key secrets via `sanitize_log_message()`.

---

## Database Schema (Supabase PostgreSQL)

Defined in `backend/app/rag/schema.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    chunk_id TEXT UNIQUE NOT NULL,
    document_id TEXT NOT NULL,
    source TEXT NOT NULL,
    company TEXT NOT NULL,
    document_type TEXT NOT NULL DEFAULT 'Financial Report',
    page_number INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(768) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- HNSW Cosine Similarity Index
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding 
ON public.document_chunks 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

---

## Safety Layer Architecture

Implemented in `backend/app/rag/guardrails.py`:
* **Input Interception**: Regex pattern matching identifies:
  - Personalized investment advice requests (*"Should I buy NVDA?"*)
  - Guaranteed return claims (*"Can you guarantee a 20% profit?"*)
  - Speculative price target forecasts (*"Predict target price"*).
* **Output Post-Processing**: `validate_answer_guardrails()` inspects generated LLM text and appends educational disclaimers if required.

---

## Error Handling & Security Architecture

Implemented in `backend/app/rag/errors.py`:
* **Custom Exception Hierarchy**: `FinancialRAGError`, `ConfigurationError`, `EmbeddingError`, `RetrievalError`, `LLMGenerationError`.
* **Secret Scrubbing**: `sanitize_log_message()` scrubs Gemini API keys (`AIzaSy...`), Supabase JWT tokens (`eyJh...`), and service secrets before writing to logs.
* **Safe User Formatting**: `format_user_error_message()` converts technical stack traces and database errors into clean, polite markdown user notices.

---

## Automated Testing Architecture

Implemented across 18 test modules in `tests/`:
* Unit testing for configuration, embedding generation, prompt formatting, router classification, conversation reformulation, guardrails, and error sanitization.
* Mocked E2E tests verifying complete pipeline execution without external API dependencies.
* Live integration tests verifying real Supabase pgvector retrieval and Gemini LLM answer generation.
