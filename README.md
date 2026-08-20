# Financial Trading Research Assistant

> **Disclaimer**: This application is an objective AI-powered **financial research and document analysis assistant**. It is **NOT** an autonomous real-money trading system and does **NOT** provide personalized investment advice, stock recommendation signals, or guaranteed returns.

---

## Overview

The **Financial Trading Research Assistant** is a Retrieval-Augmented Generation (RAG) system built to parse, index, search, and synthesize factual evidence from corporate financial filings (such as annual reports and Form 10-Ks).

By pairing vector similarity search (Supabase `pgvector`) with Google Gemini AI models (`gemini-embedding-001` and `gemini-3.6-flash`), the system provides grounded answers accompanied by explicit metadata source attribution (Company, Document ID, Document Type, Page Number, Chunk ID).

---

## Problem Statement

Financial research presents several key challenges:
1. **Voluminous Reports**: Corporate 10-K filings and annual reports span hundreds of pages, making manual data extraction tedious and time-consuming.
2. **LLM Hallucinations**: Generic AI models often invent financial figures, confuse fiscal years, or fabricate citations when asked about company earnings.
3. **Lack of Verifiable Sources**: Analyst teams require strict, audit-ready source attribution linking every claim directly back to specific document pages.
4. **Regulatory Risk**: Providing unvalidated stock tips or guaranteed return claims introduces severe compliance risks.

---

## Solution

The system addresses these problems through a disciplined RAG pipeline:
* **PDF Extraction & Chunking**: Parses financial filings (`pypdf`) into overlapping text chunks (`chunk_size=1000`, `chunk_overlap=200`) while preserving metadata.
* **Vector Embeddings**: Generates 768-dimensional embeddings using `gemini-embedding-001`.
* **Database & Indexing**: Stores chunks in a PostgreSQL Supabase database with an HNSW cosine index (`vector_cosine_ops`).
* **Deterministic Intent Routing**: Classifies incoming questions into `DOCUMENT_RAG`, `MARKET_DATA`, `NEWS`, or `GENERAL` prior to retrieval.
* **Grounded Answer Generation**: Enforces `FINANCIAL_RAG_SYSTEM_PROMPT` to structure answers into **Answer**, **Evidence**, **Sources**, and **Limitations**.
* **Financial Safety Layer**: Intercepts requests for personalized buy/sell instructions, guaranteed returns, or speculative price targets.

---

## System Architecture

```text
User Question
    │
    ▼
Question Router ────────► [MARKET_DATA / NEWS / GENERAL] ──► Direct Handler Response
    │ (DOCUMENT_RAG)
    ▼
Query Embedder (gemini-embedding-001)
    │
    ▼
Supabase pgvector Similarity Search (top_k, threshold=0.30, metadata filters)
    │
    ▼
Context Builder (Deduplicated Source Metadata Extraction)
    │
    ▼
Gemini LLM (gemini-3.6-flash)
    │
    ▼
Safety & Secret Sanitization Guardrails
    │
    ▼
Grounded Answer + Deduplicated Sources
```

---

## Key Implemented Features

* **PDF Document Ingestion**: Text extraction and chunking from corporate PDFs.
* **Vector Similarity Search**: Cosine similarity retrieval powered by Supabase `pgvector`.
* **Metadata Filtering**: Filtering vector search results by `company` and `document_type`.
* **Deterministic Question Router**: Classifies intent into `DOCUMENT_RAG`, `MARKET_DATA`, `NEWS`, and `GENERAL`.
* **Conversational Context Reformulation**: Converts ambiguous follow-up questions (*"How much did it increase?"*) into standalone search queries using sliding-window history.
* **Grounded Safeguards**: Refuses to answer when retrieved context similarity is below the relevance threshold ($< 0.30$).
* **Deduplicated Source Attribution**: Returns `company`, `document_id`, `document_type`, `page_number`, and `chunk_id` for cited evidence.
* **Financial Safety Layer**: Intercepts buy/sell instructions, guaranteed return claims, and speculative forecasts.
* **Log Secret Scrubbing**: Redacts API keys and tokens from logs before output.
* **Quantitative Evaluation Benchmark**: 20-question evaluation dataset and evaluation runner script (`eval_runner.py`).

---

## Technology Stack

* **Programming Language**: Python 3.14+
* **LLM & Embeddings**: Google Gemini API (`google-genai` SDK v2, `gemini-3.6-flash`, `gemini-embedding-001`)
* **Vector Database**: Supabase PostgreSQL with `pgvector` HNSW cosine indexing
* **PDF Processing**: `pypdf`
* **Backend Web Framework**: FastAPI & Uvicorn
* **Configuration & Environment**: Pydantic Settings & `python-dotenv`
* **Test Suite**: `pytest`

---

## Project Structure

```text
financial-trading-agent/
├── backend/
│   └── app/
│       ├── config/
│       │   └── settings.py         # Application settings & environment loader
│       ├── rag/
│       │   ├── conversation.py     # Conversation context & query reformulation
│       │   ├── embedder.py         # Gemini 768-dim embedding generator
│       │   ├── errors.py           # Error hierarchy, secret scrubbing, user formatting
│       │   ├── guardrails.py       # Financial safety & advice interception
│       │   ├── ingest.py           # PDF extraction & document chunking
│       │   ├── prompts.py          # Grounded RAG prompt template & formatting
│       │   ├── qa_chain.py         # Grounded RAG QA chain & source extraction
│       │   ├── rag_cli.py          # Interactive terminal CLI tool
│       │   ├── retriever.py        # Supabase pgvector similarity search
│       │   ├── router.py           # Deterministic question intent router
│       │   └── schema.sql          # Supabase PostgreSQL DDL schema & RPC function
│       └── main.py                 # FastAPI application server entrypoint
├── data/
│   ├── documents/                  # Financial PDF filings (NVIDIA, Apple)
│   └── evaluation/
│       ├── rag_questions.json      # 20-question evaluation benchmark dataset
│       └── rag_eval_results.json   # Output metrics from evaluation runner
├── docs/
│   ├── ARCHITECTURE.md             # End-to-end technical architecture document
│   ├── PROJECT_STATUS.md           # Progress status and milestone metrics
│   └── RAG_EVALUATION.md           # RAGAS benchmark evaluation report
├── tests/                          # Automated unit & integration test suite (18 modules)
├── .env.example                    # Template environment configuration
├── .gitignore                      # Git exclusion rules
└── requirements.txt                # Python package dependencies
```

---

## Installation & Setup

### 1. Prerequisites
* Python 3.10 or higher
* Supabase account with a PostgreSQL database project
* Google Gemini API Key

### 2. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/ananyachidura28/financial-trading-agent.git
cd financial-trading-agent

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
SUPABASE_URL=https://your-supabase-project-id.supabase.co
SUPABASE_KEY=your_supabase_anon_or_service_key_here
```

---

## Required Environment Variables

| Variable | Description |
| :--- | :--- |
| `GEMINI_API_KEY` | Google Gemini API Key for embedding generation and LLM answer synthesis |
| `SUPABASE_URL` | Supabase Project REST Endpoint URL |
| `SUPABASE_KEY` | Supabase Anon or Service Role Key |
| `EMBEDDING_MODEL` | Gemini embedding model name (Default: `gemini-embedding-001`) |
| `LLM_MODEL` | Gemini text model name (Default: `gemini-3.6-flash`) |

---

## Running the Application

### 1. Setup Database Schema
Execute the DDL script in `backend/app/rag/schema.sql` inside the Supabase SQL Editor to create the `document_chunks` table, HNSW cosine index, and `match_document_chunks` RPC function.

### 2. Ingest Financial PDF Documents
Extract text and upload embeddings to Supabase:
```bash
.venv/bin/python backend/app/rag/ingest.py
```

### 3. Launch Interactive Terminal Assistant (CLI)
Query financial documents interactively from the command line:
```bash
.venv/bin/python backend/app/rag/rag_cli.py
```

### 4. Start FastAPI Backend Server
Run the local HTTP server on port 8000:
```bash
.venv/bin/uvicorn backend.app.main:app --port 8000 --reload
```

### 5. Run Benchmark Evaluation Runner
Run the 20-question quality evaluation runner:
```bash
.venv/bin/python -m backend.app.rag.eval_runner
```

### 6. Run Full Automated Test Suite
Run all 68 automated unit and integration tests:
```bash
.venv/bin/python -m pytest tests/
```

---

## Evaluation Benchmark Summary

The system was evaluated against 20 benchmark questions in `data/evaluation/rag_questions.json`.
Full evaluation details are documented in [docs/RAG_EVALUATION.md](file:///Users/ananyachidura/Documents/financial%20trading%20agent/financial-trading-agent/docs/RAG_EVALUATION.md):

* **Answer Relevancy**: **0.9240**
* **Faithfulness**: **0.7590**
* **Context Recall**: **0.7000**
* **Context Precision**: **0.6667**

---

## Financial Safety & Compliance

The system incorporates several safety layers:
* **Grounded Answers**: Refuses to extrapolate beyond retrieved context.
* **Insufficient Context Handling**: Explicitly reports when documents do not contain needed evidence.
* **Advice Interception**: Intercepts requests for stock tips (*"Should I buy NVDA?"*) with safety disclaimers.
* **Guaranteed Return Refusal**: Declines queries claiming risk-free gains or guaranteed yields.
* **Speculation Disclaimer**: Flags forward-looking price targets as unvalidated speculation.

---

## Current Limitations

* **Document Coverage**: Currently indexed for NVIDIA (FY2025) and Apple (FY2023) filings.
* **Fixed Sliding Window Chunking**: Uses 1000-char fixed length chunking, which can include non-relevant adjacent text.
* **Free-Tier Rate Limits**: Subject to Gemini API free-tier request quotas (20 requests/min).
* **No Real-Money Trading**: Designed strictly for research and document synthesis.

---

## Future Improvements

* **Hybrid Vector & Keyword Search**: Combine BM25 keyword matching with pgvector embeddings.
* **Re-Ranking Pipeline**: Integrate cross-encoder re-ranking (e.g., Cohere Rerank) to improve Context Precision.
* **Semantic Chunking**: Replace fixed-length chunking with sentence and section header boundary chunking.
* **Live Market Data Tooling**: Connect real-time ticker quotes and news feed tools to the Question Router.
