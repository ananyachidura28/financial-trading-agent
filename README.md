# Financial Trading Research Assistant

> **Disclaimer**: This application is an objective AI-powered **financial research and document analysis assistant**. It is **NOT** an autonomous real-money trading system and does **NOT** provide personalized investment advice, stock recommendation signals, or guaranteed returns.

---

## Overview

The **Financial Trading Research Assistant** is a multi-tool agentic Retrieval-Augmented Generation (RAG) system built to parse, index, search, and synthesize factual evidence from corporate financial filings (Form 10-Ks), live market quotes (Finnhub API), and breaking financial news (NewsAPI).

By pairing Hybrid Vector & Keyword Search (Supabase `pgvector` + PostgreSQL Full-Text Search) with Google Gemini AI models (`gemini-embedding-001` and `gemini-3.6-flash`), a structured **Research Planner**, an **Evidence Collection & Verification Engine**, and a **Citation Audit Layer**, the system provides grounded financial research reports accompanied by audit-ready source attribution.

---

## Problem Statement

Financial research presents several key challenges:
1. **Voluminous Reports**: Corporate 10-K filings and annual reports span hundreds of pages, making manual data extraction tedious and time-consuming.
2. **LLM Hallucinations**: Generic AI models often invent financial figures, confuse fiscal years, or fabricate citations when asked about company earnings.
3. **Multi-Source Fragmentation**: Key insights are fragmented across static SEC filings, real-time market stock quotes, and breaking news headlines.
4. **Lack of Verifiable Sources**: Analyst teams require strict, audit-ready source attribution linking every claim directly back to specific document pages, tickers, or news URLs.
5. **Regulatory Risk**: Providing unvalidated stock tips or guaranteed return claims introduces severe compliance risks.

---

## Solution & Agentic Architecture

The system addresses these problems through an integrated **Financial Research Agent**:
* **PDF Extraction & Chunking**: Parses financial filings (`pypdf`) into overlapping text chunks (`chunk_size=1000`, `chunk_overlap=200`) while preserving metadata.
* **Hybrid Search (pgvector + FTS)**: Combines dense vector cosine similarity search with PostgreSQL Full-Text Keyword Search (`0.7 Vector + 0.3 Keyword`).
* **Provider-Independent Agent Tools**:
  - `financial_rag`: Grounded SEC filing text search.
  - `market_data`: Real-time stock prices, daily changes, and market capitalization (Finnhub API).
  - `news`: Breaking news articles, publishers, and publication dates (NewsAPI).
* **Research Planner**: Formulates a structured execution plan (`ResearchPlan`) selecting only necessary tools without wasteful API calls.
* **Request-Isolated State**: Maintains secret-free, typed `ResearchAgentState` tracking executed tool calls and evidence per request.
* **Evidence Collection & Verification**: Converts raw tool results into `EvidenceRecord`s and deterministically cross-checks numerical figures ($X, Y%) against collected evidence before answer generation.
* **7-Section Research Synthesis**: Formats grounded reports into Executive Summary, Financial Info, Market Info, News, Observations, Limitations, and Sources.
* **Citation Verification Layer**: Audits document page numbers, tickers, and news URLs against retrieved metadata, flagging or removing unbacked citations.
* **Financial Safety Layer**: Intercepts requests for personalized buy/sell instructions, trade execution, brokerage access, guaranteed returns, or speculative price targets.

---

## System Architecture

```text
User Question
    │
    ▼
Financial Safety Input Guardrails (Blocks Trade Executions & Advice)
    │
    ▼
Conversation Context Reformulator (Resolves Entity Follow-ups e.g., "NVIDIA" -> "What about news?")
    │
    ▼
Research Planner (Formulates Structured Tool Execution Plan)
    │
    ├───────────────────────────┼───────────────────────────┐
    ▼                           ▼                           ▼
financial_rag Tool          market_data Tool            news Tool
(Supabase Vector+FTS)       (Finnhub API Quote)         (NewsAPI Articles)
    │                           │                           │
    └───────────────────────────┼───────────────────────────┘
                                ▼
                    Evidence Collection Layer
                    (Structured & Deduplicated Records)
                                │
                                ▼
                    Evidence Verification Layer
                    (Deterministic Claim Numerical Audit)
                                │
                                ▼
                    7-Section Research Synthesis
                    (Grounded Gemini Report Formatting)
                                │
                                ▼
                    Citation Verification Layer
                    (Audits Document IDs, Pages, Tickers & URLs)
                                │
                                ▼
                    Audited Grounded Research Report + Sources
```

---

## Key Implemented Features

* **Financial Research Agent Loop**: Autonomous planning, tool selection, evidence gathering, verification, and answer synthesis.
* **PDF Document Ingestion**: Text extraction and chunking from corporate PDFs.
* **Hybrid Search Engine**: Weighted score blending ($0.7$ vector + $0.3$ keyword) with deduplication.
* **Provider-Independent Tools**: Clean abstractions for `financial_rag`, `market_data`, and `news`.
* **Structured Research Planner**: Selects minimal required tools and parameter schemas (`ResearchPlan`).
* **Typed Agent State**: `ResearchAgentState` isolated per request, containing zero API keys or secrets.
* **Evidence Collection Layer**: Converts observations into deduplicated `EvidenceRecord`s (`EvidenceCollector`).
* **Deterministic Claim Verification**: Cross-checks numerical statements against evidence (`EvidenceVerifier`).
* **Citation Verification Layer**: Audits document page numbers, tickers, and URLs against metadata (`CitationVerifier`).
* **Conversational Context Reformulation**: Resolves entity references ("it", "they", "NVIDIA") across sliding window history turns.
* **Financial Safety Layer**: Intercepts real trade execution requests, brokerage access, buy/sell instructions, and guaranteed return claims.
* **Performance & Cost Auditing**: Measures LLM calls, embedding calls, external API calls, retrieval ops, context size, and execution time safely (`AgentPerformanceMetrics`).
* **Log Secret Scrubbing**: Redacts API keys and credentials from logs before output.

---

## Technology Stack

* **Programming Language**: Python 3.14+
* **LLM & Embeddings**: Google Gemini API (`google-genai` SDK v2, `gemini-3.6-flash`, `gemini-embedding-001`)
* **Vector Database**: Supabase PostgreSQL with `pgvector` HNSW cosine indexing & FTS GIN indexing
* **PDF Processing**: `pypdf`
* **Backend Web Framework**: FastAPI & Uvicorn
* **Configuration & Environment**: Pydantic Settings & `python-dotenv`
* **Test Suite**: `pytest` (166 unit tests, 100% pass rate)

---

## Detailed Architecture & Audit Documentation

- [Agent Architecture (`docs/AGENT_ARCHITECTURE.md`)](file:///Users/ananyachidura/Documents/financial%20trading%20agent/financial-trading-agent/docs/AGENT_ARCHITECTURE.md)
- [Agent Performance & Cost Audit (`docs/AGENT_PERFORMANCE_AUDIT.md`)](file:///Users/ananyachidura/Documents/financial%20trading%20agent/financial-trading-agent/docs/AGENT_PERFORMANCE_AUDIT.md)
- [RAG System Architecture (`docs/ARCHITECTURE.md`)](file:///Users/ananyachidura/Documents/financial%20trading%20agent/financial-trading-agent/docs/ARCHITECTURE.md)
- [Project Status & Milestones (`docs/PROJECT_STATUS.md`)](file:///Users/ananyachidura/Documents/financial%20trading%20agent/financial-trading-agent/docs/PROJECT_STATUS.md)

---

## Installation & Setup

### 1. Prerequisites
* Python 3.10 or higher
* Supabase account with a PostgreSQL database project
* Google Gemini API Key
* (Optional) Finnhub API Key & NewsAPI Key for live market/news tools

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
FINNHUB_API_KEY=your_finnhub_api_key_here
NEWS_API_KEY=your_news_api_key_here
```

---

## Required Environment Variables

| Variable | Description |
| :--- | :--- |
| `GEMINI_API_KEY` | Google Gemini API Key for embedding generation, planning, and synthesis |
| `SUPABASE_URL` | Supabase Project REST Endpoint URL |
| `SUPABASE_KEY` | Supabase Anon or Service Role Key |
| `FINNHUB_API_KEY` | (Optional) Finnhub Stock API key for live market quotes |
| `NEWS_API_KEY` | (Optional) NewsAPI key for breaking financial news articles |
| `EMBEDDING_MODEL` | Gemini embedding model name (Default: `gemini-embedding-001`) |
| `LLM_MODEL` | Gemini text model name (Default: `gemini-3.6-flash`) |

---

## Running the Application

### 1. Setup Database Schema
Execute the DDL script in `backend/app/rag/schema.sql` inside the Supabase SQL Editor to create tables, indexes, and RPC functions.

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

### 5. Run Full Automated Test Suite
Run all 166 automated unit tests across the repository:
```bash
.venv/bin/python -m pytest tests/ -k "not live" -v
```

---

## Financial Safety & Compliance

* **Grounded Answers**: Refuses to extrapolate beyond retrieved context.
* **Zero Trade Execution**: No trade ordering, brokerage account access, or autonomous order features exist.
* **Advice Interception**: Intercepts requests for stock tips (*"Should I buy NVDA?"*) with disclaimers.
* **Guaranteed Return Refusal**: Declines queries claiming risk-free gains or guaranteed yields.
* **Speculation Disclaimer**: Flags forward-looking price targets as unvalidated speculation.

---

## Current Limitations

* **Document Coverage**: Currently indexed for NVIDIA (FY2025) and Apple (FY2023) filings.
* **Fixed Sliding Window Chunking**: Fixed 1000-char sliding window chunking can split multi-row financial balance sheet tables across chunk boundaries.
* **Free-Tier API Rate Limits**: Subject to free-tier quotas (Gemini, Finnhub, NewsAPI). Handled with automatic retries and mock baseline fallbacks.
* **No Real-Money Trading**: Designed strictly for objective research and document synthesis.
