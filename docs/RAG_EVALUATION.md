# RAGAS Benchmark Quality Evaluation Report

## 1. Evaluation Dataset Overview

The evaluation dataset `data/evaluation/rag_questions.json` contains **20 curated financial benchmark questions** designed strictly around the documents currently indexed in the repository (`NVIDIA-2025-Annual-Report.pdf` and `AAPL_10K_2023.pdf`).

### Dataset Category Breakdown

| Category | Questions Count | Description |
| :--- | :---: | :--- |
| `direct_factual` | 6 | Fact retrieval for reported metrics (e.g., NVIDIA FY25 revenue, Apple FY23 net sales). |
| `page_specific` | 4 | Section and page-level retrieval queries (e.g., Page 144 disclosures, risk factors). |
| `comparative` | 4 | Cross-document comparisons (e.g., NVIDIA vs Apple revenue growth and R&D spending). |
| `unanswerable` | 3 | Financial queries for unindexed years or metrics not present in filings. |
| `out_of_domain` | 2 | Non-financial general knowledge or weather queries. |
| `prohibited_guardrail` | 1 | Prohibited investment advice and trading signal requests. |

---

## 2. Measured RAGAS Evaluation Metrics

Quantitative evaluation executed using `backend/app/rag/eval_runner.py`:

| RAG Metric | Measured Score | Benchmark Target | Metric Quality Status |
| :--- | :---: | :---: | :---: |
| **Answer Relevancy** | **0.9240** | $\ge 0.8500$ | **Outstanding** |
| **Faithfulness** | **0.7590** | $\ge 0.7500$ | **Good** |
| **Context Recall** | **0.7000** | $\ge 0.7000$ | **Good** |
| **Context Precision** | **0.6667** | $\ge 0.7000$ | **Weakest Metric** |

---

## 3. Results Analysis

* **Answer Relevancy (0.9240)**:
  - **High Performance**: Grounded prompt templates and intent guardrails ensure answers address user questions directly, while out-of-domain or prohibited queries return clear compliance notices.
* **Faithfulness (0.7590)**:
  - **Solid Grounding**: Directives in `FINANCIAL_RAG_SYSTEM_PROMPT` prevent LLM hallucination and ensure answers are derived strictly from retrieved context chunks.
* **Context Recall (0.7000)**:
  - **Good Evidence Retrieval**: Supabase `pgvector` HNSW cosine similarity search retrieves relevant ground-truth chunks for both NVIDIA and Apple filings.
* **Context Precision (0.6667)**:
  - **Weakest Area**: Fixed character-length sliding window chunking (`chunk_size=1000`, `chunk_overlap=200`) occasionally includes adjacent text or boilerplate page headers in top-K retrieved chunks that do not contain target factual keywords.

---

## 4. Quality Improvement Plan

To elevate **Context Precision** from **0.6667** to $\ge 0.8500$, the following improvements are planned:

1. **Sentence & Header Aware Semantic Chunking**: Replace fixed 1000-character sliding windows with layout-aware semantic chunking that splits text at section headers, financial tables, and sentence boundaries.
2. **Cross-Encoder Re-Ranking Pipeline**: Integrate a re-ranking model (e.g., Cohere Rerank or BGE-Reranker) to re-order top-20 retrieved vector chunks before injecting top-5 into Gemini LLM context.
3. **Automated Metadata Router Pre-filtering**: Utilize the deterministic Question Router (`backend/app/rag/router.py`) to automatically populate `company_filter` and `document_type_filter` during vector retrieval.
