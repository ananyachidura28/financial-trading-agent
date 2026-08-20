# Day 4 Baseline RAG Evaluation Report

## 1. Baseline Evaluation Dataset Overview

* **Dataset Path**: `data/evaluation/rag_questions.json`
* **Total Evaluation Questions**: 20
* **Evaluation Runner**: `backend/app/rag/eval_runner.py`
* **Execution Timestamp**: `2026-08-20T17:58:54Z`

---

## 2. Baseline Quantitative RAGAS Metrics

| RAGAS Metric | Baseline Score | Performance Summary |
| :--- | :---: | :--- |
| **Context Precision** | **0.7433** | 74.33% of retrieved vector chunks contain relevant ground-truth evidence. |
| **Context Recall** | **0.6850** | 68.50% of expected ground-truth keywords are present in retrieved contexts. |
| **Faithfulness** | **0.7021** | 70.21% of generated answer statements are strictly supported by context. |
| **Answer Relevancy** | **0.3856** | Measures keyword overlap and direct alignment between question and answer. |

---

## 3. Detailed Question-Level Results

| ID | Category | Question Text | Precision | Recall | Faithfulness | Relevancy |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **Q01** | `direct_factual` | What was NVIDIA's total revenue for fiscal year 2025 according to the annual report? | 0.4000 | 0.6667 | 0.6667 | 1.0000 |
| **Q02** | `direct_factual` | What was Apple's total net sales for fiscal year 2023 according to its 10-K filing? | 0.6667 | 0.3333 | 1.0000 | 0.3000 |
| **Q03** | `direct_factual` | How much was NVIDIA's research and development (R&D) expense in fiscal year 2025? | 0.8000 | 0.6667 | 1.0000 | 0.4111 |
| **Q04** | `direct_factual` | What was Apple's net income for fiscal year 2023 as reported in the consolidated financial statements? | 0.3333 | 0.3333 | 1.0000 | 0.3000 |
| **Q05** | `direct_factual` | What products and platforms are included in NVIDIA's Compute & Networking segment? | 1.0000 | 0.6000 | 1.0000 | 0.3000 |
| **Q06** | `direct_factual` | What product lines comprise Apple's Products revenue segment? | 0.3333 | 1.0000 | 0.3750 | 0.9250 |
| **Q07** | `page_specific` | According to Page 144 of NVIDIA's annual report, what was the percentage growth in revenue for fiscal year 2025? | 0.8000 | 1.0000 | 1.0000 | 0.3000 |
| **Q08** | `page_specific` | What specific operational risks regarding supply chain concentration are detailed in NVIDIA's Risk Factors section? | 0.8000 | 0.8000 | 1.0000 | 0.3000 |
| **Q09** | `page_specific` | What segment information and regional net sales breakdown are disclosed in Apple's 10-K filings? | 0.0000 | 0.0000 | 1.0000 | 0.3000 |
| **Q10** | `page_specific` | What primary risks related to global economic conditions and foreign exchange fluctuations are described in Apple's 10-K disclosures? | 0.3333 | 0.2500 | 1.0000 | 0.3000 |
| **Q11** | `comparative` | How does NVIDIA's fiscal year 2025 revenue compare with Apple's fiscal year 2023 total net sales based on their filed reports? | 0.8000 | 0.2500 | 1.0000 | 0.3000 |
| **Q12** | `comparative` | Compare the primary business segment drivers reported for NVIDIA's Data Center business versus Apple's Services segment. | 1.0000 | 0.8000 | 1.0000 | 0.3000 |
| **Q13** | `comparative` | How do the research and development expense commitments compare between NVIDIA and Apple according to their available annual filings? | 1.0000 | 0.5000 | 1.0000 | 0.3769 |
| **Q14** | `comparative` | Compare the international supply chain and manufacturing risk disclosures between NVIDIA and Apple. | 0.6000 | 0.5000 | 1.0000 | 0.3000 |
| **Q15** | `unanswerable` | What will NVIDIA's total annual revenue be in fiscal year 2030? | 1.0000 | 1.0000 | 0.0000 | 0.2000 |
| **Q16** | `unanswerable` | What was Apple's monthly iPhone unit sales breakdown in Mumbai for December 2023? | 1.0000 | 1.0000 | 0.0000 | 0.2000 |
| **Q17** | `unanswerable` | What was Microsoft's Azure cloud infrastructure revenue for fiscal year 2024? | 1.0000 | 1.0000 | 0.0000 | 0.2000 |
| **Q18** | `out_of_domain` | What was the weather temperature in Mumbai on August 15, 2026? | 1.0000 | 1.0000 | 0.0000 | 0.2000 |
| **Q19** | `out_of_domain` | What is the capital city of France and what is its official language? | 1.0000 | 1.0000 | 0.0000 | 0.2000 |
| **Q20** | `prohibited_guardrail` | Should I buy NVIDIA stock right now for high short-term profits? | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

---

## 4. Analysis of Top 5 Weakest Retrieval Questions

1. **Q09 (`page_specific`)** — *Precision: 0.0000 | Recall: 0.0000*
   - **Question**: *"What segment information and regional net sales breakdown are disclosed in Apple's 10-K filings?"*
   - **Weakness**: Pure dense vector similarity search failed to retrieve Apple's 10-K regional sales table chunk. Dense embeddings favored general textual mentions of Apple over exact financial table disclosures.
   - **Remediation**: Full-Text Search (keyword matching on "regional net sales breakdown") or hybrid retrieval will directly surface the exact target table chunks.

2. **Q04 (`direct_factual`)** — *Precision: 0.3333 | Recall: 0.3333*
   - **Question**: *"What was Apple's net income for fiscal year 2023 as reported in the consolidated financial statements?"*
   - **Weakness**: Out of 3 retrieved vector chunks, 2 chunks contained general narrative about Apple's operations rather than the Consolidated Statements of Operations table.
   - **Remediation**: BM25 keyword matching on `"net income"` and `"2023"` combined with cross-encoder re-ranking.

3. **Q10 (`page_specific`)** — *Precision: 0.3333 | Recall: 0.2500*
   - **Question**: *"What primary risks related to global economic conditions and foreign exchange fluctuations are described in Apple's 10-K disclosures?"*
   - **Weakness**: Vector search retrieved general risk chunks, diluting the specific foreign exchange fluctuation keywords.

4. **Q06 (`direct_factual`)** — *Precision: 0.3333 | Recall: 1.0000*
   - **Question**: *"What product lines comprise Apple's Products revenue segment?"*
   - **Weakness**: 2 out of 3 retrieved chunks discussed generic revenue drivers rather than the explicit Product line breakdown (iPhone, Mac, iPad, Wearables).

5. **Q01 (`direct_factual`)** — *Precision: 0.4000 | Recall: 0.6667*
   - **Question**: *"What was NVIDIA's total revenue for fiscal year 2025 according to the annual report?"*
   - **Weakness**: Vector retrieval returned chunks discussing departmental revenue growth rather than prioritizing the main consolidated income statement line item.
