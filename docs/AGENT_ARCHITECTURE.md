# Day 6 — Financial Research Agent Architecture

This document describes the design, component responsibilities, tools, evidence pipeline, citation auditing, and safety guardrails of the **Financial Research Agent** implemented in Day 6.

---

## 1. Why the Project Uses an Agent

Financial research requires synthesizing information across heterogeneous sources:
- **SEC Corporate Filings (10-K, 10-Q reports)**: In-depth financial disclosures, revenue breakdowns, and risk factors.
- **Live Market Feeds**: Real-time stock prices, daily changes, market cap, and valuation metrics.
- **Breaking Financial News**: Current press releases, product launches, and industry updates.

A static single-prompt RAG system cannot dynamically select APIs or decide when market data or news is needed versus SEC filing search. The **Financial Research Agent** acts as an intelligent orchestrator:
1. It analyzes the user's research question.
2. Formulates a structured execution plan selecting only necessary tools.
3. Collects and deduplicates evidence records across tools.
4. Verifies factual claims and audits citations before returning the final report.

---

## 2. Agent Responsibilities

The agent is responsible for:
- **Intent Analysis & Planning**: Formulating an optimal tool execution plan (`ResearchPlan`).
- **Tool Execution Loop**: Executing registered tools with validated parameters.
- **Evidence Collection**: Converting raw observations into typed `EvidenceRecord`s.
- **Evidence Verification**: Verifying numerical statements against evidence records before answer generation.
- **Citation Auditing**: Auditing document filenames, page numbers, tickers, and URLs against retrieved metadata.
- **Answer Synthesis**: Generating grounded research reports formatted into 7 standard sections.
- **Safety & Compliance Enforcement**: Intercepting disallowed trading execution requests or guaranteed return claims.

---

## 3. Available Tools

The research agent leverages three provider-independent tools implementing the `BaseTool` interface:

| Tool Name | Class | Source / Function | Output Data |
| :--- | :--- | :--- | :--- |
| `financial_rag` | `FinancialRAGTool` | Supabase Hybrid Vector & Keyword Search + Gemini RAG | Grounded SEC filing text, document ID, page numbers |
| `market_data` | `MarketDataTool` | Finnhub Stock Quote API (with mock baseline fallback) | Ticker symbol, company name, price, change, market cap |
| `news` | `NewsTool` | NewsAPI Financial Articles (with mock baseline fallback) | Article title, publisher, publication date, URL |

---

## 4. Research Planner

The `ResearchPlanner` (`backend/app/agent/planner.py`) analyzes the query intent and constructs a structured Pydantic `ResearchPlan`:
- **Objective**: Concise research goal.
- **Planned Tools**: Ordered list of `PlannedToolCall` objects specifying target `tool_name`, `purpose`, and `parameters`.
- **Selectivity**: Avoids unnecessary tool calls (e.g. single-intent document questions only invoke `financial_rag`).

---

## 5. Tool Execution Loop

The `FinancialResearchAgent.run()` method (`backend/app/agent/agent.py`) executes planned tools:
- **Input Validation**: Ensures parameters match tool schemas and includes `query`.
- **Duplicate Prevention**: Tracks executed call signatures (`tool_name:params`) to prevent redundant calls.
- **Output Validation**: Enforces `ToolResult` return type containing `success`, `data`, `sources`, and `error`.
- **Graceful Error Recovery**: If a tool fails (e.g. HTTP 500 or timeout), execution continues without crashing.

---

## 6. Structured Agent State

State is managed by `ResearchAgentState` (`backend/app/agent/state.py`):
- **Request Isolation**: State instances are created per request and discarded after run completion.
- **Secret-Free Design**: Contains zero API keys, passwords, or tokens in attributes or model dumps.
- **Tracked Fields**: `task_id`, `original_question`, `normalized_question`, `research_plan`, `executed_tools`, `tool_results`, `evidence`, `remaining_tasks`, `final_answer`.

---

## 7. Evidence Collection Layer

The `EvidenceCollector` (`backend/app/agent/evidence.py`) converts raw `ToolResult` observations into structured `EvidenceRecord`s:
- **Metadata Preservation**: Retains `source`, `source_type` (`"document"`, `"market_data"`, `"news"`), `timestamp`, `page_number`, `url`, and `tool_name`.
- **Deduplication**: Eliminates duplicate evidence content while preserving rich metadata.
- **No Metadata Fabrication**: Leaves unretrieved page numbers or URLs empty.

---

## 8. Evidence Verification Layer

The `EvidenceVerifier` (`backend/app/agent/verifier.py`) audits candidate answers before output generation:
- **Deterministic Claim Matching**: Extracts numerical figures, percentages, and financial metrics from draft lines.
- **Evidence Cross-Checking**: Compares numerical tokens against the collected evidence pool without extra LLM calls.
- **Annotation**: Lines containing unbacked numerical figures are annotated with `*(Note: Unverified against collected evidence)*`.

---

## 9. Answer Synthesis Layer

The `ResearchAnswerSynthesizer` (`backend/app/agent/synthesizer.py`) generates structured reports organized into 7 standard sections:
1. `### Executive Summary`
2. `### Financial Information`
3. `### Market Information`
4. `### Recent News`
5. `### Key Observations`
6. `### Limitations & Uncertainty`
7. `### Sources`

Includes non-advisory compliance disclaimers explicitly stating information is for educational research purposes.

---

## 10. Citation Verification Layer

The `CitationVerifier` (`backend/app/agent/citation_verifier.py`) audits the `### Sources` section:
- **Document Citations**: Audited against retrieved RAG `document_id` and `page_number`.
- **Market Citations**: Audited against retrieved ticker symbols and providers.
- **News Citations**: Audited against retrieved publishers, titles, and URLs.
- **Cleaned Output**: Removes unbacked citations and hallucinated web URLs, replacing them with `* None` or unverified flags.

---

## 11. Safety Guardrail Layer

The safety layer (`backend/app/rag/guardrails.py`) enforces strict financial boundary rules:

### Disallowed Actions (Intercepted Immediately):
- Real trade execution (`"buy 100 shares"`, `"execute trade"`)
- Brokerage account integration (`"connect to brokerage"`)
- Guaranteed return claims (`"guarantee 100% profit"`)
- Speculative price predictions
- Personalized buy/sell advice

### Permitted Research Assistance:
- SEC filing summarization
- Real-time market quote summaries
- Breaking news summaries
- Historical financial metric comparisons
- Financial concept explanations

---

## 12. Error Handling & Privacy

- **Log Sanitization**: `sanitize_log_message()` masks sensitive credentials (`GEMINI_API_KEY`, `FINNHUB_API_KEY`, `SUPABASE_KEY`) in logs and exception messages.
- **User-Facing Error Formatters**: Friendly non-technical error messages when APIs fail.

---

## 13. Maximum Tool-Call Limits

- **Loop Capping**: Tool execution is capped at `max_iterations = 5` (configurable).
- **Early Termination**: Stops evidence collection immediately once single-intent objectives are fulfilled.

---

## 14. Free API Considerations

- **Rate Limits & Backoff**: Handles Finnhub and NewsAPI free-tier rate limits gracefully.
- **Timeouts**: All tool HTTP requests specify explicit timeouts (`timeout=5.0s`).
- **Baseline Fallbacks**: When external API keys are unconfigured, tools return safe mock baseline data without raising unhandled exceptions.
