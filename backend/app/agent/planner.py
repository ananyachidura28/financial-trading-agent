import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.rag.router import classify_question, QuestionCategory
from backend.app.rag.query_analyzer import analyze_query


class PlannedToolCall(BaseModel):
    """
    Structured definition of an individual research tool invocation within a plan.
    """
    tool_name: str = Field(..., description="Name of the research tool ('financial_rag', 'market_data', 'news')")
    purpose: str = Field(..., description="Explicit rationale for invoking this tool")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Keyword argument parameters for tool execution")


class ResearchPlan(BaseModel):
    """
    Structured research plan containing objective and minimal ordered list of tool calls.
    """
    query: str = Field(..., description="Original user research question")
    objective: str = Field(..., description="High-level research objective statement")
    planned_tools: List[PlannedToolCall] = Field(
        default_factory=list,
        description="Ordered list of required research tool invocations"
    )


class ResearchPlanner:
    """
    Lightweight, decoupled research planner that analyzes query intent and entity metadata
    to select the minimal necessary tool calls required to satisfy the research goal.
    """

    def analyze_multi_tool_intent(self, query: str) -> Dict[str, bool]:
        """
        Check if query explicitly requests multiple information sources (RAG, market data, news).
        """
        clean_q = query.lower()

        wants_rag = bool(
            re.search(r"\b(annual report|10-k|10k|financial document|filing|revenue|income|r&d|risk factors|segment|competition)\b", clean_q)
        )
        wants_market = bool(
            re.search(r"\b(stock price|market data|share price|market info|quote|market cap|p/e ratio|trading volume|ticker)\b", clean_q)
        )
        wants_news = bool(
            re.search(r"\b(news|headlines|breaking news|recent announcements|press release|ceo statement)\b", clean_q)
        )

        # Explicit multi-tool keywords ("summary using ...", "all sources", "comprehensive research")
        is_comprehensive = bool(
            re.search(r"\b(research summary|full research|comprehensive|all sources|market info.*news|financial documents.*news)\b", clean_q)
        )

        if is_comprehensive:
            return {"financial_rag": True, "market_data": True, "news": True}

        return {
            "financial_rag": wants_rag,
            "market_data": wants_market,
            "news": wants_news,
        }

    def create_plan(self, query: str) -> ResearchPlan:
        """
        Formulate a structured research plan for a user query.
        
        Args:
            query: User research question.
            
        Returns:
            Structured ResearchPlan instance containing research objective and ordered tool calls.
        """
        if not query or not query.strip():
            return ResearchPlan(
                query=query or "",
                objective="Handle empty query request.",
                planned_tools=[],
            )

        clean_q = query.strip()
        analysis = analyze_query(clean_q)
        category, confidence = classify_question(clean_q)
        multi_intent = self.analyze_multi_tool_intent(clean_q)

        target_company = analysis.get("company")
        target_year = analysis.get("fiscal_year")
        target_ticker = target_company  # Default symbol candidate

        planned_calls: List[PlannedToolCall] = []

        # Count active intent signals
        active_intents = [k for k, v in multi_intent.items() if v]

        if len(active_intents) >= 2:
            # 1. Multi-Tool Comprehensive Plan
            objective = f"Conduct multi-source research for query: '{clean_q}'"
            
            if multi_intent["financial_rag"]:
                rag_params: Dict[str, Any] = {"query": clean_q}
                if target_company:
                    rag_params["company"] = target_company
                if target_year:
                    rag_params["year"] = target_year

                planned_calls.append(
                    PlannedToolCall(
                        tool_name="financial_rag",
                        purpose="Retrieve grounded financial metrics, risks, and report disclosures from filed 10-K documents.",
                        parameters=rag_params,
                    )
                )

            if multi_intent["market_data"]:
                mkt_params: Dict[str, Any] = {"query": clean_q}
                if target_ticker:
                    mkt_params["symbol"] = target_ticker

                planned_calls.append(
                    PlannedToolCall(
                        tool_name="market_data",
                        purpose="Fetch real-time stock price quote, market cap, and trading metrics.",
                        parameters=mkt_params,
                    )
                )

            if multi_intent["news"]:
                news_params: Dict[str, Any] = {"query": clean_q}
                if target_company:
                    news_params["company"] = target_company

                planned_calls.append(
                    PlannedToolCall(
                        tool_name="news",
                        purpose="Retrieve recent financial news headlines and company press releases.",
                        parameters=news_params,
                    )
                )

        elif category == QuestionCategory.MARKET_DATA or multi_intent["market_data"]:
            # 2. Single-Tool Market Data Plan
            objective = f"Retrieve current stock price and market metrics for {target_company or 'target ticker'}."
            mkt_params: Dict[str, Any] = {"query": clean_q}
            if target_ticker:
                mkt_params["symbol"] = target_ticker

            planned_calls.append(
                PlannedToolCall(
                    tool_name="market_data",
                    purpose="Fetch real-time stock price quote, daily change, and valuation metrics.",
                    parameters=mkt_params,
                )
            )

        elif category == QuestionCategory.NEWS or multi_intent["news"]:
            # 3. Single-Tool News Plan
            objective = f"Fetch recent news headlines and announcements for {target_company or 'specified query'}."
            news_params: Dict[str, Any] = {"query": clean_q}
            if target_company:
                news_params["company"] = target_company

            planned_calls.append(
                PlannedToolCall(
                    tool_name="news",
                    purpose="Retrieve breaking news articles and company announcements.",
                    parameters=news_params,
                )
            )

        else:
            # 4. Default / Single-Tool Financial RAG Plan (DOCUMENT_RAG or GENERAL fallback)
            objective = f"Query grounded annual reports and SEC disclosures to answer: '{clean_q}'."
            rag_params: Dict[str, Any] = {"query": clean_q}
            if target_company:
                rag_params["company"] = target_company
            if target_year:
                rag_params["year"] = target_year

            planned_calls.append(
                PlannedToolCall(
                    tool_name="financial_rag",
                    purpose="Retrieve grounded evidence and answer from filed financial reports and 10-K disclosures.",
                    parameters=rag_params,
                )
            )

        return ResearchPlan(
            query=clean_q,
            objective=objective,
            planned_tools=planned_calls,
        )
