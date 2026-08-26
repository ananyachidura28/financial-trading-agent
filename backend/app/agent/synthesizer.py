import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.planner import ResearchPlan
from backend.app.agent.evidence import EvidenceRecord
from backend.app.tools.base import ToolResult


class ResearchAnswerSynthesizer:
    """
    Final answer synthesis component generating structured 7-section research reports
    based strictly on collected tool observations and evidence records without speculation.
    """

    def synthesize(
        self,
        query: str,
        plan: ResearchPlan,
        observations: List[ToolResult],
        evidence: Optional[List[EvidenceRecord]] = None,
    ) -> str:
        """
        Synthesize a structured 7-section research report.
        
        Recommended Structure:
        1. Executive Summary
        2. Financial Information
        3. Market Information
        4. Recent News
        5. Key Observations
        6. Limitations & Uncertainty
        7. Sources
        """
        if not observations and not evidence:
            return (
                "### Executive Summary\n"
                f"**Research Objective**: {plan.objective}\n\n"
                "### Financial Information\n"
                "Information unavailable: No research evidence collected.\n\n"
                "### Market Information\n"
                "Information unavailable: No market data collected.\n\n"
                "### Recent News\n"
                "Information unavailable: No news articles collected.\n\n"
                "### Key Observations\n"
                "Insufficient context to form key observations.\n\n"
                "### Limitations & Uncertainty\n"
                "No evidence was retrieved. Disclaimer: This report is for research purposes only and does not constitute investment advice.\n\n"
                "### Sources\n"
                "* None"
            )

        # Categorize tool observations
        rag_obs = [obs for obs in observations if obs.tool_name == "financial_rag" and obs.success]
        mkt_obs = [obs for obs in observations if obs.tool_name == "market_data" and obs.success]
        news_obs = [obs for obs in observations if obs.tool_name == "news" and obs.success]

        sections: List[str] = []

        # Section 1: Executive Summary
        sections.append("### Executive Summary")
        sections.append(f"**Research Objective**: {plan.objective}")
        sections.append(f"Synthesized research report for query: '{query}'.\n")

        # Section 2: Financial Information
        sections.append("### Financial Information")
        if rag_obs:
            for obs in rag_obs:
                ans = obs.data.get("answer", "")
                if ans:
                    sections.append(ans)
                else:
                    sections.append("No grounded financial disclosures returned from filing search.")
        else:
            sections.append("Information unavailable: No grounded financial filings were retrieved for this query.")
        sections.append("")

        # Section 3: Market Information
        sections.append("### Market Information")
        if mkt_obs:
            for obs in mkt_obs:
                m_data = obs.data
                symbol = m_data.get("symbol", "Ticker")
                name = m_data.get("company_name", symbol)
                price = m_data.get("price")
                currency = m_data.get("currency", "USD")
                change = m_data.get("change")
                pct = m_data.get("percent_change")
                mcap = m_data.get("market_cap", "N/A")
                provider = m_data.get("provider", "Market Feed")

                if price is not None:
                    change_str = f"{change:+.2f} ({pct:+.2f}%)" if change is not None and pct is not None else ""
                    sections.append(
                        f"* **{name} ({symbol})**: **${price:,.2f} {currency}** {change_str}\n"
                        f"  * **Market Cap**: {mcap} | **Day High/Low**: ${m_data.get('day_high', 'N/A')} / ${m_data.get('day_low', 'N/A')}\n"
                        f"  * **Data Provider**: {provider}"
                    )
                else:
                    sections.append(f"* **{symbol}**: Market quote unavailable.")
        else:
            sections.append("Information unavailable: No market quote data was retrieved for this query.")
        sections.append("")

        # Section 4: Recent News
        sections.append("### Recent News")
        if news_obs:
            for obs in news_obs:
                articles = obs.data.get("articles", [])
                company = obs.data.get("company", "Company")
                if articles:
                    sections.append(f"Recent headlines for **{company}**:")
                    for art in articles[:3]:
                        title = art.get("title", "Headline")
                        publisher = art.get("publisher", "News Source")
                        summary = art.get("summary", "")
                        url = art.get("url", "")
                        link_str = f" ([Link]({url}))" if url else ""
                        sections.append(f"* **{title}** — *{publisher}*{link_str}")
                        if summary:
                            sections.append(f"  *{summary[:150]}...*")
                else:
                    sections.append(f"* No breaking headlines currently match context for **{company}**.")
        else:
            sections.append("Information unavailable: No breaking news articles were retrieved for this query.")
        sections.append("")

        # Section 5: Key Observations
        sections.append("### Key Observations")
        obs_points: List[str] = []
        if rag_obs:
            obs_points.append("Financial report disclosures provide grounded context from SEC filings.")
        if mkt_obs:
            obs_points.append("Live market data captures current trading price metrics and valuation.")
        if news_obs:
            obs_points.append("Recent news headlines capture current market sentiment and external announcements.")

        if obs_points:
            for pt in obs_points:
                sections.append(f"* {pt}")
        else:
            sections.append("* Limited evidence collected to form multi-source observations.")
        sections.append("")

        # Section 6: Limitations & Uncertainty
        sections.append("### Limitations & Uncertainty")
        sections.append(
            "* **Evidence Scope**: Findings are strictly bound to retrieved SEC filings, live market feeds, and news articles.\n"
            "* **Financial Disclaimer**: This analysis is generated strictly for informational and educational research purposes. "
            "It does not constitute personalized buy/sell investment advice, financial planning, or guaranteed investment outcomes."
        )
        sections.append("")

        # Section 7: Sources
        sections.append("### Sources")
        all_sources: List[Dict[str, Any]] = []
        for obs in observations:
            all_sources.extend(obs.sources)

        if all_sources:
            dedup_set = set()
            for src in all_sources:
                if "document_id" in src:
                    ref = f"Doc: {src.get('document_id')} (Page {src.get('page_number', 'N/A')})"
                elif "ticker" in src or "symbol" in src:
                    ref = f"Market Feed: {src.get('provider', 'Finnhub')} ({src.get('symbol') or src.get('ticker')})"
                elif "publisher" in src:
                    ref = f"News: {src.get('publisher')} - {src.get('title', 'Article')}"
                else:
                    ref = str(src)
                dedup_set.add(ref)

            for ref in sorted(dedup_set):
                sections.append(f"* {ref}")
        else:
            sections.append("* None")

        return "\n".join(sections)


def synthesize_research_answer(
    query: str,
    plan: ResearchPlan,
    observations: List[ToolResult],
    evidence: Optional[List[EvidenceRecord]] = None,
) -> str:
    """
    Convenience wrapper for ResearchAnswerSynthesizer.synthesize().
    """
    synthesizer = ResearchAnswerSynthesizer()
    return synthesizer.synthesize(query=query, plan=plan, observations=observations, evidence=evidence)
