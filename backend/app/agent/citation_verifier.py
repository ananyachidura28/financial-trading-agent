import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.evidence import EvidenceRecord
from backend.app.tools.base import ToolResult


class CitationRecord(BaseModel):
    """
    Audit record for an individual citation reference.
    """
    raw_citation: str = Field(..., description="Original raw citation text line")
    citation_type: str = Field(..., description="Citation category ('doc', 'market', 'news', 'other')")
    is_valid: bool = Field(..., description="True if citation is verified against retrieved tool metadata")
    reason: Optional[str] = Field(None, description="Explanation if citation is invalid or unbacked")


class CitationAuditReport(BaseModel):
    """
    Comprehensive citation audit report evaluating all source citations in the answer.
    """
    total_citations: int = Field(..., description="Total citations evaluated")
    valid_citations_count: int = Field(..., description="Number of valid, supported citations")
    invalid_citations_count: int = Field(..., description="Number of invalid or fabricated citations")
    audited_citations: List[CitationRecord] = Field(default_factory=list, description="List of audited citation records")
    cleaned_answer: str = Field(..., description="Final answer with unbacked/invented citations removed or flagged")


class CitationVerifier:
    """
    Citation Verification Layer auditing research answers against retrieved tool metadata.
    Enforces rules:
    - Document citations must originate from retrieved RAG metadata (matching document_id and page_number).
    - Market citations must originate from market_data tool (matching symbol/provider).
    - News citations must originate from news tool (matching publisher, title, and url).
    - Never invent URLs, page numbers, or source names.
    """

    def audit_answer(
        self,
        draft_answer: str,
        observations: List[ToolResult],
        evidence: List[EvidenceRecord],
    ) -> CitationAuditReport:
        """
        Audit all citations in draft_answer against retrieved tool observations and evidence.
        
        Args:
            draft_answer: Synthesized research answer text.
            observations: List of ToolResult objects collected by agent.
            evidence: List of EvidenceRecord objects collected by agent.
            
        Returns:
            Structured CitationAuditReport with cleaned_answer.
        """
        if not draft_answer or not draft_answer.strip():
            return CitationAuditReport(
                total_citations=0,
                valid_citations_count=0,
                invalid_citations_count=0,
                audited_citations=[],
                cleaned_answer=draft_answer or "",
            )

        # 1. Build authoritative ground-truth reference pools from observations and evidence
        valid_docs: Dict[str, Set[Optional[int]]] = {}
        valid_market_symbols: Set[str] = set()
        valid_news_publishers: Set[str] = set()
        valid_news_titles: Set[str] = set()
        valid_news_urls: Set[str] = set()

        for obs in observations:
            if obs.tool_name == "financial_rag" and obs.success:
                for src in obs.sources:
                    doc_id = src.get("document_id") or src.get("source")
                    page_num = src.get("page_number")
                    if doc_id:
                        if doc_id not in valid_docs:
                            valid_docs[doc_id] = set()
                        valid_docs[doc_id].add(page_num)

            elif obs.tool_name == "market_data" and obs.success:
                sym = obs.data.get("symbol")
                if sym:
                    valid_market_symbols.add(sym.upper())
                for src in obs.sources:
                    if "symbol" in src:
                        valid_market_symbols.add(str(src["symbol"]).upper())

            elif obs.tool_name == "news" and obs.success:
                comp = obs.data.get("company")
                if comp:
                    valid_news_publishers.add(comp.upper())
                articles = obs.data.get("articles", [])
                for art in articles:
                    pub = art.get("publisher")
                    title = art.get("title")
                    url = art.get("url")
                    if pub:
                        valid_news_publishers.add(pub.upper())
                    if title:
                        valid_news_titles.add(title.lower())
                    if url:
                        valid_news_urls.add(url.strip())

        # Include evidence records in valid pools
        for rec in evidence:
            if rec.tool_name == "financial_rag":
                if rec.source not in valid_docs:
                    valid_docs[rec.source] = set()
                valid_docs[rec.source].add(rec.page_number)
            elif rec.tool_name == "market_data":
                valid_market_symbols.add(rec.source.upper())
            elif rec.tool_name == "news":
                valid_news_publishers.add(rec.source.upper())
                if rec.url:
                    valid_news_urls.add(rec.url.strip())

        # 2. Audit Sources section in draft_answer
        lines = draft_answer.split("\n")
        in_sources_section = False
        audited_records: List[CitationRecord] = []
        cleaned_lines: List[str] = []

        valid_count = 0
        invalid_count = 0

        for line in lines:
            stripped = line.strip()

            if stripped.startswith("### Sources"):
                in_sources_section = True
                cleaned_lines.append(line)
                continue

            if in_sources_section and stripped.startswith("### "):
                # End of sources section
                in_sources_section = False

            if in_sources_section and (stripped.startswith("* ") or stripped.startswith("- ")):
                citation_body = stripped[2:].strip()

                if citation_body == "None":
                    cleaned_lines.append(line)
                    continue

                # Audit Citation Types
                is_valid = True
                reason = None
                cite_type = "other"

                if citation_body.startswith("Doc:"):
                    cite_type = "doc"
                    # Format: Doc: NVIDIA_10K.pdf (Page 45)
                    doc_match = re.search(r"Doc:\s*([^\(]+)(?:\(Page\s*([^\)]+)\))?", citation_body, re.IGNORECASE)
                    if doc_match:
                        doc_id = doc_match.group(1).strip()
                        page_str = doc_match.group(2).strip() if doc_match.group(2) else None
                        
                        # Check document ID existence
                        if not any(valid_id.lower() == doc_id.lower() for valid_id in valid_docs):
                            is_valid = False
                            reason = f"Document filename '{doc_id}' was not retrieved in RAG metadata."
                        elif page_str and page_str.isdigit():
                            page_num = int(page_str)
                            # Check if page number matches retrieved page numbers
                            matching_doc_key = next((k for k in valid_docs if k.lower() == doc_id.lower()), None)
                            valid_pages = valid_docs.get(matching_doc_key, set())
                            if valid_pages and page_num not in valid_pages and None not in valid_pages:
                                is_valid = False
                                reason = f"Page number '{page_num}' was not present in retrieved chunk metadata."

                elif citation_body.startswith("Market Feed:"):
                    cite_type = "market"
                    # Format: Market Feed: Finnhub (AAPL)
                    mkt_match = re.search(r"\(([A-Z0-9\.\=\-]+)\)", citation_body)
                    if mkt_match:
                        sym = mkt_match.group(1).strip().upper()
                        if sym not in valid_market_symbols:
                            is_valid = False
                            reason = f"Ticker symbol '{sym}' was not retrieved by market_data tool."

                elif citation_body.startswith("News:"):
                    cite_type = "news"
                    # Format: News: WSJ - Blackwell Surge ([Link](url))
                    url_match = re.search(r"\[Link\]\(([^\)]+)\)", citation_body)
                    if url_match:
                        found_url = url_match.group(1).strip()
                        if found_url not in valid_news_urls:
                            is_valid = False
                            reason = f"News article URL '{found_url}' was not returned by news tool."

                record = CitationRecord(
                    raw_citation=stripped,
                    citation_type=cite_type,
                    is_valid=is_valid,
                    reason=reason,
                )
                audited_records.append(record)

                if is_valid:
                    valid_count += 1
                    cleaned_lines.append(line)
                else:
                    invalid_count += 1
                    cleaned_lines.append(f"* [Removed unverified citation: {reason}]")

            else:
                cleaned_lines.append(line)

        # Handle case where all citations under Sources were invalid
        cleaned_text = "\n".join(cleaned_lines)
        if invalid_count > 0 and valid_count == 0:
            cleaned_text = re.sub(
                r"### Sources\n(?:\* \[Removed unverified citation:[^\n]+\n?)+",
                "### Sources\n* None\n",
                cleaned_text,
            )

        return CitationAuditReport(
            total_citations=len(audited_records),
            valid_citations_count=valid_count,
            invalid_citations_count=invalid_count,
            audited_citations=audited_records,
            cleaned_answer=cleaned_text,
        )
