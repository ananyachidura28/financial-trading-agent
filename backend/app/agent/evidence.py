import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.tools.base import ToolResult


class EvidenceRecord(BaseModel):
    """
    Structured evidence record representing a single unit of research evidence
    collected by the agent from a tool observation.
    """
    evidence_id: str = Field(..., description="Unique deterministic identifier for deduplication")
    tool_name: str = Field(..., description="Name of the source tool ('financial_rag', 'market_data', 'news')")
    source_type: str = Field(..., description="Type of evidence source ('sec_filing', 'market_feed', 'news_article')")
    source: str = Field(..., description="Primary source reference (document_id, ticker, or publisher)")
    content: Any = Field(..., description="Extracted content text snippet, market metrics dict, or headline/summary")
    timestamp: Optional[str] = Field(None, description="ISO timestamp of observation/article publication if applicable")
    page_number: Optional[int] = Field(None, description="Page number for PDF document chunks if applicable")
    url: Optional[str] = Field(None, description="Web link or URL if applicable")
    similarity_score: Optional[float] = Field(None, description="Vector similarity score if applicable")
    company: Optional[str] = Field(None, description="Company entity name or symbol if applicable")


class EvidenceCollector:
    """
    Structured Evidence Collection layer converting raw ToolResults into normalized,
    deduplicated EvidenceRecords while preserving all source metadata without fabrication.
    """

    @staticmethod
    def _generate_evidence_id(tool_name: str, source_type: str, source: str, key_suffix: str) -> str:
        """Generate deterministic hash identifier for evidence deduplication."""
        raw_str = f"{tool_name}:{source_type}:{source}:{key_suffix}"
        return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]

    def convert_tool_result(self, obs: ToolResult) -> List[EvidenceRecord]:
        """
        Convert a single ToolResult observation into a list of structured EvidenceRecords.
        """
        if not obs.success or not obs.data:
            return []

        records: List[EvidenceRecord] = []
        tool_name = obs.tool_name

        if tool_name == "financial_rag":
            # 1. Convert Grounded RAG Document Chunks / Evidence
            evidence_chunks = obs.data.get("evidence", [])
            sources_list = obs.sources or []

            # Match chunks with sources metadata
            sources_by_chunk = {s.get("chunk_id"): s for s in sources_list if "chunk_id" in s}

            if evidence_chunks:
                for chunk in evidence_chunks:
                    chunk_id = chunk.get("chunk_id") or ""
                    doc_id = chunk.get("document_id") or "Financial_Report.pdf"
                    page_num = chunk.get("page_number")
                    comp = chunk.get("company")
                    score = chunk.get("similarity_score")
                    snippet = chunk.get("content_snippet") or ""

                    src_meta = sources_by_chunk.get(chunk_id, {})
                    url_val = src_meta.get("url") or chunk.get("url")

                    ev_id = self._generate_evidence_id(
                        tool_name="financial_rag",
                        source_type="sec_filing",
                        source=doc_id,
                        key_suffix=f"page_{page_num}_chunk_{chunk_id}",
                    )

                    records.append(
                        EvidenceRecord(
                            evidence_id=ev_id,
                            tool_name="financial_rag",
                            source_type="sec_filing",
                            source=doc_id,
                            content=snippet or obs.data.get("answer", ""),
                            timestamp=obs.timestamp,
                            page_number=page_num,
                            url=url_val,
                            similarity_score=score,
                            company=comp,
                        )
                    )
            elif obs.sources:
                for src in obs.sources:
                    doc_id = src.get("document_id") or src.get("source") or "SEC_Filing.pdf"
                    page_num = src.get("page_number")
                    comp = src.get("company")
                    score = src.get("similarity_score")
                    url_val = src.get("url")

                    ev_id = self._generate_evidence_id(
                        tool_name="financial_rag",
                        source_type="sec_filing",
                        source=doc_id,
                        key_suffix=f"page_{page_num}",
                    )

                    records.append(
                        EvidenceRecord(
                            evidence_id=ev_id,
                            tool_name="financial_rag",
                            source_type="sec_filing",
                            source=doc_id,
                            content=obs.data.get("answer", ""),
                            timestamp=obs.timestamp,
                            page_number=page_num,
                            url=url_val,
                            similarity_score=score,
                            company=comp,
                        )
                    )

        elif tool_name == "market_data":
            # 2. Convert Market Data Stock Quote Metrics
            m_data = obs.data
            symbol = m_data.get("symbol") or "TICKER"
            comp = m_data.get("company_name") or symbol
            price = m_data.get("price")
            provider = m_data.get("provider") or "Market Feed"

            if price is not None:
                ev_id = self._generate_evidence_id(
                    tool_name="market_data",
                    source_type="market_feed",
                    source=symbol,
                    key_suffix=f"price_{price}",
                )

                content_dict = {
                    "symbol": symbol,
                    "company_name": comp,
                    "price": price,
                    "currency": m_data.get("currency", "USD"),
                    "change": m_data.get("change"),
                    "percent_change": m_data.get("percent_change"),
                    "day_high": m_data.get("day_high"),
                    "day_low": m_data.get("day_low"),
                    "market_cap": m_data.get("market_cap"),
                    "provider": provider,
                }

                records.append(
                    EvidenceRecord(
                        evidence_id=ev_id,
                        tool_name="market_data",
                        source_type="market_feed",
                        source=symbol,
                        content=content_dict,
                        timestamp=obs.timestamp,
                        page_number=None,
                        url=None,
                        similarity_score=None,
                        company=comp,
                    )
                )

        elif tool_name == "news":
            # 3. Convert News Articles
            articles = obs.data.get("articles", [])
            comp = obs.data.get("company") or "Company"

            for art in articles:
                title = art.get("title", "")
                publisher = art.get("publisher") or "News Provider"
                pub_time = art.get("published_at") or obs.timestamp
                art_url = art.get("url")
                summary = art.get("summary", "")

                if title:
                    ev_id = self._generate_evidence_id(
                        tool_name="news",
                        source_type="news_article",
                        source=publisher,
                        key_suffix=title,
                    )

                    content_dict = {
                        "title": title,
                        "summary": summary,
                        "publisher": publisher,
                        "url": art_url,
                        "category": art.get("category", "company"),
                    }

                    records.append(
                        EvidenceRecord(
                            evidence_id=ev_id,
                            tool_name="news",
                            source_type="news_article",
                            source=publisher,
                            content=content_dict,
                            timestamp=pub_time,
                            page_number=None,
                            url=art_url if art_url else None,
                            similarity_score=None,
                            company=comp,
                        )
                    )

        return records

    def collect_evidence(self, observations: List[ToolResult]) -> List[EvidenceRecord]:
        """
        Extract and deduplicate EvidenceRecords across all tool observations.
        """
        all_records: List[EvidenceRecord] = []
        seen_ids = set()

        for obs in observations:
            records = self.convert_tool_result(obs)
            for rec in records:
                if rec.evidence_id not in seen_ids:
                    seen_ids.add(rec.evidence_id)
                    all_records.append(rec)

        return all_records
