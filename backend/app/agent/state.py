import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.planner import PlannedToolCall, ResearchPlan
from backend.app.agent.evidence import EvidenceRecord
from backend.app.agent.verifier import VerificationReport
from backend.app.agent.citation_verifier import CitationAuditReport
from backend.app.tools.base import ToolResult


class ResearchAgentState(BaseModel):
    """
    Structured, isolated state container representing a single research task execution loop.
    Contains only what is necessary for one research request without persistent storage or secret keys.
    """
    task_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())[:8],
        description="Unique request identifier for tracking"
    )
    original_question: str = Field(..., description="Unmodified user research question")
    normalized_question: str = Field(..., description="Query after conversation context resolution and cleaning")
    research_plan: ResearchPlan = Field(..., description="Formulated research plan")
    executed_tools: List[str] = Field(default_factory=list, description="Signatures of executed tool calls")
    tool_results: List[ToolResult] = Field(default_factory=list, description="Collected tool observation results")
    evidence: List[EvidenceRecord] = Field(default_factory=list, description="Extracted evidence records")
    remaining_tasks: List[PlannedToolCall] = Field(default_factory=list, description="List of remaining planned tool calls")
    final_answer: Optional[str] = Field(None, description="Final synthesized and audited research answer")
    verification_report: Optional[VerificationReport] = Field(None, description="Verification report evaluating claims")
    citation_audit: Optional[CitationAuditReport] = Field(None, description="Citation audit report evaluating source references")
    iterations: int = Field(0, description="Current tool call iteration count")
    max_iterations: int = Field(5, description="Maximum allowed tool call iterations")
    is_complete: bool = Field(False, description="True if research task execution is complete")
    error: Optional[str] = Field(None, description="Global agent error message if failed")

    def pop_next_task(self) -> Optional[PlannedToolCall]:
        """
        Pop and return the next planned tool call from remaining_tasks.
        """
        if self.remaining_tasks:
            return self.remaining_tasks.pop(0)
        return None

    def record_tool_result(self, call_signature: str, result: ToolResult):
        """
        Record executed tool signature and observation result.
        """
        self.executed_tools.append(call_signature)
        self.tool_results.append(result)
        self.iterations += 1

    def complete_task(
        self,
        final_answer: str,
        evidence_records: List[EvidenceRecord],
        verification_report: Optional[VerificationReport] = None,
        citation_audit: Optional[CitationAuditReport] = None,
    ):
        """
        Finalize task execution state with synthesized answer and verification reports.
        """
        self.final_answer = final_answer
        self.evidence = evidence_records
        self.verification_report = verification_report
        self.citation_audit = citation_audit
        self.is_complete = True
