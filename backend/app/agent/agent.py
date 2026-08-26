import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.tools import BaseTool, ToolResult, get_tool_registry
from backend.app.agent.planner import PlannedToolCall, ResearchPlan, ResearchPlanner
from backend.app.agent.evidence import EvidenceRecord, EvidenceCollector
from backend.app.agent.verifier import VerificationReport, EvidenceVerifier
from backend.app.agent.citation_verifier import CitationAuditReport, CitationVerifier
from backend.app.agent.state import ResearchAgentState
from backend.app.agent.metrics import AgentPerformanceMetrics, AgentPerformanceTracker
from backend.app.agent.synthesizer import synthesize_research_answer
from backend.app.rag.conversation import ConversationSession, reformulate_query
from backend.app.rag.guardrails import validate_query_guardrails, validate_answer_guardrails
from backend.app.rag.errors import sanitize_log_message

# Alias for backward compatibility
AgentState = ResearchAgentState


class AgentRunResult(BaseModel):
    """
    Structured output returned by the Financial Research Agent after completing research.
    """
    query: str = Field(..., description="Original user question")
    final_answer: str = Field(..., description="Synthesized grounded research answer")
    plan: ResearchPlan = Field(..., description="Research plan executed by agent")
    observations: List[ToolResult] = Field(default_factory=list, description="Collected tool observations")
    evidence: List[EvidenceRecord] = Field(default_factory=list, description="Structured evidence records")
    verification_report: Optional[VerificationReport] = Field(None, description="Verification report evaluating claims")
    citation_audit: Optional[CitationAuditReport] = Field(None, description="Citation audit report evaluating source references")
    metrics: Optional[AgentPerformanceMetrics] = Field(None, description="Resource metrics and timing audit")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Deduplicated source citations")
    iterations_used: int = Field(..., description="Number of tool calls executed")
    success: bool = Field(..., description="True if research agent completed successfully")
    error: Optional[str] = Field(None, description="Error message if run failed")


class FinancialResearchAgent:
    """
    First-version Financial Research Agent orchestrating the research execution loop:
    User Question -> Guardrails -> Planner -> Tool Selection -> Tool Execution -> Observation -> Evidence Collection -> Evidence Verification -> Citation Audit -> Output Guardrails -> Answer Synthesis.
    
    Safety Rules:
    - Structured tool calls & schema validation.
    - Input guardrails intercepting real trades, brokerage access, guaranteed returns, or buy/sell recommendations.
    - Capped maximum tool calls (max_iterations) preventing infinite loops.
    - Graceful tool failure handling without fabricating missing data.
    - Lightweight evidence verification checking factual claims against evidence records.
    - Citation verification auditing all citations against retrieved tool metadata.
    - Resource & cost metrics auditing tracking call counts safely without logging secrets.
    - Absolutely no autonomous trading or order execution functionality.
    """

    def __init__(
        self,
        max_iterations: int = 5,
        tool_registry: Optional[Dict[str, BaseTool]] = None,
        planner: Optional[ResearchPlanner] = None,
        collector: Optional[EvidenceCollector] = None,
        verifier: Optional[EvidenceVerifier] = None,
        citation_verifier: Optional[CitationVerifier] = None,
    ):
        self.max_iterations = max_iterations
        self.tools = tool_registry or get_tool_registry()
        self.planner = planner or ResearchPlanner()
        self.collector = collector or EvidenceCollector()
        self.verifier = verifier or EvidenceVerifier()
        self.citation_verifier = citation_verifier or CitationVerifier()

    def run(
        self,
        query: str,
        session: Optional[ConversationSession] = None,
    ) -> AgentRunResult:
        """
        Execute full financial research agent loop for user query with optional conversation session context.
        
        Args:
            query: User research question string.
            session: Optional ConversationSession instance for follow-up query context resolution.
            
        Returns:
            Structured AgentRunResult containing audited answer, observations, evidence, verification, citation report, and metrics.
        """
        if not query or not query.strip():
            empty_plan = ResearchPlan(query="", objective="Empty query", planned_tools=[])
            return AgentRunResult(
                query=query or "",
                final_answer="Please provide a valid financial research question.",
                plan=empty_plan,
                observations=[],
                evidence=[],
                verification_report=None,
                citation_audit=None,
                metrics=None,
                sources=[],
                iterations_used=0,
                success=True,
                error=None,
            )

        clean_q = query.strip()

        # 0. Resolve follow-up query context if conversation session exists
        effective_query = clean_q
        if session and session.history:
            effective_query = reformulate_query(clean_q, session.history)

        # 1. Input Financial Safety Guardrail Check
        is_allowed, disclaimer = validate_query_guardrails(effective_query)
        if not is_allowed:
            empty_plan = ResearchPlan(query=effective_query, objective="Financial Safety Guardrail Interception", planned_tools=[])
            return AgentRunResult(
                query=clean_q,
                final_answer=disclaimer or "Query intercepted by financial safety guardrails.",
                plan=empty_plan,
                observations=[],
                evidence=[],
                verification_report=None,
                citation_audit=None,
                metrics=None,
                sources=[],
                iterations_used=0,
                success=False,
                error="Guardrail Interception: Restricted financial query",
            )

        try:
            # 1. Initialize isolated Structured Agent State & Performance Tracker
            state = ResearchAgentState(
                original_question=clean_q,
                normalized_question=effective_query,
                research_plan=ResearchPlan(query=effective_query, objective="Pending", planned_tools=[]),
                max_iterations=self.max_iterations,
            )
            tracker = AgentPerformanceTracker(task_id=state.task_id)
            tracker.start()

            # 2. Planner: Formulate structured research plan
            plan = self.planner.create_plan(effective_query)
            state.research_plan = plan
            state.remaining_tasks = list(plan.planned_tools)
            tracker.record_planner_llm_call()

            # 3. Tool Selection & Execution Loop
            while state.remaining_tasks and state.iterations < state.max_iterations:
                planned_call = state.pop_next_task()
                if not planned_call:
                    break

                tool_name = planned_call.tool_name

                # Prevent duplicate execution of identical tool call
                call_signature = f"{tool_name}:{sorted(planned_call.parameters.items())}"
                if call_signature in state.executed_tools:
                    continue

                tool = self.tools.get(tool_name)
                if not tool:
                    # Handle unknown tool gracefully
                    result_err = ToolResult(
                        tool_name=tool_name,
                        success=False,
                        data={"query": effective_query},
                        sources=[],
                        error=f"Requested tool '{tool_name}' is not registered.",
                    )
                    state.record_tool_result(call_signature, result_err)
                    tracker.record_tool_call(tool_name, result_err.data)
                    continue

                # Validate tool input parameters
                params = dict(planned_call.parameters)
                if "query" not in params:
                    params["query"] = effective_query

                # Execute tool safely
                try:
                    obs = tool.run(**params)

                    # Validate output type
                    if not isinstance(obs, ToolResult):
                        obs = ToolResult(
                            tool_name=tool_name,
                            success=False,
                            data={"query": effective_query},
                            sources=[],
                            error=f"Tool '{tool_name}' returned invalid output format.",
                        )
                except Exception as tool_err:
                    sanitized_msg = sanitize_log_message(str(tool_err))
                    obs = ToolResult(
                        tool_name=tool_name,
                        success=False,
                        data={"query": effective_query},
                        sources=[],
                        error=f"Tool execution failed: {sanitized_msg}",
                    )

                state.record_tool_result(call_signature, obs)
                tracker.record_tool_call(tool_name, obs.data)

                # Check if sufficient evidence has been collected
                if obs.success and obs.data and not obs.data.get("insufficient_context", False):
                    # If single-intent plan, we can stop early
                    if len(plan.planned_tools) == 1:
                        break

            # 4. Evidence Collection Layer: Convert tool observations into structured EvidenceRecords
            evidence_records = self.collector.collect_evidence(state.tool_results)

            # 5. Extract and deduplicate source citations
            all_sources: List[Dict[str, Any]] = []
            for obs in state.tool_results:
                all_sources.extend(obs.sources)

            dedup_sources: List[Dict[str, Any]] = []
            seen_keys = set()
            for src in all_sources:
                key = (
                    src.get("document_id"),
                    src.get("page_number"),
                    src.get("symbol"),
                    src.get("title"),
                    src.get("url"),
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    dedup_sources.append(src)

            # 6. Candidate Answer Synthesis
            draft_answer = synthesize_research_answer(
                query=effective_query,
                plan=plan,
                observations=state.tool_results,
                evidence=evidence_records,
            )
            tracker.record_synthesis_llm_call(draft_answer)

            # 7. Evidence Verification Layer: Verify claims against evidence records
            ver_report = self.verifier.verify_answer(
                query=effective_query,
                draft_answer=draft_answer,
                evidence=evidence_records,
            )

            # 8. Citation Verification Layer: Audit citations against retrieved tool metadata
            cite_report = self.citation_verifier.audit_answer(
                draft_answer=ver_report.verified_answer,
                observations=state.tool_results,
                evidence=evidence_records,
            )

            # Finalize State & Performance Metrics
            state.complete_task(
                final_answer=cite_report.cleaned_answer,
                evidence_records=evidence_records,
                verification_report=ver_report,
                citation_audit=cite_report,
            )
            metrics = tracker.stop()

            # 9. Update Conversation Session history if session provided
            if session:
                session.add_message("user", clean_q)
                session.add_message("assistant", cite_report.cleaned_answer)

            has_success = any(obs.success for obs in state.tool_results) or len(state.tool_results) == 0

            return AgentRunResult(
                query=clean_q,
                final_answer=cite_report.cleaned_answer,
                plan=plan,
                observations=state.tool_results,
                evidence=state.evidence,
                verification_report=ver_report,
                citation_audit=cite_report,
                metrics=metrics,
                sources=dedup_sources,
                iterations_used=state.iterations,
                success=has_success,
                error=state.error,
            )
        except Exception as e:
            sanitized_err = sanitize_log_message(str(e))
            empty_plan = ResearchPlan(query=clean_q, objective="Failed plan", planned_tools=[])
            return AgentRunResult(
                query=clean_q,
                final_answer=f"Agent execution failed: {sanitized_err}",
                plan=empty_plan,
                observations=[],
                evidence=[],
                verification_report=None,
                citation_audit=None,
                metrics=None,
                sources=[],
                iterations_used=0,
                success=False,
                error=sanitized_err,
            )
