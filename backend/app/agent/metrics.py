import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class AgentPerformanceMetrics(BaseModel):
    """
    Structured metrics container measuring research agent resource usage, timing, and call counts.
    Contains zero API keys, secrets, or sensitive user tokens.
    """
    task_id: str = Field(..., description="Unique request identifier")
    llm_calls_count: int = Field(0, description="Total number of LLM generation calls executed")
    embedding_calls_count: int = Field(0, description="Total number of vector embedding calls executed")
    external_api_calls_count: int = Field(0, description="Total number of external HTTP API calls executed (Finnhub, NewsAPI)")
    retrieval_operations_count: int = Field(0, description="Total number of database vector/keyword retrieval operations")
    tool_calls_count: int = Field(0, description="Total number of agent tool calls executed")
    approximate_context_size_chars: int = Field(0, description="Approximate total character length of context passed to synthesis")
    execution_time_ms: float = Field(0.0, description="Total wall-clock execution time in milliseconds")
    tool_breakdown: Dict[str, int] = Field(default_factory=dict, description="Count breakdown by tool name")

    def to_safe_dict(self) -> Dict[str, Any]:
        """
        Return metrics as a dictionary guaranteed to contain zero secret keys.
        """
        raw = self.model_dump()
        # Redact any accidental string matches just in case
        for k, v in raw.items():
            if isinstance(v, str) and ("key" in k.lower() or "secret" in k.lower() or "token" in k.lower()):
                raw[k] = "[REDACTED]"
        return raw


class AgentPerformanceTracker:
    """
    Performance and resource tracking context manager for a research agent execution run.
    """

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.llm_calls: int = 0
        self.embedding_calls: int = 0
        self.external_api_calls: int = 0
        self.retrieval_operations: int = 0
        self.tool_calls: int = 0
        self.context_chars: int = 0
        self.tool_breakdown: Dict[str, int] = {}

    def start(self):
        """Start wall-clock performance timer."""
        self.start_time = time.perf_counter()

    def stop(self) -> AgentPerformanceMetrics:
        """Stop wall-clock timer and compute final performance metrics."""
        self.end_time = time.perf_counter()
        elapsed_ms = round((self.end_time - self.start_time) * 1000.0, 2)

        return AgentPerformanceMetrics(
            task_id=self.task_id,
            llm_calls_count=self.llm_calls,
            embedding_calls_count=self.embedding_calls,
            external_api_calls_count=self.external_api_calls,
            retrieval_operations_count=self.retrieval_operations,
            tool_calls_count=self.tool_calls,
            approximate_context_size_chars=self.context_chars,
            execution_time_ms=elapsed_ms,
            tool_breakdown=dict(self.tool_breakdown),
        )

    def record_tool_call(self, tool_name: str, obs_data: Optional[Dict[str, Any]] = None):
        """Record tool execution call metrics and breakdown."""
        self.tool_calls += 1
        self.tool_breakdown[tool_name] = self.tool_breakdown.get(tool_name, 0) + 1

        if tool_name == "financial_rag":
            self.retrieval_operations += 1
            self.embedding_calls += 1
            self.llm_calls += 1
        elif tool_name == "market_data":
            self.external_api_calls += 1
        elif tool_name == "news":
            self.external_api_calls += 1

        if obs_data:
            content_str = str(obs_data)
            self.context_chars += len(content_str)

    def record_planner_llm_call(self):
        """Record LLM call executed during plan generation."""
        self.llm_calls += 1

    def record_synthesis_llm_call(self, synthesized_text: str):
        """Record LLM call executed during final answer synthesis."""
        self.llm_calls += 1
        self.context_chars += len(synthesized_text)
