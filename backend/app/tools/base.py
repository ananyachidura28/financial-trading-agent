from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """
    Standardized result interface returned by all agent research tools.
    """
    tool_name: str = Field(..., description="Name of the executing tool")
    success: bool = Field(..., description="True if execution succeeded, False otherwise")
    data: Any = Field(default_factory=dict, description="Structured payload or query response")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Source attributions/citations")
    timestamp: Optional[str] = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of execution"
    )
    error: Optional[str] = Field(None, description="Error message if execution failed")


class BaseTool(ABC):
    """
    Abstract Base Class for all standardized research tools.
    """
    name: str
    description: str

    @abstractmethod
    def run(self, query: str, **kwargs) -> ToolResult:
        """
        Execute the tool with the given query and optional keyword arguments.
        Returns a standardized ToolResult instance.
        """
        pass
