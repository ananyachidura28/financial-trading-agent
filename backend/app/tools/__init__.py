from typing import Dict
from backend.app.tools.base import BaseTool, ToolResult
from backend.app.tools.financial_rag_tool import FinancialRAGTool
from backend.app.tools.market_data_tool import MarketDataTool
from backend.app.tools.news_tool import NewsTool


def get_tool_registry() -> Dict[str, BaseTool]:
    """
    Return registry mapping tool names to initialized tool instances.
    """
    return {
        "financial_rag": FinancialRAGTool(),
        "market_data": MarketDataTool(),
        "news": NewsTool(),
    }


__all__ = [
    "ToolResult",
    "BaseTool",
    "FinancialRAGTool",
    "MarketDataTool",
    "NewsTool",
    "get_tool_registry",
]
