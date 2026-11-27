"""
Extensible Tool Registry (Phase 5 — Agentic Capabilities)
=========================================================
Manages callable tools with OpenAI/Groq function-calling schema export,
latency instrumentation, and safe error handling.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    output: Any
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]
    requires_ack: bool = False  # True for network/slow tools (>200ms)

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Central registry for Sara's agentic tools."""

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute(self, name: str, **kwargs: Any) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                success=False,
                output=None,
                error=f"Unknown tool: {name}",
            )
        t0 = time.perf_counter()
        try:
            res = tool.handler(**kwargs)
            return ToolResult(
                tool_name=name,
                success=True,
                output=res,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as e:
            return ToolResult(
                tool_name=name,
                success=False,
                output=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=str(e),
            )
