from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolContext:
    authorization: str | None = None
    analysis_context: Any = None
    data_store: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolExecutionResult:
    context: dict[str, Any]
    summary: str
    artifact: dict[str, Any] | None = None


class ToolError(RuntimeError):
    def __init__(self, error_type: str, error_message: str, retriable: bool = False) -> None:
        super().__init__(error_message)
        self.error_type = error_type
        self.error_message = error_message
        self.retriable = retriable

    def payload(self, tool_name: str) -> dict[str, Any]:
        return {
            "tool_name": tool_name,
            "status": "error",
            "error_type": self.error_type,
            "error_message": self.error_message,
            "retriable": self.retriable,
        }
