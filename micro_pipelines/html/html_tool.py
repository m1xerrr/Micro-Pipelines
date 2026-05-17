from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from micro_pipelines.html.html_pipeline import GenerateHtmlArtifactPipeline, LocalPipelineError
from micro_pipelines.infrastructure.tool_types import ToolContext, ToolError, ToolExecutionResult
from micro_pipelines.infrastructure.config import settings
from micro_pipelines.infrastructure.logging import duration_ms_since, get_logger, log_event, safe_preview


logger = get_logger(__name__)


class GenerateHtmlArgs(BaseModel):
    description: str = Field(..., min_length=10)
    data_handle: str = Field(..., pattern=r"^data_[a-f0-9-]+$")
    context_note: str | None = None
    title: str | None = None
    height: int | None = Field(None, ge=400, le=2000)


class GenerateHtmlTool:
    tool_name = "generate_html"

    def __init__(self, pipeline: GenerateHtmlArtifactPipeline | None = None) -> None:
        self.pipeline = pipeline or GenerateHtmlArtifactPipeline()

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
        started = time.perf_counter()
        try:
            parsed_args = GenerateHtmlArgs.model_validate(arguments)
        except ValidationError as exc:
            raise ToolError("invalid_args", exc.errors()[0].get("msg", str(exc)), retriable=True) from exc
        raw_data = context.data_store.get(parsed_args.data_handle)
        if raw_data is None:
            raise ToolError("data_handle_expired", "The provided data_handle is missing or expired.", retriable=True)
        log_event(
            logger,
            "info",
            "html_tool.started",
            data_handle=parsed_args.data_handle,
            description_preview=safe_preview(parsed_args.description, max_chars=220),
            raw_data_chars=len(json.dumps(raw_data, ensure_ascii=True, default=str)),
        )
        context_note = (parsed_args.context_note or "").strip()
        if isinstance(raw_data, dict) and raw_data.get("summary_only") and not context_note:
            context_note = (
                "Only compact summary data is available for this artifact; "
                "show this limitation inside the HTML."
            )
        pipeline_arguments = {
            "description": parsed_args.description,
            "data_handle": parsed_args.data_handle,
            "title": parsed_args.title,
            "height": parsed_args.height,
            "raw_data": raw_data,
            "context_note": context_note,
        }
        try:
            html_total_timeout = settings.html_model_timeout_seconds + 35.0
            result = await asyncio.wait_for(
                self.pipeline.run(pipeline_arguments, data=raw_data),
                timeout=html_total_timeout,
            )
        except asyncio.TimeoutError as exc:
            raise ToolError(
                "timeout",
                f"generate_html timed out after {html_total_timeout:.0f}s.",
                retriable=True,
            ) from exc
        except LocalPipelineError as exc:
            message = str(exc) or exc.__class__.__name__
            error_type = "validation_failed"
            if (
                "model call failed" in message.lower()
                or "prompt assembly failed" in message.lower()
                or "requires micro_pipelines_openrouter_api_key" in message.lower()
            ):
                error_type = "provider_error"
            if "timed out" in message.lower():
                error_type = "timeout"
            raise ToolError(error_type, message, retriable=True) from exc
        payload = result["artifact"].get("payload") or {}
        content = payload.get("content") if isinstance(payload, dict) else None
        log_event(
            logger,
            "info",
            "html_tool.completed",
            duration_ms=duration_ms_since(started),
            artifact_id=result["artifact"].get("artifact_id"),
            title_preview=safe_preview(result["artifact"].get("title"), max_chars=120),
            html_chars=len(content) if isinstance(content, str) else None,
        )
        return ToolExecutionResult(
            context=result["context"],
            summary=str(result["summary"]),
            artifact=result["artifact"],
        )
