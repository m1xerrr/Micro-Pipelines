from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import urlsplit

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError

from micro_pipelines.file_analysis.media_utils import normalize_media_urls
from micro_pipelines.infrastructure.tool_common import message_text, chat_model
from micro_pipelines.infrastructure.tool_types import ToolContext, ToolError, ToolExecutionResult
from micro_pipelines.infrastructure.config import settings
from micro_pipelines.infrastructure.logging import duration_ms_since, get_logger, hash_value, log_event, safe_preview


logger = get_logger(__name__)


MEDIA_ANALYSIS_SYSTEM_PROMPT = """You are a media-analysis micro-pipeline.
Analyze only the supplied media URLs. Do not answer the end user directly.

Rules:
- Describe visible content, screenshots, charts, UI state, documents, labels, tables, and notable visual details.
- Extract visible text, numbers, dates, symbols, account/portfolio identifiers, chart axes, legends, and warnings when present.
- If something is unclear, say it is unclear. Do not invent hidden values.
- If media is inaccessible or unsupported, report that limitation.
- Match the user's language when practical.
- Return concise structured plain text with per-media observations and a short summary."""


class AnalyzeMediaArgs(BaseModel):
    request: str = Field(..., min_length=1)
    media_urls: list[str] = Field(..., min_length=1)


def _media_model(model_name: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    return chat_model(
        model_name=model_name or settings.media_model,
        timeout_seconds=settings.media_model_timeout_seconds,
        temperature=temperature,
    )


class MediaAnalysisPipeline:
    tool_name = "analyze_media"

    def __init__(self, model: ChatOpenAI | None = None) -> None:
        self.model = model or _media_model(settings.media_model, temperature=0.0)

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
        started = time.perf_counter()
        try:
            parsed_args = AnalyzeMediaArgs.model_validate(arguments)
        except ValidationError as exc:
            raise ToolError("invalid_args", exc.errors()[0].get("msg", str(exc)), retriable=True) from exc

        media_urls = normalize_media_urls([], parsed_args.media_urls, max_urls=settings.media_max_urls)
        if not media_urls:
            raise ToolError("invalid_args", "No valid http(s) media URLs were provided.", retriable=True)

        request = parsed_args.request.strip()
        log_event(
            logger,
            "info",
            "media_analysis.started",
            model=settings.media_model,
            request_preview=safe_preview(request, max_chars=220),
            media_count=len(media_urls),
            media_url_hashes=[hash_value(url) for url in media_urls],
        )

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Media analysis request: {request}\n\n"
                    "Analyze each media item by index. Extract visible text, numbers, chart/table structure, "
                    "UI state, trading/account references, and limitations."
                ),
            }
        ]
        for index, url in enumerate(media_urls, start=1):
            content.append({"type": "text", "text": f"Media item {index}: {_safe_url(url)}"})
            content.append({"type": "image_url", "image_url": {"url": url}})

        try:
            response = await asyncio.wait_for(
                self.model.ainvoke(
                    [
                        SystemMessage(content=MEDIA_ANALYSIS_SYSTEM_PROMPT),
                        HumanMessage(content=content),
                    ]
                ),
                timeout=settings.media_model_timeout_seconds,
            )
        except TimeoutError as exc:
            raise ToolError(
                "timeout",
                f"analyze_media timed out after {settings.media_model_timeout_seconds:.0f}s.",
                retriable=True,
            ) from exc
        except Exception as exc:
            raise ToolError("provider_error", f"analyze_media model call failed: {exc}", retriable=True) from exc

        summary = message_text(response.content)
        if not summary:
            raise ToolError("provider_error", "analyze_media returned an empty summary.", retriable=True)

        context_payload = {
            "summary": summary,
            "media_count": len(media_urls),
            "media": [
                {
                    "index": index,
                    "url_hash": hash_value(url),
                    "url_host": urlsplit(url).netloc,
                }
                for index, url in enumerate(media_urls, start=1)
            ],
        }
        log_event(
            logger,
            "info",
            "media_analysis.completed",
            model=settings.media_model,
            duration_ms=duration_ms_since(started),
            media_count=len(media_urls),
            summary_chars=len(summary),
        )
        return ToolExecutionResult(
            context=context_payload,
            summary=f"Media analysis completed for {len(media_urls)} item(s).",
        )


def _safe_url(url: str) -> str:
    parsed = urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        return url
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
