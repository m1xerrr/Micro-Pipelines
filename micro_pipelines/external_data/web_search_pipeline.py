from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError

from micro_pipelines.infrastructure.tool_common import json_object_text, message_text, chat_model
from micro_pipelines.infrastructure.tool_types import ToolContext, ToolError, ToolExecutionResult
from micro_pipelines.infrastructure.config import settings
from micro_pipelines.infrastructure.logging import duration_ms_since, get_logger, hash_value, log_event, safe_preview


logger = get_logger(__name__)


class WebSearchArgs(BaseModel):
    request: str = Field(..., min_length=1)


class WebSearchDecision(BaseModel):
    is_sufficient: bool = False
    summary: str = ""
    next_query: str = ""
    reason: str = ""


def _web_model(model_name: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    return chat_model(
        model_name=model_name or settings.web_search_model,
        timeout_seconds=settings.web_search_timeout_seconds,
        temperature=temperature,
    )


WEB_SEARCH_SYSTEM_PROMPT = """You are a web-search micro-pipeline evaluator.
You do not answer the end user directly. Evaluate accumulated Tavily search snippets for the requested public/web information.

Rules:
- Decide whether the accumulated results are sufficient to produce a reliable, complete summary for the original request.
- If sufficient, write a high-quality, full summary in the same language as the original request.
- Keep source URLs out of the summary; links are returned separately by the tool.
- If insufficient, provide a better next search query.
- Do not invent facts not supported by the supplied snippets.
- Return only JSON with keys: is_sufficient, summary, next_query, reason."""


class WebSearchPipeline:
    tool_name = "web_search"
    tavily_url = "https://api.tavily.com/search"

    def __init__(
        self,
        model: ChatOpenAI | None = None,
        api_key: str | None = None,
        max_iterations: int | None = None,
        max_results: int | None = None,
    ) -> None:
        self.model = model or _web_model(settings.web_search_model, temperature=0.0)
        self.api_key = settings.tavily_api_key if api_key is None else api_key
        self.max_iterations = max(1, int(max_iterations or settings.web_search_max_iterations))
        self.max_results = max(1, min(int(max_results or settings.web_search_max_results), 20))

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
        started = time.perf_counter()
        try:
            parsed_args = WebSearchArgs.model_validate(arguments)
        except ValidationError as exc:
            raise ToolError("invalid_args", exc.errors()[0].get("msg", str(exc)), retriable=True) from exc
        if not self.api_key:
            raise ToolError(
                "missing_config",
                "MICRO_PIPELINES_TAVILY_API_KEY is required for web_search.",
                retriable=False,
            )

        original_request = parsed_args.request.strip()
        log_event(
            logger,
            "info",
            "web_search.started",
            request_preview=safe_preview(original_request, max_chars=220),
            request_hash=hash_value(original_request),
            max_iterations=self.max_iterations,
            max_results=self.max_results,
        )
        current_query = original_request
        queries: list[str] = []
        accumulated_results: list[dict[str, Any]] = []
        links: list[str] = []
        seen_links: set[str] = set()
        usage_credits = 0
        final_decision = WebSearchDecision(is_sufficient=False, summary="", next_query="", reason="")

        for iteration in range(1, self.max_iterations + 1):
            queries.append(current_query)
            query_started = time.perf_counter()
            log_event(
                logger,
                "info",
                "web_search.query.started",
                iteration=iteration,
                query_preview=safe_preview(current_query, max_chars=220),
                query_hash=hash_value(current_query),
            )
            search_response = await self._search_tavily(current_query)
            usage = search_response.get("usage")
            if isinstance(usage, dict):
                try:
                    usage_credits += int(usage.get("credits") or 0)
                except (TypeError, ValueError):
                    pass

            for result in search_response.get("results", []) or []:
                if not isinstance(result, dict):
                    continue
                url = str(result.get("url") or "").strip()
                if url and url not in seen_links:
                    seen_links.add(url)
                    links.append(url)
                accumulated_results.append(
                    {
                        "title": str(result.get("title") or "").strip(),
                        "url": url,
                        "content": str(result.get("content") or "").strip(),
                        "raw_content": str(result.get("raw_content") or "").strip(),
                        "score": result.get("score"),
                    }
                )
            log_event(
                logger,
                "info",
                "web_search.query.completed",
                iteration=iteration,
                duration_ms=duration_ms_since(query_started),
                result_count=len(search_response.get("results", []) or []),
                accumulated_result_count=len(accumulated_results),
                link_count=len(links),
            )

            eval_started = time.perf_counter()
            final_decision = await self._evaluate_results(
                original_request=original_request,
                current_query=current_query,
                queries=queries,
                accumulated_results=accumulated_results,
                iteration=iteration,
            )
            log_event(
                logger,
                "info",
                "web_search.evaluation.completed",
                iteration=iteration,
                duration_ms=duration_ms_since(eval_started),
                sufficient=final_decision.is_sufficient,
                next_query_hash=hash_value(final_decision.next_query) if final_decision.next_query else "",
                reason_preview=safe_preview(final_decision.reason, max_chars=180),
            )
            if final_decision.is_sufficient:
                break
            next_query = final_decision.next_query.strip()
            if not next_query or next_query in queries:
                next_query = f"{original_request} latest reliable sources details"
            current_query = next_query

        summary = final_decision.summary.strip()
        if not summary and accumulated_results:
            summary = await self._best_effort_summary(original_request, queries, accumulated_results)
        if not summary:
            summary = "No reliable web search summary could be produced from the available results."

        context_payload: dict[str, Any] = {
            "summary": summary,
            "links": links,
            "queries": queries,
            "result_count": len(accumulated_results),
            "iteration_count": len(queries),
            "sufficient": bool(final_decision.is_sufficient),
        }
        if usage_credits:
            context_payload["usage_credits"] = usage_credits
        log_event(
            logger,
            "info",
            "web_search.completed",
            duration_ms=duration_ms_since(started),
            query_count=len(queries),
            result_count=len(accumulated_results),
            link_count=len(links),
            sufficient=bool(final_decision.is_sufficient),
            usage_credits=usage_credits,
        )
        return ToolExecutionResult(
            context=context_payload,
            summary=f"Web search completed across {len(queries)} iteration(s) and {len(links)} source link(s).",
        )

    async def _search_tavily(self, query: str) -> dict[str, Any]:
        payload = {
            "query": query,
            "search_depth": "basic",
            "max_results": self.max_results,
            "include_raw_content": "text",
            "include_answer": False,
            "include_images": False,
            "include_usage": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=settings.web_search_timeout_seconds) as client:
                response = await client.post(self.tavily_url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ToolError(
                "timeout",
                f"web_search timed out after {settings.web_search_timeout_seconds:.0f}s.",
                retriable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolError("provider_error", f"Tavily request failed: {exc}", retriable=True) from exc

        if response.status_code in {401, 403}:
            raise ToolError("auth_error", "Tavily API authentication failed.", retriable=False)
        if response.status_code == 429:
            raise ToolError("rate_limited", "Tavily API rate limit was reached.", retriable=True)
        if response.status_code >= 400:
            raise ToolError(
                "provider_error",
                f"Tavily API error: status={response.status_code} body={response.text[:500]}",
                retriable=True,
            )
        try:
            data = response.json()
        except Exception as exc:
            raise ToolError("provider_error", "Tavily returned invalid JSON.", retriable=True) from exc
        return data if isinstance(data, dict) else {}

    async def _evaluate_results(
        self,
        *,
        original_request: str,
        current_query: str,
        queries: list[str],
        accumulated_results: list[dict[str, Any]],
        iteration: int,
    ) -> WebSearchDecision:
        payload = {
            "original_request": original_request,
            "current_query": current_query,
            "previous_queries": queries,
            "iteration": iteration,
            "max_iterations": self.max_iterations,
            "accumulated_results": [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": str(item.get("content", ""))[:1200],
                    "raw_content": str(item.get("raw_content", ""))[:2000],
                    "score": item.get("score"),
                }
                for item in accumulated_results[-20:]
            ],
        }
        try:
            response: AIMessage = await asyncio.wait_for(
                self.model.ainvoke(
                    [
                        SystemMessage(content=WEB_SEARCH_SYSTEM_PROMPT),
                        HumanMessage(content=json.dumps(payload, ensure_ascii=True, default=str)),
                    ]
                ),
                timeout=settings.web_search_timeout_seconds,
            )
            raw_text = message_text(response.content)
            parsed = json.loads(json_object_text(raw_text))
            return WebSearchDecision.model_validate(parsed)
        except TimeoutError as exc:
            raise ToolError(
                "timeout",
                f"web_search analysis timed out after {settings.web_search_timeout_seconds:.0f}s.",
                retriable=True,
            ) from exc
        except ToolError:
            raise
        except Exception:
            return WebSearchDecision(
                is_sufficient=False,
                summary="",
                next_query=f"{original_request} latest reliable sources details",
                reason="Evaluator returned invalid JSON; continuing with a refined search query.",
            )

    async def _best_effort_summary(
        self,
        original_request: str,
        queries: list[str],
        accumulated_results: list[dict[str, Any]],
    ) -> str:
        payload = {
            "original_request": original_request,
            "queries": queries,
            "accumulated_results": [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": str(item.get("content", ""))[:1200],
                    "raw_content": str(item.get("raw_content", ""))[:2000],
                }
                for item in accumulated_results[-20:]
            ],
        }
        try:
            response: AIMessage = await asyncio.wait_for(
                self.model.ainvoke(
                    [
                        SystemMessage(
                            content=(
                                "Write the best possible web-search summary from the supplied results. "
                                "Use the same language as the original request. Do not include URLs in the summary."
                            )
                        ),
                        HumanMessage(content=json.dumps(payload, ensure_ascii=True, default=str)),
                    ]
                ),
                timeout=settings.web_search_timeout_seconds,
            )
            return message_text(response.content)
        except Exception:
            return ""
