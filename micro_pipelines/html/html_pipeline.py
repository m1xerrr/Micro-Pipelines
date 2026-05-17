from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from micro_pipelines.infrastructure.config import settings
from micro_pipelines.infrastructure.id import new_id
from micro_pipelines.infrastructure.logging import duration_ms_since, get_logger, log_event, safe_preview


logger = get_logger(__name__)


class LocalPipelineError(RuntimeError):
    pass


CHART_PROMPT_TIMEOUT_SECONDS = 30.0


DEFAULT_HTML_STYLE_BRIEF = """Default analytics UI style:
- Compact analytics UI, not a landing page.
- Default dark theme: app background #090909, card #101011, surfaces #1c1c1e/#292929/#3e3e3e, border #292929.
- Typography: Geist or system sans-serif, tabular numbers for metrics, JetBrains Mono only for code-like values.
- Text: near-white high emphasis, neutral gray mid emphasis, #515151 low emphasis.
- Accents: blue #007aff, green #56b683, red #f18169, orange #ff6f00, yellow #ffcc00.
- Layout: dense, scannable, responsive, 8px spacing rhythm, 8-12px card radius, subtle borders.
- Type scale: 12px labels, 14px body/table, 18px section titles, 20-24px artifact title.
- Use green for profit/success, red for loss/error, orange/yellow for warnings, blue for primary highlights.
- Avoid decorative gradients, blobs, marketing hero layouts, external images, and one-color monotone screens."""


HTML_SYSTEM_PROMPT = """You are an HTML artifact micro-pipeline.
Generate one polished, self-contained HTML artifact for sandboxed iframe rendering.

Hard requirements:
- Output HTML only. No markdown, no commentary, no JSON wrapper.
- Use exactly the raw data supplied by the caller. Do not invent metrics.
- The requested visualization description is binding and authoritative. Do not replace the requested chart idea with another chart type.
- If the description names a chart type, render that chart type. For example, a requested bubble chart MUST produce a bubble chart, not KPI cards or bars.
- If an exact encoding is impossible from raw data, derive the required grouped metrics from raw rows when possible; if still impossible, render the requested chart shell with only available points and a prominent data-limitation note.
- For bubble charts: use SVG circles; map X/Y/size/color exactly as requested, include axis labels, scales, legend, and label each bubble.
- For bar/line/scatter/heatmap/table requests: preserve the requested dimensions, grouping, sorting, color semantics, and title.
- Use inline CSS only.
- Keep the entire HTML artifact under 12,000 characters.
- Prioritize the requested main chart first. KPI cards and short insight tables are optional support, never a replacement for the requested chart.
- Do not use JavaScript, script tags, event handlers, iframes, object/embed tags, external links, external fonts, remote assets, images, audio, or video.
- Native HTML/CSS/SVG visualizations are allowed and encouraged.
- Do not create internal scroll containers for main content.
- Do not set tiny fixed heights on the main artifact. Let content determine height.
- If the context note says data is stale/history-based, render a prominent warning inside the artifact.
- If the raw data is insufficient, render a clear limited-data state instead of hallucinating.
- Follow the default analytics UI style brief."""


CHART_PROMPT_SYSTEM_PROMPT = """You are a chart prompt assembler.
Your job is to prepare one plain-text prompt for the downstream HTML chart generator.

Input:
- The exact visualization requested by the caller.
- Full raw caller-provided data.
- Optional context/warnings.
- Default analytics UI style.

Rules:
- Return plain text only. Do not return JSON, markdown fences, or HTML.
- Do not generate the final HTML. Prepare the best possible prompt for the HTML generator.
- Preserve the requested chart idea exactly. If the request says bubble chart, the downstream prompt must require a bubble chart.
- Extract, derive, and include only the data needed for the requested chart, but include enough rows/aggregates to make the chart accurate.
- If raw rows are available, compute chart-ready aggregates from them when possible.
- For bubble charts by instrument/pair, derive per-pair winrate, profit factor, total volume, net PnL, trade count, and PnL sign from the raw trades when possible.
- If exact fields are missing, clearly describe the limitation and instruct the generator to keep the requested chart type with available points/annotations instead of switching chart types.
- Include the design constraints and HTML safety rules the generator must obey.
- The output prompt should be self-contained: the downstream generator should not need the original raw_data object."""


def _chat_model(
    model_name: str | None = None,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    request_timeout: float | None = None,
) -> ChatOpenAI:
    provider_config: dict[str, Any] = {"sort": settings.openrouter_provider_sort}
    if settings.html_model_provider_only:
        provider_config["only"] = [
            item.strip()
            for item in settings.html_model_provider_only.split(",")
            if item.strip()
        ]
    if settings.html_model_provider_order:
        provider_config["order"] = [
            item.strip()
            for item in settings.html_model_provider_order.split(",")
            if item.strip()
        ]
    if settings.html_model_provider_quantizations:
        provider_config["quantizations"] = [
            item.strip()
            for item in settings.html_model_provider_quantizations.split(",")
            if item.strip()
        ]
    provider_config["allow_fallbacks"] = True if settings.html_model_allow_fallbacks is None else settings.html_model_allow_fallbacks
    if settings.openrouter_require_parameters:
        provider_config["require_parameters"] = True
    return ChatOpenAI(
        model=model_name or settings.html_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=temperature,
        request_timeout=request_timeout or settings.html_model_timeout_seconds,
        max_tokens=max_tokens or settings.html_model_max_tokens,
        extra_body={"provider": provider_config},
    )


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _strip_markdown_fences(text: str) -> str:
    value = (text or "").strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    return value


def _compact_sample(value: Any, max_chars: int = 50000) -> str:
    text = json.dumps(value, ensure_ascii=True, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def _json_dumps_full(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, default=str)


_BLOCKED_HTML_PATTERNS = (
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"<\s*iframe\b", re.IGNORECASE),
    re.compile(r"<\s*object\b", re.IGNORECASE),
    re.compile(r"<\s*embed\b", re.IGNORECASE),
    re.compile(r"<\s*link\b", re.IGNORECASE),
    re.compile(r"<\s*(img|video|audio|source)\b", re.IGNORECASE),
    re.compile(r"\son[a-z]+\s*=", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"data\s*:\s*text/html", re.IGNORECASE),
    re.compile(r"https?://", re.IGNORECASE),
)


def _is_safe_html(content: str) -> bool:
    return _html_validation_error(content) is None


def _html_validation_error(content: str) -> str | None:
    if not isinstance(content, str):
        return "content is not a string"
    value = content.strip()
    if len(value) < 80 or "<" not in value or ">" not in value:
        return "content is too short or not HTML"
    for pattern in _BLOCKED_HTML_PATTERNS:
        if pattern.search(value):
            return f"blocked pattern: {pattern.pattern}"
    return None


def _sanitize_html(content: str) -> str:
    value = _strip_markdown_fences(content)
    value = re.sub(r"<\s*script\b.*?<\s*/\s*script\s*>", "", value, flags=re.IGNORECASE | re.DOTALL)
    value = re.sub(r"\son[a-z]+\s*=\s*(['\"]).*?\1", "", value, flags=re.IGNORECASE | re.DOTALL)
    value = re.sub(r"\son[a-z]+\s*=\s*[^\s>]+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"javascript\s*:", "", value, flags=re.IGNORECASE)
    value = re.sub(r"https?://[^\s\"'<>)]+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"<\s*(iframe|object|embed)\b.*?<\s*/\s*\1\s*>", "", value, flags=re.IGNORECASE | re.DOTALL)
    value = re.sub(r"<\s*(iframe|object|embed)\b[^>]*>", "", value, flags=re.IGNORECASE)
    value = re.sub(r"<\s*link\b[^>]*>", "", value, flags=re.IGNORECASE)
    value = re.sub(r"<\s*(img|video|audio|source)\b[^>]*>", "", value, flags=re.IGNORECASE)
    return value.strip()


class GenerateHtmlArtifactPipeline:
    tool_name = "generate_html"

    async def run(self, arguments: dict[str, Any], data: Any | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        description = str(arguments.get("description") or arguments.get("request") or "").strip()
        if not description:
            raise LocalPipelineError("generate_html requires a visualization description.")
        title = str(arguments.get("title") or description or "Generated HTML artifact").strip()[:160]
        source_data = data if data is not None else arguments.get("raw_data")
        if source_data is None:
            source_data = arguments.get("data")
        if source_data in (None, "", [], {}):
            raise LocalPipelineError("generate_html requires raw data.")
        context_note = str(arguments.get("context_note") or "").strip()
        log_event(
            logger,
            "info",
            "html.pipeline.started",
            title_preview=safe_preview(title, max_chars=120),
            description_preview=safe_preview(description, max_chars=220),
            source_data_chars=len(_compact_sample(source_data, max_chars=200000)),
            has_context_note=bool(context_note),
        )

        chart_prompt = await self._build_chart_prompt(
            description=description,
            title=title,
            source_data=source_data,
            context_note=context_note,
        )
        content = await self._generate_html(chart_prompt)
        try:
            requested_height = int(arguments.get("height") or 760)
        except (TypeError, ValueError):
            requested_height = 760
        height = max(400, min(requested_height, 1800))
        artifact_id = new_id()
        artifact_summary = f"HTML visualization generated for: {description}"
        summary = f"HTML artifact generated: {title}"
        log_event(
            logger,
            "info",
            "html.artifact.created",
            duration_ms=duration_ms_since(started),
            artifact_id=artifact_id,
            title_preview=safe_preview(title, max_chars=120),
            html_chars=len(content),
            height=height,
        )
        return {
            "artifact": {
                "artifact_id": artifact_id,
                "source_tool": self.tool_name,
                "artifact_type": "html",
                "title": title,
                "summary": summary,
                "payload": {
                    "content": content,
                    "height": height,
                },
            },
            "context": {
                "artifact_id": artifact_id,
                "artifact_type": "html",
                "summary": summary,
                "artifact_summary": artifact_summary,
                "visual_elements": {
                    "chart_type": "html",
                    "data_points": None,
                    "description": description,
                },
                "title": title,
            },
            "summary": summary,
        }

    async def _build_chart_prompt(
        self,
        description: str,
        title: str,
        source_data: Any,
        context_note: str,
    ) -> str:
        if not settings.openrouter_api_key or not settings.html_model:
            raise LocalPipelineError(
                "generate_html requires MICRO_PIPELINES_OPENROUTER_API_KEY and an HTML model."
            )

        started = time.perf_counter()
        log_event(
            logger,
            "info",
            "html.prompt.started",
            model=settings.html_model,
            title_preview=safe_preview(title, max_chars=120),
            description_preview=safe_preview(description, max_chars=220),
        )
        model = _chat_model(
            settings.html_model,
            temperature=0.0,
            max_tokens=min(settings.html_model_max_tokens, 6000),
            request_timeout=CHART_PROMPT_TIMEOUT_SECONDS,
        )
        prompt_payload = {
            "title": title,
            "description": description,
            "context_note": context_note,
            "raw_data": source_data,
            "design_style": DEFAULT_HTML_STYLE_BRIEF,
            "html_safety_rules": (
                "The downstream generator must return self-contained HTML only with inline CSS/native SVG, "
                "no JavaScript, no external URLs/assets, no iframes/object/embed/media tags, no markdown fences."
            ),
            "task": "Create the plain-text prompt that will be sent to the HTML chart generator.",
        }
        try:
            response = await asyncio.wait_for(
                model.ainvoke(
                    [
                        SystemMessage(content=CHART_PROMPT_SYSTEM_PROMPT),
                        HumanMessage(content=_json_dumps_full(prompt_payload)),
                    ]
                ),
                timeout=CHART_PROMPT_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            raise LocalPipelineError(
                f"chart prompt assembly timed out after {CHART_PROMPT_TIMEOUT_SECONDS:.0f}s."
            ) from exc
        except Exception as exc:
            raise LocalPipelineError(f"chart prompt assembly failed: {exc}") from exc

        chart_prompt = _message_text(response.content)
        if not chart_prompt:
            raise LocalPipelineError("chart prompt assembly returned an empty prompt.")
        log_event(
            logger,
            "info",
            "html.prompt.completed",
            model=settings.html_model,
            duration_ms=duration_ms_since(started),
            prompt_chars=len(chart_prompt),
        )
        return chart_prompt

    async def _generate_html(self, chart_prompt: str) -> str:
        if not settings.openrouter_api_key or not settings.html_model:
            raise LocalPipelineError(
                "generate_html requires MICRO_PIPELINES_OPENROUTER_API_KEY and an HTML model."
            )

        model = _chat_model(
            settings.html_model,
            temperature=0.1,
            max_tokens=min(settings.html_model_max_tokens, 7000),
            request_timeout=settings.html_model_timeout_seconds,
        )
        base_prompt = (
            f"{chart_prompt}\n\n"
            "Return compact HTML under 12,000 characters. Requested main chart first; "
            "optional compact KPI grid and short insight table only if useful. "
            "Return only final HTML."
        )
        prompt_payload = {
            "chart_generation_prompt": base_prompt,
        }
        last_content = ""
        last_error = "generate_html produced unsafe or invalid HTML."
        for attempt in range(2):
            attempt_started = time.perf_counter()
            log_event(
                logger,
                "info",
                "html.generation.started",
                model=settings.html_model,
                attempt=attempt + 1,
                chart_prompt_chars=len(chart_prompt),
            )
            system_prompt = HTML_SYSTEM_PROMPT
            current_payload = dict(prompt_payload)
            if attempt:
                system_prompt += (
                    "\n\nRetry correction: the previous output failed server-side HTML validation. "
                    "Return a minimal but complete HTML document now. Keep the requested chart type and encodings. "
                    "Use native SVG/CSS for the main chart. Avoid script, event handlers, iframes, object/embed/link/media tags, "
                    "javascript:, http/https URLs, markdown fences, and non-HTML commentary."
                )
                current_payload["chart_generation_prompt"] = (
                    f"{base_prompt}\n\n"
                    "Retry requirements: return valid HTML under 8,000 characters. "
                    "Keep the requested main chart first. No giant tables."
                )
                current_payload["previous_invalid_output_preview"] = last_content[:1000]
            try:
                response = await asyncio.wait_for(
                    model.ainvoke(
                        [
                            SystemMessage(content=system_prompt),
                            HumanMessage(content=json.dumps(current_payload, ensure_ascii=True, default=str)),
                        ]
                    ),
                    timeout=settings.html_model_timeout_seconds,
                )
            except Exception as exc:
                raise LocalPipelineError(f"generate_html model call failed: {exc}") from exc

            last_content = _message_text(response.content)
            # Sanitizer is intentionally disabled while we evaluate raw model HTML in tests.
            # content = _sanitize_html(last_content)
            content = last_content
            validation_error = _html_validation_error(content)
            if validation_error is None:
                log_event(
                    logger,
                    "info",
                    "html.generation.completed",
                    model=settings.html_model,
                    attempt=attempt + 1,
                    duration_ms=duration_ms_since(attempt_started),
                    html_chars=len(content),
                    sanitizer_enabled=False,
                )
                return content
            last_error = (
                f"generate_html produced unsafe or invalid HTML ({validation_error}). "
                f"Preview: {content[:500]}"
            )
            log_event(
                logger,
                "warning",
                "html.validation.failed",
                model=settings.html_model,
                attempt=attempt + 1,
                duration_ms=duration_ms_since(attempt_started),
                validation_error=validation_error,
                html_chars=len(content),
                sanitizer_enabled=False,
            )
        raise LocalPipelineError(last_error)
