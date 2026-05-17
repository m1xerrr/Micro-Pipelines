from __future__ import annotations

import json
from typing import Any

from langchain_openai import ChatOpenAI

from micro_pipelines.infrastructure.config import settings


def chat_model(
    *,
    model_name: str,
    timeout_seconds: float,
    temperature: float = 0.0,
) -> ChatOpenAI:
    provider_config: dict[str, Any] = {
        "sort": settings.openrouter_provider_sort,
        "allow_fallbacks": True,
    }
    if settings.openrouter_require_parameters:
        provider_config["require_parameters"] = True
    return ChatOpenAI(
        model=model_name,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=temperature,
        request_timeout=timeout_seconds,
        extra_body={"provider": provider_config},
    )


def message_text(content: Any) -> str:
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


def json_object_text(text: str) -> str:
    value = (text or "").strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    if value.startswith("{") and value.endswith("}"):
        return value
    start = value.find("{")
    end = value.rfind("}")
    if start != -1 and end > start:
        return value[start : end + 1]
    return value


def compact(value: Any, max_chars: int = 1200) -> str:
    text = json.dumps(value, ensure_ascii=True, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"

