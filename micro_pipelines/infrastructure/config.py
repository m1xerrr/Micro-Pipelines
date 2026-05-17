from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str = "") -> str:
    return os.getenv(f"MICRO_PIPELINES_{name}") or os.getenv(name) or default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str = _env("OPENROUTER_API_KEY")
    openrouter_base_url: str = _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    openrouter_provider_sort: str = _env("OPENROUTER_PROVIDER_SORT", "throughput")
    openrouter_require_parameters: bool = _env_bool("OPENROUTER_REQUIRE_PARAMETERS", True)

    html_model: str = _env("HTML_MODEL", "minimax/minimax-m2.7")
    html_model_provider_only: str = _env("HTML_MODEL_PROVIDER_ONLY")
    html_model_provider_order: str = _env("HTML_MODEL_PROVIDER_ORDER")
    html_model_provider_quantizations: str = _env("HTML_MODEL_PROVIDER_QUANTIZATIONS")
    html_model_allow_fallbacks: bool = _env_bool("HTML_MODEL_ALLOW_FALLBACKS", True)
    html_model_max_tokens: int = _env_int("HTML_MODEL_MAX_TOKENS", 16000)
    html_model_timeout_seconds: float = _env_float("HTML_MODEL_TIMEOUT_SECONDS", 90.0)

    web_search_model: str = _env("WEB_SEARCH_MODEL", "minimax/minimax-m2.7")
    web_search_max_iterations: int = _env_int("WEB_SEARCH_MAX_ITERATIONS", 3)
    web_search_max_results: int = _env_int("WEB_SEARCH_MAX_RESULTS", 5)
    web_search_timeout_seconds: float = _env_float("WEB_SEARCH_TIMEOUT_SECONDS", 60.0)
    tavily_api_key: str = _env("TAVILY_API_KEY")

    media_model: str = _env("MEDIA_MODEL", "google/gemini-3.1-flash-lite")
    media_model_timeout_seconds: float = _env_float("MEDIA_MODEL_TIMEOUT_SECONDS", 60.0)
    media_max_urls: int = _env_int("MEDIA_MAX_URLS", 6)

    log_level: str = _env("LOG_LEVEL", "INFO")
    log_json: bool = _env_bool("LOG_JSON", False)


settings = Settings()
