from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any


_SENSITIVE_KEY_MARKERS = (
    "authorization",
    "token",
    "secret",
    "password",
    "api_key",
    "apikey",
    "credential",
)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(isinstance(handler, logging.NullHandler) for handler in logger.handlers):
        logger.addHandler(logging.NullHandler())
    return logger


def log_event(
    logger: logging.Logger,
    level: str,
    event: str,
    message: str | None = None,
    **fields: Any,
) -> None:
    logger.log(_log_level(level), message or event, extra={"event": event, **_clean_fields(fields)})


def duration_ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def safe_preview(value: Any, max_chars: int = 200) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=True, default=str)
        except Exception:
            text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[:max_chars] + "...[truncated]"


def hash_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _clean_fields(fields: dict[str, Any]) -> dict[str, Any]:
    return {key: _json_safe(redact_if_sensitive(key, value)) for key, value in fields.items()}


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(redact_if_sensitive(str(key), item)) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def redact_if_sensitive(key: str, value: Any) -> Any:
    normalized = key.lower()
    if any(marker in normalized for marker in _SENSITIVE_KEY_MARKERS):
        return "[redacted]" if value not in (None, "") else value
    return value


def _log_level(level: str) -> int:
    return getattr(logging, str(level or "INFO").upper(), logging.INFO)

