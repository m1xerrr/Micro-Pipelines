from __future__ import annotations

import re
from urllib.parse import urlsplit


_URL_RE = re.compile(r"https?://[^\s<>()\"']+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".,;:!?)]}"


def extract_media_candidate_urls(text: str, max_urls: int = 12) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_RE.finditer(text or ""):
        url = match.group(0).rstrip(_TRAILING_PUNCTUATION)
        if not _is_http_url(url) or url in seen:
            continue
        seen.add(url)
        urls.append(url)
        if len(urls) >= max_urls:
            break
    return urls


def normalize_media_urls(attached_urls: list[str], candidate_urls: list[str], max_urls: int) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for url in [*(attached_urls or []), *(candidate_urls or [])]:
        normalized = str(url or "").strip()
        if not normalized or normalized in seen or not _is_http_url(normalized):
            continue
        seen.add(normalized)
        urls.append(normalized)
        if len(urls) >= max_urls:
            break
    return urls


def _is_http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
    except Exception:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
