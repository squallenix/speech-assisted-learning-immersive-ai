"""Core search provider protocol, normalized result schema, query classification, and URL normalization."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

SearchCategory = Literal["breaking", "general", "academic", "documentation", "reference"]

CATEGORY_TTL_SECONDS: dict[SearchCategory, int] = {
    "breaking": 300,
    "general": 1800,
    "academic": 21600,
    "documentation": 86400,
    "reference": 604800,
}

_TRACKING_PARAM_PREFIXES = ("utm_", "fbclid", "gclid", "mc_")
_ARXIV_PDF_RE = re.compile(r"^/pdf/([^/]+?)(?:\.pdf)?/?$", re.IGNORECASE)

_ACADEMIC_KEYWORDS = (
    "paper",
    "arxiv",
    "research",
    "technique",
    "techniques",
    "algorithm",
    "benchmark",
    "survey",
    "dataset",
    "neural",
    "transformer",
    "defect detection",
    "test-time",
    "ttl",
    "method",
    "methods",
    "study",
    "model",
    "architecture",
    "citation",
    "doi",
    "preprint",
    "journal",
)

_DOC_KEYWORDS = (
    "docs",
    "documentation",
    "api",
    "sdk",
    "reference",
    "python",
    "sqlite",
    "pyside",
    "chromadb",
    "faster-whisper",
    "kokoro",
    "pydantic",
    "httpx",
    "syntax",
    "library",
)

_BREAKING_KEYWORDS = (
    "today",
    "news",
    "price",
    "weather",
    "stock",
    "release notes",
    "breaking",
    "outage",
)


class SearchProviderError(RuntimeError):
    """Recoverable error returned by a single search provider."""


@dataclass(slots=True)
class NormalizedSearchResult:
    title: str
    url: str
    snippet: str = ""
    provider: str = ""
    published_date: str | None = None
    score: float = 0.0
    is_academic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizedSearchResult:
        return cls(
            title=str(data.get("title") or ""),
            url=str(data.get("url") or ""),
            snippet=str(data.get("snippet") or ""),
            provider=str(data.get("provider") or ""),
            published_date=(str(data["published_date"]) if data.get("published_date") else None),
            score=float(data.get("score") or 0.0),
            is_academic=bool(data.get("is_academic", False)),
        )


@runtime_checkable
class SearchProvider(Protocol):
    @property
    def name(self) -> str: ...

    def is_configured(self) -> bool: ...

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]: ...


def classify_search_query(query: str) -> SearchCategory:
    """Classify a search query to pick optimal provider order and cache TTL."""
    lower = f" {query.strip().lower()} "
    if any(kw in lower for kw in _ACADEMIC_KEYWORDS):
        return "academic"
    if any(kw in lower for kw in _DOC_KEYWORDS):
        return "documentation"
    if any(kw in lower for kw in _BREAKING_KEYWORDS):
        return "breaking"
    return "general"


def normalize_result_url(url: str) -> str:
    """Canonicalize URLs for deduplication and rewrite arXiv PDF links to abstract pages."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or ""

    if host == "arxiv.org":
        match = _ARXIV_PDF_RE.match(path)
        if match:
            paper_id = match.group(1)
            return f"https://arxiv.org/abs/{paper_id}"

    filtered_qs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not any(k.lower().startswith(p) for p in _TRACKING_PARAM_PREFIXES)
    ]
    new_query = urlencode(filtered_qs)
    normalized_path = path.rstrip("/") if path not in {"", "/"} else path
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    return urlunparse((scheme, netloc, normalized_path, "", new_query, ""))
