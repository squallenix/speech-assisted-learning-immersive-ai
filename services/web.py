"""Optional, SSRF-safe web research service (DDGS + Trafilatura + bounded HTTP).

Safety invariants:
- Strictly off by default; requires explicit `allow_web_search=True`.
- Allows ONLY http:// and https:// schemes with globally routable IP addresses.
- Rejects localhost, private, loopback, link-local, multicast, reserved, and unspecified IPs,
  both on initial DNS resolution and on EVERY redirect target (`follow_redirects=False`).
- Enforces allowed content types, streaming size caps, timeouts, and max page count.
- Web excerpts are cached under `study_data/downloaded_sources/` and never auto-indexed
  into a topic's authoritative folder without explicit user action.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from config import AppConfig, SecretStore
from core.schemas import EvidencePassage
from services.notes import atomic_write_text, resolve_safe_path, sanitize_note_filename
from services.search.academic_provider import (
    ArxivSearchProvider,
    CrossrefSearchProvider,
    OpenAlexSearchProvider,
)
from services.search.cache import SearchCacheManager
from services.search.manager import SearchProviderManager
from services.search.web_providers import (
    BraveSearchProvider,
    DDGSSearchProvider,
    SearXNGSearchProvider,
    TavilySearchProvider,
)
from storage.sqlite import SQLiteStorage

ALLOWED_CONTENT_TYPES = {
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
}

_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".arpa")
_PREFERRED_DOC_HINTS = (
    "docs.",
    "readthedocs.io",
    "github.com",
    "arxiv.org",
    "python.org",
    "sqlite.org",
    "developer.",
    "langchain-ai.github.io",
    "qdrant.tech",
    "trychroma.com",
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ARXIV_PDF_RE = re.compile(r"^/pdf/([^/]+?)(?:\.pdf)?/?$", re.IGNORECASE)


def _normalize_fetch_url(url: str) -> str:
    """Rewrite arxiv.org PDF links to HTML abstract pages so text extraction succeeds."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower().rstrip(".")
    if host == "arxiv.org":
        match = _ARXIV_PDF_RE.match(parsed.path or "")
        if match:
            paper_id = match.group(1)
            return f"https://arxiv.org/abs/{paper_id}"
    return cleaned


class WebResearchError(RuntimeError):
    """Recoverable web research or fetch failure."""


class WebPermissionError(WebResearchError):
    """Raised when web search or fetching is attempted without explicit permission."""


class UnsafeURLError(WebResearchError):
    """Raised when a URL fails SSRF safety checks (scheme, host, IP, or redirect)."""


def _default_dns_resolver(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ips.append(str(sockaddr[0]))
    return ips


def _assert_ip_is_public(ip_str: str, url: str) -> None:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise UnsafeURLError(f"Invalid IP address resolved for {url!r}: {ip_str!r}") from exc

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise UnsafeURLError(f"Blocked non-public IP {ip} for URL {url!r}.")


def validate_public_http_url(
    url: str,
    *,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> str:
    """Validate that *url* is an HTTP(S) URL resolving exclusively to public global IPs."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError(f"Only http and https URLs are allowed (got {parsed.scheme!r}).")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise UnsafeURLError(f"URL is missing a hostname: {url!r}")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise UnsafeURLError(f"Blocked local/internal hostname: {host!r}")

    # Direct IP literal check first.
    try:
        ipaddress.ip_address(host)
        _assert_ip_is_public(host, cleaned)
        return cleaned
    except ValueError:
        pass

    resolver = dns_resolver or _default_dns_resolver
    try:
        resolved_ips = resolver(host)
    except Exception as exc:
        raise UnsafeURLError(f"DNS lookup failed for {host!r}: {exc}") from exc

    if not resolved_ips:
        raise UnsafeURLError(f"DNS lookup returned no addresses for {host!r}.")

    for ip_str in resolved_ips:
        _assert_ip_is_public(ip_str, cleaned)

    return cleaned


def _rank_search_result(result: WebSearchResult) -> int:
    host = (urlparse(result.url).hostname or "").lower()
    for idx, hint in enumerate(_PREFERRED_DOC_HINTS):
        if hint in host:
            return idx
    return len(_PREFERRED_DOC_HINTS) + 1


def _strip_html_fallback(raw_html: str) -> str:
    no_scripts = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw_html)
    plain = _HTML_TAG_RE.sub(" ", no_scripts)
    return " ".join(plain.split())


def _extract_title_from_html(raw_html: str, fallback_url: str) -> str:
    match = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw_html)
    if match:
        title = " ".join(match.group(1).split()).strip()
        if title:
            return title[:180]
    parsed = urlparse(fallback_url)
    return parsed.hostname or fallback_url


def _extract_text(raw_text: str, content_type: str) -> str:
    if content_type in {"text/plain", "text/markdown"}:
        return raw_text.strip()
    try:
        import trafilatura

        extracted = trafilatura.extract(
            raw_text,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        )
        if extracted and extracted.strip():
            return extracted.strip()
    except Exception:
        pass
    return _strip_html_fallback(raw_text)


@dataclass(slots=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str = ""
    provider: str = ""
    is_academic: bool = False


@dataclass(slots=True)
class FetchedWebSource:
    url: str
    title: str
    excerpt: str
    retrieved_at: str
    content_type: str
    cache_path: str | None = None


def _default_ddgs_search(query: str, max_results: int) -> list[WebSearchResult]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise WebResearchError("ddgs is not installed. Install M4 web dependencies.") from exc

    # Try reliable backends deterministically first; ddgs "auto" randomly shuffles
    # and can hit rate-limited duckduckgo/wikipedia engines.
    backend_groups = ("brave,yahoo", "startpage,mojeek", "auto")
    last_exc: Exception | None = None
    seen_urls: set[str] = set()
    results: list[WebSearchResult] = []

    for backend in backend_groups:
        try:
            with DDGS(timeout=10) as client:
                raw_items = client.text(query, max_results=max_results, backend=backend) or []
        except Exception as exc:
            last_exc = exc
            continue

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            href = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or href).strip()
            body = str(item.get("body") or item.get("snippet") or "").strip()
            if href and href not in seen_urls:
                seen_urls.add(href)
                results.append(WebSearchResult(title=title, url=href, snippet=body))

        if results:
            return results

    if last_exc is not None:
        raise WebResearchError(f"Web search failed: {last_exc}") from last_exc
    return results


class WebResearchService:
    """Permission-gated, SSRF-safe web search and page extraction with local JSON cache."""

    def __init__(
        self,
        *,
        config: AppConfig,
        storage: SQLiteStorage,
        http_client: httpx.Client | None = None,
        search_fn: Callable[[str, int], list[WebSearchResult]] | None = None,
        search_manager: SearchProviderManager | None = None,
        secret_store: SecretStore | None = None,
        dns_resolver: Callable[[str], list[str]] | None = None,
        max_pages: int = 4,
        max_bytes: int = 2_000_000,
        max_excerpt_chars: int = 2400,
        timeout_seconds: float = 12.0,
        max_redirects: int = 5,
    ) -> None:
        self.config = config
        self.storage = storage
        self._http_client = http_client
        self._search_fn = search_fn
        self._search_manager = search_manager
        self._secret_store = secret_store
        self._dns_resolver = dns_resolver
        self.max_pages = max(1, max_pages)
        self.max_bytes = max(1024, max_bytes)
        self.max_excerpt_chars = max(200, max_excerpt_chars)
        self.timeout_seconds = timeout_seconds
        self.max_redirects = max(0, max_redirects)
        self.last_search_provider: str | None = None

    def _get_search_manager(self) -> SearchProviderManager:
        if self._search_manager is not None:
            self._search_manager.academic_enabled = bool(
                getattr(self.config, "search_academic_enabled", True)
            )
            self._search_manager.cache_enabled = bool(
                getattr(self.config, "search_cache_enabled", True)
            )
            return self._search_manager

        store = self._secret_store
        providers = [
            TavilySearchProvider(
                lambda: self.config.resolve_tavily_api_key(store),
                timeout_seconds=min(self.timeout_seconds, 10.0),
            ),
            BraveSearchProvider(
                lambda: self.config.resolve_brave_api_key(store),
                timeout_seconds=min(self.timeout_seconds, 10.0),
            ),
            SearXNGSearchProvider(
                lambda: str(getattr(self.config, "searxng_base_url", "") or ""),
                timeout_seconds=min(self.timeout_seconds, 10.0),
            ),
            ArxivSearchProvider(timeout_seconds=min(self.timeout_seconds, 10.0)),
            OpenAlexSearchProvider(timeout_seconds=min(self.timeout_seconds, 10.0)),
            CrossrefSearchProvider(timeout_seconds=min(self.timeout_seconds, 10.0)),
            DDGSSearchProvider(),
        ]
        cache = SearchCacheManager(self.storage)
        self._search_manager = SearchProviderManager(
            providers,
            cache=cache,
            cache_enabled=bool(getattr(self.config, "search_cache_enabled", True)),
            academic_enabled=bool(getattr(self.config, "search_academic_enabled", True)),
        )
        return self._search_manager

    def _require_permission(self, override: bool | None) -> None:
        allowed = self.config.allow_web_search if override is None else override
        if not allowed:
            raise WebPermissionError(
                "Web search is disabled. Enable 'Allow Web Search' before querying external sites."
            )

    def _cache_source(self, source: FetchedWebSource, topic_id: int | None) -> FetchedWebSource:
        digest = hashlib.sha256(source.url.encode("utf-8")).hexdigest()[:16]
        cache_dir = self.config.downloaded_sources_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{digest}.json"
        payload = {
            "url": source.url,
            "title": source.title,
            "excerpt": source.excerpt,
            "retrieved_at": source.retrieved_at,
            "content_type": source.content_type,
        }
        atomic_write_text(cache_path, json.dumps(payload, indent=2, ensure_ascii=False))
        source.cache_path = str(cache_path)
        self.storage.add_web_source(
            topic_id=topic_id,
            title=source.title,
            url=source.url,
            excerpt=source.excerpt,
            version_or_date=source.retrieved_at[:10],
        )
        return source

    def fetch_url(
        self,
        url: str,
        *,
        topic_id: int | None = None,
        allow_web_search: bool | None = None,
        title_hint: str | None = None,
    ) -> FetchedWebSource:
        """Fetch and extract a single public HTTP(S) URL with SSRF, redirect, and size checks."""
        self._require_permission(allow_web_search)
        current_url = validate_public_http_url(url, dns_resolver=self._dns_resolver)

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=False,
            headers={"User-Agent": "LocalStudyCompanion/0.4 (+local-research)"},
        )

        try:
            for _hop in range(self.max_redirects + 1):
                with client.stream("GET", current_url, follow_redirects=False) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise WebResearchError(f"Redirect without Location header from {current_url}")
                        next_url = urljoin(current_url, location)
                        current_url = validate_public_http_url(next_url, dns_resolver=self._dns_resolver)
                        continue

                    if response.status_code >= 400:
                        raise WebResearchError(
                            f"HTTP {response.status_code} while fetching {current_url}"
                        )

                    raw_ct = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if raw_ct and raw_ct not in ALLOWED_CONTENT_TYPES:
                        raise WebResearchError(
                            f"Unsupported content type {raw_ct!r} from {current_url}."
                        )

                    content_length = response.headers.get("content-length")
                    if content_length and content_length.isdigit() and int(content_length) > self.max_bytes:
                        raise WebResearchError(
                            f"Response exceeds size limit ({content_length} > {self.max_bytes} bytes)."
                        )

                    chunks: list[bytes] = []
                    total_bytes = 0
                    for chunk in response.iter_bytes(chunk_size=16_384):
                        total_bytes += len(chunk)
                        if total_bytes > self.max_bytes:
                            raise WebResearchError(
                                f"Response stream exceeded size limit ({self.max_bytes} bytes)."
                            )
                        chunks.append(chunk)

                    raw_bytes = b"".join(chunks)
                    encoding = response.encoding or "utf-8"
                    raw_text = raw_bytes.decode(encoding, errors="replace")
                    extracted = _extract_text(raw_text, raw_ct or "text/html")
                    excerpt = extracted[: self.max_excerpt_chars].strip()
                    if not excerpt:
                        raise WebResearchError(f"No readable text extracted from {current_url}.")

                    title = title_hint or (
                        _extract_title_from_html(raw_text, current_url)
                        if raw_ct in {"text/html", "application/xhtml+xml", ""}
                        else (urlparse(current_url).path.rsplit("/", 1)[-1] or current_url)
                    )
                    source = FetchedWebSource(
                        url=current_url,
                        title=title,
                        excerpt=excerpt,
                        retrieved_at=datetime.now(timezone.utc).isoformat(),
                        content_type=raw_ct or "text/html",
                    )
                    return self._cache_source(source, topic_id)

            raise WebResearchError(f"Too many redirects (>{self.max_redirects}) for {url!r}.")
        except (UnsafeURLError, WebPermissionError, WebResearchError):
            raise
        except Exception as exc:
            raise WebResearchError(f"Offline or network error fetching {current_url}: {exc}") from exc
        finally:
            if owns_client:
                client.close()

    def search_and_fetch(
        self,
        query: str,
        *,
        topic_id: int | None = None,
        allow_web_search: bool | None = None,
        max_pages: int | None = None,
    ) -> tuple[list[FetchedWebSource], list[str]]:
        """Run bounded multi-provider search, prefer official docs/papers, fetch safely."""
        self._require_permission(allow_web_search)
        cleaned = query.strip()
        if not cleaned:
            return [], ["Empty search query."]

        limit = min(self.max_pages, max_pages or self.max_pages)
        errors: list[str] = []

        if self._search_fn is not None:
            raw_results = self._search_fn(cleaned, limit * 2)
            self.last_search_provider = "custom"
        else:
            response = self._get_search_manager().search(cleaned, max_results=limit * 2)
            self.last_search_provider = response.provider_used
            errors.extend(response.errors)
            raw_results = [
                WebSearchResult(
                    title=item.title,
                    url=item.url,
                    snippet=item.snippet,
                    provider=item.provider,
                    is_academic=item.is_academic,
                )
                for item in response.results
            ]

        ranked = sorted(raw_results, key=_rank_search_result)

        fetched: list[FetchedWebSource] = []
        seen_urls: set[str] = set()

        for item in ranked:
            if len(fetched) >= limit:
                break
            target_url = _normalize_fetch_url(item.url)
            if target_url in seen_urls:
                continue
            seen_urls.add(target_url)
            try:
                src = self.fetch_url(
                    target_url,
                    topic_id=topic_id,
                    allow_web_search=True,
                    title_hint=item.title,
                )
                fetched.append(src)
            except WebResearchError as exc:
                errors.append(f"{target_url}: {exc}")
                # Academic APIs return high-value abstracts even if publisher DOI blocks HTTP fetch.
                snippet = (item.snippet or "").strip()
                if item.is_academic and len(snippet) >= 80:
                    try:
                        safe_url = validate_public_http_url(target_url, dns_resolver=self._dns_resolver)
                        src = FetchedWebSource(
                            url=safe_url,
                            title=(item.title or safe_url).strip()[:180],
                            excerpt=snippet[: self.max_excerpt_chars],
                            retrieved_at=datetime.now(timezone.utc).isoformat(),
                            content_type="text/academic-abstract",
                        )
                        fetched.append(self._cache_source(src, topic_id))
                    except UnsafeURLError as ssrf_exc:
                        errors.append(f"{target_url}: {ssrf_exc}")

        # If every page fetch failed (e.g. HTTP 403 or PDF), fall back to verified public-URL snippets.
        if not fetched:
            seen_fallback: set[str] = set()
            for item in ranked:
                if len(fetched) >= limit:
                    break
                snippet = (item.snippet or "").strip()
                if not snippet:
                    continue
                target_url = _normalize_fetch_url(item.url)
                if target_url in seen_fallback:
                    continue
                try:
                    safe_url = validate_public_http_url(target_url, dns_resolver=self._dns_resolver)
                except UnsafeURLError as exc:
                    errors.append(f"{target_url}: {exc}")
                    continue
                seen_fallback.add(safe_url)
                src = FetchedWebSource(
                    url=safe_url,
                    title=(item.title or safe_url).strip()[:180],
                    excerpt=snippet[: self.max_excerpt_chars],
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    content_type="text/academic-abstract" if item.is_academic else "text/snippet",
                )
                fetched.append(self._cache_source(src, topic_id))

        return fetched, errors

    def save_web_source_to_topic(
        self,
        web_source: FetchedWebSource,
        topic_id: int,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Explicitly save a fetched web source as a Markdown file inside a topic folder."""
        topic = self.storage.get_topic(topic_id)
        if topic is None:
            raise ValueError(f"Topic {topic_id} does not exist.")
        topic_root = Path(str(topic["folder_path"]))
        dest_name = sanitize_note_filename(f"web_{web_source.title}")
        dest = resolve_safe_path(topic_root, dest_name)
        if dest.exists() and not overwrite:
            raise WebResearchError(f"File already exists in topic folder: {dest}")

        content = (
            f"# {web_source.title}\n\n"
            f"- **Source URL:** {web_source.url}\n"
            f"- **Retrieved At (UTC):** {web_source.retrieved_at}\n"
            f"- **Content Type:** {web_source.content_type}\n\n"
            f"{web_source.excerpt}\n"
        )
        atomic_write_text(dest, content)
        return dest

    @staticmethod
    def to_evidence_passages(
        sources: list[FetchedWebSource],
        *,
        start_index: int = 1,
        topic_id: int | None = None,
    ) -> list[EvidencePassage]:
        passages: list[EvidencePassage] = []
        for offset, src in enumerate(sources):
            passages.append(
                EvidencePassage(
                    source_id=f"S{start_index + offset}",
                    title=src.title,
                    path_or_url=src.url,
                    excerpt=src.excerpt,
                    section_or_page="web",
                    version_or_date=src.retrieved_at[:10],
                    topic_id=topic_id,
                    local_only=False,
                )
            )
        return passages
