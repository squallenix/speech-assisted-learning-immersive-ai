"""Optional hosted/self-hosted web search providers (Tavily, Brave, SearXNG) and keyless DDGS fallback."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from services.search.provider import (
    NormalizedSearchResult,
    SearchProviderError,
    normalize_result_url,
)

_DEFAULT_USER_AGENT = "LocalStudyCompanion/1.0 (+local-research)"


def _is_http_url(url: str) -> bool:
    parsed = urlparse((url or "").strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


class TavilySearchProvider:
    """Optional Tavily Search API provider (configured only when API key is stored in Credential Manager)."""

    name = "tavily"

    def __init__(
        self,
        api_key_getter: Callable[[], str | None],
        *,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._api_key_getter = api_key_getter
        self._http_client = http_client
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return bool((self._api_key_getter() or "").strip())

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        api_key = (self._api_key_getter() or "").strip()
        if not api_key:
            raise SearchProviderError("Tavily API key is not configured.")
        limit = max(1, min(20, int(max_results)))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
        )
        try:
            resp = client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query.strip(),
                    "max_results": limit,
                    "search_depth": "basic",
                },
            )
            if resp.status_code >= 400:
                raise SearchProviderError(f"Tavily HTTP {resp.status_code}")
            payload = resp.json()
        except SearchProviderError:
            raise
        except Exception as exc:
            raise SearchProviderError(f"Tavily search failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        raw_items = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw_items, list):
            return []
        results: list[NormalizedSearchResult] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            url = normalize_result_url(str(item.get("url") or ""))
            title = str(item.get("title") or url).strip()
            snippet = str(item.get("content") or "").strip()
            if not url:
                continue
            results.append(
                NormalizedSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet[:900],
                    provider=self.name,
                    published_date=(str(item["published_date"]) if item.get("published_date") else None),
                    score=float(item.get("score") or 0.95),
                    is_academic=("arxiv.org" in url.lower()),
                )
            )
        return results[:limit]


class BraveSearchProvider:
    """Optional Brave Search API provider (configured only when API key is stored in Credential Manager)."""

    name = "brave"

    def __init__(
        self,
        api_key_getter: Callable[[], str | None],
        *,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._api_key_getter = api_key_getter
        self._http_client = http_client
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return bool((self._api_key_getter() or "").strip())

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        api_key = (self._api_key_getter() or "").strip()
        if not api_key:
            raise SearchProviderError("Brave API key is not configured.")
        limit = max(1, min(20, int(max_results)))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            headers={
                "User-Agent": _DEFAULT_USER_AGENT,
                "X-Subscription-Token": api_key,
                "Accept": "application/json",
            },
        )
        try:
            resp = client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query.strip(), "count": limit},
                headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
            )
            if resp.status_code >= 400:
                raise SearchProviderError(f"Brave HTTP {resp.status_code}")
            payload = resp.json()
        except SearchProviderError:
            raise
        except Exception as exc:
            raise SearchProviderError(f"Brave search failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        web_section = payload.get("web") if isinstance(payload, dict) else None
        raw_items = web_section.get("results") if isinstance(web_section, dict) else None
        if not isinstance(raw_items, list):
            return []
        results: list[NormalizedSearchResult] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            url = normalize_result_url(str(item.get("url") or ""))
            title = str(item.get("title") or url).strip()
            snippet = str(item.get("description") or "").strip()
            if not url:
                continue
            results.append(
                NormalizedSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet[:900],
                    provider=self.name,
                    published_date=(str(item["age"]) if item.get("age") else None),
                    score=0.9,
                    is_academic=("arxiv.org" in url.lower()),
                )
            )
        return results[:limit]


class SearXNGSearchProvider:
    """Optional self-hosted or local SearXNG JSON API provider."""

    name = "searxng"

    def __init__(
        self,
        base_url_getter: Callable[[], str],
        *,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._base_url_getter = base_url_getter
        self._http_client = http_client
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return _is_http_url(self._base_url_getter())

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        base_url = (self._base_url_getter() or "").strip().rstrip("/")
        if not _is_http_url(base_url):
            raise SearchProviderError("SearXNG base URL is not configured.")
        limit = max(1, min(20, int(max_results)))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
        )
        try:
            resp = client.get(
                f"{base_url}/search",
                params={"q": query.strip(), "format": "json"},
            )
            if resp.status_code >= 400:
                raise SearchProviderError(f"SearXNG HTTP {resp.status_code}")
            payload = resp.json()
        except SearchProviderError:
            raise
        except Exception as exc:
            raise SearchProviderError(f"SearXNG search failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        raw_items = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw_items, list):
            return []
        results: list[NormalizedSearchResult] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            url = normalize_result_url(str(item.get("url") or ""))
            title = str(item.get("title") or url).strip()
            snippet = str(item.get("content") or "").strip()
            if not url:
                continue
            results.append(
                NormalizedSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet[:900],
                    provider=self.name,
                    published_date=(str(item["publishedDate"]) if item.get("publishedDate") else None),
                    score=float(item.get("score") or 0.85),
                    is_academic=("arxiv.org" in url.lower()),
                )
            )
        return results[:limit]


class DDGSSearchProvider:
    """Keyless DDGS web fallback with deterministic backend priority."""

    name = "ddgs"

    def __init__(self, search_fn: Callable[[str, int], list[Any]] | None = None) -> None:
        self._search_fn = search_fn

    def is_configured(self) -> bool:
        return True

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        if self._search_fn is not None:
            raw_items = self._search_fn(query, max_results)
            out: list[NormalizedSearchResult] = []
            for item in raw_items:
                if isinstance(item, NormalizedSearchResult):
                    out.append(item)
                else:
                    url = normalize_result_url(str(getattr(item, "url", "")))
                    if not url:
                        continue
                    out.append(
                        NormalizedSearchResult(
                            title=str(getattr(item, "title", url)),
                            url=url,
                            snippet=str(getattr(item, "snippet", "")),
                            provider=self.name,
                            score=0.6,
                        )
                    )
            return out[:max_results]

        try:
            from ddgs import DDGS
        except ImportError as exc:
            raise SearchProviderError("ddgs is not installed.") from exc

        backend_groups = ("brave,yahoo", "startpage,mojeek", "auto")
        last_exc: Exception | None = None
        seen_urls: set[str] = set()
        results: list[NormalizedSearchResult] = []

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
                href = normalize_result_url(str(item.get("href") or item.get("url") or "").strip())
                title = str(item.get("title") or href).strip()
                body = str(item.get("body") or item.get("snippet") or "").strip()
                if href and href not in seen_urls:
                    seen_urls.add(href)
                    results.append(
                        NormalizedSearchResult(
                            title=title,
                            url=href,
                            snippet=body[:900],
                            provider=self.name,
                            score=0.6,
                            is_academic=("arxiv.org" in href.lower()),
                        )
                    )
            if results:
                return results[:max_results]

        if last_exc is not None:
            raise SearchProviderError(f"DDGS search failed: {last_exc}") from last_exc
        return results
