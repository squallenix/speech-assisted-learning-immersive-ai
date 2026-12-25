"""Offline tests for modular search providers, academic APIs, TTL cache, circuit breaker, and SSRF integration."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from config import AppConfig
from services.search import (
    ArxivSearchProvider,
    BraveSearchProvider,
    CrossrefSearchProvider,
    NormalizedSearchResult,
    OpenAlexSearchProvider,
    SearchCacheManager,
    SearchProviderError,
    SearchProviderManager,
    SearXNGSearchProvider,
    TavilySearchProvider,
    classify_search_query,
    normalize_result_url,
)
from services.web import UnsafeURLError, WebResearchService
from storage.sqlite import SQLiteStorage


class _StubProvider:
    def __init__(
        self,
        name: str,
        *,
        results: list[NormalizedSearchResult] | None = None,
        error: Exception | None = None,
        configured: bool = True,
    ) -> None:
        self.name = name
        self._results = results if results is not None else []
        self._error = error
        self._configured = configured
        self.calls = 0

    def is_configured(self) -> bool:
        return self._configured

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._results[:max_results]


def _make_storage(tmp_path: Path) -> SQLiteStorage:
    storage = SQLiteStorage(tmp_path / "test.sqlite3")
    storage.initialize()
    return storage


def test_classify_search_query_and_normalize_url() -> None:
    assert classify_search_query("latest defect detection techniques") == "academic"
    assert classify_search_query("test-time training paper arxiv") == "academic"
    assert classify_search_query("sqlite fts5 documentation") == "documentation"
    assert classify_search_query("weather today") == "breaking"
    assert classify_search_query("best ergonomic chair") == "general"

    assert normalize_result_url("https://arxiv.org/pdf/2407.04620.pdf") == "https://arxiv.org/abs/2407.04620"
    assert (
        normalize_result_url("https://example.com/docs/?utm_source=x&id=1#top")
        == "https://example.com/docs?id=1"
    )


def test_arxiv_provider_parses_atom_xml() -> None:
    xml_body = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2407.04620v1</id>
        <published>2024-07-05T12:00:00Z</published>
        <title>Learning to (Learn at Test Time): RNNs with Expressive Hidden States</title>
        <summary>Test-Time Training layers update hidden state weights during inference.</summary>
      </entry>
    </feed>
    """
    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=xml_body)))
    try:
        results = ArxivSearchProvider(http_client=client).search("test-time training", 3)
    finally:
        client.close()

    assert len(results) == 1
    assert results[0].url == "https://arxiv.org/abs/2407.04620v1"
    assert results[0].is_academic is True
    assert results[0].published_date == "2024-07-05"
    assert "hidden state weights" in results[0].snippet


def test_openalex_provider_reconstructs_abstract() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W12345",
                "title": "Modern Defect Detection Survey",
                "doi": "https://doi.org/10.1000/defect",
                "publication_year": 2025,
                "primary_location": {"landing_page_url": "https://example.org/defect-survey"},
                "abstract_inverted_index": {
                    "Surface": [0],
                    "defect": [1],
                    "detection": [2],
                    "improves": [3],
                    "yield.": [4],
                },
            }
        ]
    }
    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)))
    try:
        results = OpenAlexSearchProvider(http_client=client).search("defect detection", 3)
    finally:
        client.close()

    assert len(results) == 1
    assert results[0].url == "https://example.org/defect-survey"
    assert results[0].snippet == "Surface defect detection improves yield."
    assert results[0].published_date == "2025"


def test_crossref_provider_parses_doi_and_strips_jats() -> None:
    payload = {
        "message": {
            "items": [
                {
                    "title": ["Vision Transformers for Industrial Inspection"],
                    "DOI": "10.1145/123456.789",
                    "issued": {"date-parts": [[2024, 3, 1]]},
                    "container-title": ["IEEE Trans"],
                    "abstract": "<jats:p>Robust <b>anomaly</b> detection results.</jats:p>",
                }
            ]
        }
    }
    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)))
    try:
        results = CrossrefSearchProvider(http_client=client).search("industrial inspection", 3)
    finally:
        client.close()

    assert len(results) == 1
    assert results[0].url == "https://doi.org/10.1145/123456.789"
    assert results[0].snippet == "Robust anomaly detection results."


def test_hosted_and_selfhosted_providers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "tavily.com" in str(request.url):
            return httpx.Response(
                200, json={"results": [{"title": "Tavily Hit", "url": "https://t.example/a", "content": "Hello"}]}
            )
        if "search.brave.com" in str(request.url):
            assert request.headers.get("X-Subscription-Token") == "brave-key"
            return httpx.Response(
                200,
                json={"web": {"results": [{"title": "Brave Hit", "url": "https://b.example/b", "description": "World"}]}},
            )
        return httpx.Response(
            200, json={"results": [{"title": "SearXNG Hit", "url": "https://s.example/c", "content": "Local"}]}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        assert not TavilySearchProvider(lambda: None, http_client=client).is_configured()
        tavily_res = TavilySearchProvider(lambda: "tvly-test", http_client=client).search("q", 2)
        brave_res = BraveSearchProvider(lambda: "brave-key", http_client=client).search("q", 2)
        searx_res = SearXNGSearchProvider(lambda: "http://127.0.0.1:8080", http_client=client).search("q", 2)
    finally:
        client.close()

    assert tavily_res[0].url == "https://t.example/a"
    assert brave_res[0].url == "https://b.example/b"
    assert searx_res[0].url == "https://s.example/c"


def test_search_cache_ttl_and_no_empty_caching(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    cache = SearchCacheManager(storage)
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    cache.put_cached("empty query", "general", "ddgs", [], now=now)
    assert cache.get_cached("empty query", "general", now=now) is None

    sample = [NormalizedSearchResult(title="A", url="https://a.example", snippet="ok", provider="arxiv")]
    cache.put_cached("Test Query", "academic", "arxiv", sample, ttl_seconds=60, now=now)
    hit = cache.get_cached("  test   query ", "academic", now=now + timedelta(seconds=30))
    assert hit is not None
    assert hit[1] == "arxiv"
    assert hit[0][0].url == "https://a.example"
    assert cache.get_cached("test query", "academic", now=now + timedelta(seconds=61)) is None


def test_circuit_breaker_and_academic_routing(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    cache = SearchCacheManager(storage)

    arxiv = _StubProvider("arxiv", error=SearchProviderError("HTTP 429"))
    openalex = _StubProvider(
        "openalex",
        results=[
            NormalizedSearchResult(
                title="Paper 1",
                url="https://example.org/p1",
                snippet="Abstract text long enough to matter in fallback scenarios.",
                provider="openalex",
                is_academic=True,
            )
        ],
    )
    ddgs = _StubProvider(
        "ddgs",
        results=[NormalizedSearchResult(title="Web 1", url="https://example.org/p1", snippet="dup", provider="ddgs")],
    )
    crossref = _StubProvider(
        "crossref",
        results=[
            NormalizedSearchResult(
                title="Paper 2",
                url="https://doi.org/10.1000/p2",
                snippet="Second paper",
                provider="crossref",
                is_academic=True,
            )
        ],
    )

    mgr = SearchProviderManager([ddgs, arxiv, openalex, crossref], cache=cache, cache_enabled=False)
    resp = mgr.search("latest defect detection research techniques", max_results=5)
    assert resp.category == "academic"
    assert "openalex" in resp.provider_used
    assert len(resp.results) == 2
    assert any("arxiv: HTTP 429" in err for err in resp.errors)

    # Trip arXiv circuit breaker with a second failure.
    cache.record_failure("arxiv", "HTTP 429")
    assert cache.is_in_cooldown("arxiv")
    arxiv_calls_before = arxiv.calls
    mgr.search("latest defect detection research techniques", max_results=5)
    assert arxiv.calls == arxiv_calls_before

    # Success clears failure state.
    cache.record_success("arxiv")
    assert not cache.is_in_cooldown("arxiv")


def test_web_service_academic_abstract_fallback_respects_ssrf(tmp_path: Path) -> None:
    cfg = AppConfig(
        study_data_dir=tmp_path / "data",
        study_materials_dir=tmp_path / "mats",
        cache_dir=tmp_path / "cache",
        models_dir=tmp_path / "models",
        allow_web_search=True,
    )
    storage = _make_storage(tmp_path)

    long_abstract = (
        "This paper introduces a fast surface defect detection architecture using "
        "lightweight attention blocks trained on industrial imagery."
    )
    academic_mgr = SearchProviderManager(
        [
            _StubProvider(
                "openalex",
                results=[
                    NormalizedSearchResult(
                        title="Fast Surface Defect Detection",
                        url="https://publisher.example/paywalled-paper",
                        snippet=long_abstract,
                        provider="openalex",
                        is_academic=True,
                    ),
                    NormalizedSearchResult(
                        title="Blocked Internal Host",
                        url="http://127.0.0.1:9999/secret",
                        snippet=long_abstract,
                        provider="openalex",
                        is_academic=True,
                    ),
                ],
            )
        ],
        cache=None,
        cache_enabled=False,
    )

    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(403, text="Forbidden")))
    try:
        svc = WebResearchService(
            config=cfg,
            storage=storage,
            http_client=client,
            search_manager=academic_mgr,
            dns_resolver=lambda host: ["93.184.216.34"] if host == "publisher.example" else ["127.0.0.1"],
        )
        sources, errors = svc.search_and_fetch("latest defect detection techniques", max_pages=4)
    finally:
        client.close()

    assert len(sources) == 1
    assert sources[0].url == "https://publisher.example/paywalled-paper"
    assert sources[0].content_type == "text/academic-abstract"
    assert svc.last_search_provider == "openalex"
    assert any("127.0.0.1" in e or "non-public" in e.lower() for e in errors)
    assert isinstance(UnsafeURLError("x"), Exception)
