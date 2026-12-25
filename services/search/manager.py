"""Multi-provider search orchestrator with intent routing, TTL caching, circuit breakers, and deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from services.search.cache import SearchCacheManager
from services.search.provider import (
    NormalizedSearchResult,
    SearchCategory,
    SearchProvider,
    SearchProviderError,
    classify_search_query,
    normalize_result_url,
)


@dataclass(slots=True)
class SearchResponse:
    results: list[NormalizedSearchResult]
    provider_used: str
    category: SearchCategory
    from_cache: bool = False
    errors: list[str] = field(default_factory=list)


class SearchProviderManager:
    """Routes search queries across configured web and free academic providers."""

    def __init__(
        self,
        providers: list[SearchProvider],
        *,
        cache: SearchCacheManager | None = None,
        cache_enabled: bool = True,
        academic_enabled: bool = True,
    ) -> None:
        self._providers: dict[str, SearchProvider] = {p.name: p for p in providers}
        self.cache = cache
        self.cache_enabled = cache_enabled
        self.academic_enabled = academic_enabled

    def _ordered_provider_names(self, category: SearchCategory) -> list[str]:
        if category == "academic" and self.academic_enabled:
            preferred = ["tavily", "arxiv", "openalex", "brave", "searxng", "crossref", "ddgs"]
        elif self.academic_enabled:
            preferred = ["tavily", "brave", "searxng", "ddgs", "openalex", "arxiv", "crossref"]
        else:
            preferred = ["tavily", "brave", "searxng", "ddgs"]

        ordered = [name for name in preferred if name in self._providers]
        for name in self._providers:
            if name not in ordered and (self.academic_enabled or name not in {"arxiv", "openalex", "crossref"}):
                ordered.append(name)
        return [name for name in ordered if self._providers[name].is_configured()]

    def _filter_by_circuit_breaker(self, names: list[str]) -> list[str]:
        if self.cache is None or not names:
            return names
        now = datetime.now(timezone.utc)
        healthy = [name for name in names if not self.cache.is_in_cooldown(name, now=now)]
        if healthy:
            return healthy
        # If every provider is in cooldown, retry the one expiring earliest.
        earliest = min(
            names,
            key=lambda name: self.cache.cooldown_until(name) or now,  # type: ignore[union-attr]
        )
        return [earliest]

    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        category: SearchCategory | None = None,
    ) -> SearchResponse:
        cleaned = (query or "").strip()
        resolved_cat = category or classify_search_query(cleaned)
        if not cleaned:
            return SearchResponse(results=[], provider_used="none", category=resolved_cat, errors=["Empty query."])

        if self.cache is not None and self.cache_enabled:
            cached = self.cache.get_cached(cleaned, resolved_cat)
            if cached is not None:
                cached_results, cached_provider = cached
                return SearchResponse(
                    results=cached_results[:max_results],
                    provider_used=f"{cached_provider} (cache)",
                    category=resolved_cat,
                    from_cache=True,
                )

        candidate_names = self._filter_by_circuit_breaker(self._ordered_provider_names(resolved_cat))
        errors: list[str] = []
        combined: list[NormalizedSearchResult] = []
        seen_urls: set[str] = set()
        used_providers: list[str] = []
        target_providers = 2 if (resolved_cat == "academic" and self.academic_enabled) else 1

        for name in candidate_names:
            provider = self._providers[name]
            try:
                batch = provider.search(cleaned, max_results)
            except SearchProviderError as exc:
                err_msg = f"{name}: {exc}"
                errors.append(err_msg)
                if self.cache is not None:
                    self.cache.record_failure(name, str(exc))
                continue
            except Exception as exc:
                err_msg = f"{name}: {exc}"
                errors.append(err_msg)
                if self.cache is not None:
                    self.cache.record_failure(name, str(exc))
                continue

            if not batch:
                errors.append(f"{name}: no results returned")
                continue

            if self.cache is not None:
                self.cache.record_success(name)
            used_providers.append(name)

            for item in batch:
                canon_url = normalize_result_url(item.url)
                if not canon_url or canon_url in seen_urls:
                    continue
                seen_urls.add(canon_url)
                item.url = canon_url
                if not item.provider:
                    item.provider = name
                combined.append(item)
                if len(combined) >= max_results:
                    break

            if len(used_providers) >= target_providers or len(combined) >= max_results:
                break

        provider_label = "+".join(used_providers) if used_providers else "none"
        if combined and self.cache is not None and self.cache_enabled:
            self.cache.put_cached(cleaned, resolved_cat, provider_label, combined)

        return SearchResponse(
            results=combined[:max_results],
            provider_used=provider_label,
            category=resolved_cat,
            from_cache=False,
            errors=errors,
        )
