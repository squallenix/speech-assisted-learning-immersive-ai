"""Modular multi-provider search package with academic APIs, TTL cache, and circuit breaker."""

from services.search.academic_provider import (
    ArxivSearchProvider,
    CrossrefSearchProvider,
    OpenAlexSearchProvider,
)
from services.search.cache import SearchCacheManager
from services.search.manager import SearchProviderManager, SearchResponse
from services.search.provider import (
    CATEGORY_TTL_SECONDS,
    NormalizedSearchResult,
    SearchCategory,
    SearchProvider,
    SearchProviderError,
    classify_search_query,
    normalize_result_url,
)
from services.search.web_providers import (
    BraveSearchProvider,
    DDGSSearchProvider,
    SearXNGSearchProvider,
    TavilySearchProvider,
)

__all__ = [
    "ArxivSearchProvider",
    "BraveSearchProvider",
    "CATEGORY_TTL_SECONDS",
    "CrossrefSearchProvider",
    "DDGSSearchProvider",
    "NormalizedSearchResult",
    "OpenAlexSearchProvider",
    "SearchCacheManager",
    "SearchCategory",
    "SearchProvider",
    "SearchProviderError",
    "SearchProviderManager",
    "SearchResponse",
    "SearXNGSearchProvider",
    "TavilySearchProvider",
    "classify_search_query",
    "normalize_result_url",
]
