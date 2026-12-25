"""SQLite-backed search TTL cache and per-provider circuit breaker."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

from services.search.provider import (
    CATEGORY_TTL_SECONDS,
    NormalizedSearchResult,
    SearchCategory,
)
from storage.sqlite import SQLiteStorage


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def make_search_cache_key(query: str, category: SearchCategory) -> str:
    normalized = f"{category}:{' '.join(query.strip().lower().split())}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class SearchCacheManager:
    """Manages normalized TTL search caching and provider cooldown circuit breakers."""

    def __init__(self, storage: SQLiteStorage) -> None:
        self.storage = storage

    def get_cached(
        self,
        query: str,
        category: SearchCategory,
        *,
        now: datetime | None = None,
    ) -> tuple[list[NormalizedSearchResult], str] | None:
        key = make_search_cache_key(query, category)
        row = self.storage.get_search_cache(key)
        if row is None:
            return None
        expires_at = _parse_iso(str(row.get("expires_at") or ""))
        current = now or _utc_now()
        if expires_at is None or expires_at <= current:
            return None
        raw_results = row.get("results") or []
        results = [
            NormalizedSearchResult.from_dict(item)
            for item in raw_results
            if isinstance(item, dict) and item.get("url")
        ]
        if not results:
            return None
        return results, str(row.get("provider") or "cache")

    def put_cached(
        self,
        query: str,
        category: SearchCategory,
        provider: str,
        results: list[NormalizedSearchResult],
        *,
        ttl_seconds: int | None = None,
        now: datetime | None = None,
    ) -> None:
        # Never cache empty results or errors.
        if not results:
            return
        current = now or _utc_now()
        ttl = int(ttl_seconds if ttl_seconds is not None else CATEGORY_TTL_SECONDS.get(category, 1800))
        expires_at = current + timedelta(seconds=max(1, ttl))
        self.storage.set_search_cache(
            cache_key=make_search_cache_key(query, category),
            query=query.strip(),
            category=category,
            provider=provider,
            results=[item.to_dict() for item in results],
            fetched_at=current.isoformat(),
            expires_at=expires_at.isoformat(),
        )

    def cooldown_until(self, provider: str) -> datetime | None:
        row = self.storage.get_provider_health(provider)
        if row is None:
            return None
        return _parse_iso(row.get("cooldown_until"))

    def is_in_cooldown(self, provider: str, *, now: datetime | None = None) -> bool:
        until = self.cooldown_until(provider)
        if until is None:
            return False
        current = now or _utc_now()
        return until > current

    def record_failure(
        self,
        provider: str,
        error: str,
        *,
        now: datetime | None = None,
    ) -> int:
        current = now or _utc_now()
        existing = self.storage.get_provider_health(provider)
        failures = (int(existing.get("consecutive_failures") or 0) if existing else 0) + 1
        cooldown_secs = 0
        if failures == 2:
            cooldown_secs = 60
        elif failures == 3:
            cooldown_secs = 300
        elif failures >= 4:
            cooldown_secs = 900
        cooldown_iso = (current + timedelta(seconds=cooldown_secs)).isoformat() if cooldown_secs > 0 else None
        self.storage.upsert_provider_health(
            provider,
            consecutive_failures=failures,
            last_error=error[:400],
            cooldown_until=cooldown_iso,
        )
        return failures

    def record_success(self, provider: str, *, now: datetime | None = None) -> None:
        current = now or _utc_now()
        self.storage.upsert_provider_health(
            provider,
            consecutive_failures=0,
            last_error=None,
            cooldown_until=None,
            last_success_at=current.isoformat(),
        )
