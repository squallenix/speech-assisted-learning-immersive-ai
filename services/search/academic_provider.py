"""Free keyless academic search providers (arXiv Atom, OpenAlex, Crossref)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from services.search.provider import (
    NormalizedSearchResult,
    SearchProviderError,
    normalize_result_url,
)

_DEFAULT_USER_AGENT = "LocalStudyCompanion/1.0 (local-research-assistant)"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_TAG_RE = re.compile(r"<[^>]+>")


def _collapse_ws(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _strip_markup(text: str) -> str:
    return _collapse_ws(_TAG_RE.sub(" ", text or ""))


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                positioned.append((pos, str(word)))
    if not positioned:
        return ""
    positioned.sort(key=lambda item: item[0])
    return _collapse_ws(" ".join(word for _pos, word in positioned))


class ArxivSearchProvider:
    """Queries the free arXiv Atom API (no API key, no HTML scraping)."""

    name = "arxiv"

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._http_client = http_client
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return True

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        cleaned = query.strip()
        if not cleaned:
            return []
        limit = max(1, min(20, int(max_results)))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
        )
        try:
            resp = client.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": f"all:{cleaned}",
                    "max_results": limit,
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
            )
            if resp.status_code >= 400:
                raise SearchProviderError(f"arXiv HTTP {resp.status_code}")
            root = ET.fromstring(resp.text)
        except SearchProviderError:
            raise
        except Exception as exc:
            raise SearchProviderError(f"arXiv search failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        results: list[NormalizedSearchResult] = []
        for entry in root.findall("atom:entry", _ATOM_NS):
            raw_id = _collapse_ws(entry.findtext("atom:id", default="", namespaces=_ATOM_NS))
            title = _collapse_ws(entry.findtext("atom:title", default="", namespaces=_ATOM_NS))
            summary = _collapse_ws(entry.findtext("atom:summary", default="", namespaces=_ATOM_NS))
            published = _collapse_ws(entry.findtext("atom:published", default="", namespaces=_ATOM_NS))
            url = normalize_result_url(raw_id)
            if url.startswith("http://arxiv.org/"):
                url = "https://" + url[len("http://") :]
            if not url or not title:
                continue
            results.append(
                NormalizedSearchResult(
                    title=title,
                    url=url,
                    snippet=summary[:900],
                    provider=self.name,
                    published_date=published[:10] if published else None,
                    score=1.0,
                    is_academic=True,
                )
            )
            if len(results) >= limit:
                break
        return results


class OpenAlexSearchProvider:
    """Queries the free OpenAlex works API with inverted-index abstract reconstruction."""

    name = "openalex"

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._http_client = http_client
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return True

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        cleaned = query.strip()
        if not cleaned:
            return []
        limit = max(1, min(20, int(max_results)))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
        )
        try:
            resp = client.get(
                "https://api.openalex.org/works",
                params={
                    "search": cleaned,
                    "per-page": limit,
                    "select": "id,title,doi,publication_year,primary_location,abstract_inverted_index",
                },
            )
            if resp.status_code >= 400:
                raise SearchProviderError(f"OpenAlex HTTP {resp.status_code}")
            payload = resp.json()
        except SearchProviderError:
            raise
        except Exception as exc:
            raise SearchProviderError(f"OpenAlex search failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        items = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            return []

        results: list[NormalizedSearchResult] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = _collapse_ws(str(item.get("title") or ""))
            if not title:
                continue
            primary_loc = item.get("primary_location") or {}
            landing = (
                str(primary_loc.get("landing_page_url") or "")
                if isinstance(primary_loc, dict)
                else ""
            )
            doi = str(item.get("doi") or "")
            openalex_id = str(item.get("id") or "")
            url = normalize_result_url(landing or doi or openalex_id)
            if not url:
                continue
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            pub_year = item.get("publication_year")
            published_date = str(pub_year) if pub_year else None
            snippet = abstract[:900] if abstract else f"OpenAlex scholarly work ({published_date or 'n/d'}): {title}"
            results.append(
                NormalizedSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    provider=self.name,
                    published_date=published_date,
                    score=0.9,
                    is_academic=True,
                )
            )
            if len(results) >= limit:
                break
        return results


class CrossrefSearchProvider:
    """Queries the free Crossref REST API for DOI metadata and abstracts."""

    name = "crossref"

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._http_client = http_client
        self.timeout_seconds = timeout_seconds

    def is_configured(self) -> bool:
        return True

    def search(self, query: str, max_results: int) -> list[NormalizedSearchResult]:
        cleaned = query.strip()
        if not cleaned:
            return []
        limit = max(1, min(20, int(max_results)))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": _DEFAULT_USER_AGENT},
        )
        try:
            resp = client.get(
                "https://api.crossref.org/works",
                params={"query": cleaned, "rows": limit},
            )
            if resp.status_code >= 400:
                raise SearchProviderError(f"Crossref HTTP {resp.status_code}")
            payload = resp.json()
        except SearchProviderError:
            raise
        except Exception as exc:
            raise SearchProviderError(f"Crossref search failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        message = payload.get("message") if isinstance(payload, dict) else None
        items = message.get("items") if isinstance(message, dict) else None
        if not isinstance(items, list):
            return []

        results: list[NormalizedSearchResult] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            titles = item.get("title") or []
            title = _collapse_ws(str(titles[0])) if isinstance(titles, list) and titles else ""
            doi = _collapse_ws(str(item.get("DOI") or ""))
            raw_url = _collapse_ws(str(item.get("URL") or ""))
            url = normalize_result_url(f"https://doi.org/{doi}" if doi else raw_url)
            if not title or not url:
                continue

            pub_year: str | None = None
            issued = item.get("issued")
            if isinstance(issued, dict):
                parts = issued.get("date-parts")
                if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
                    pub_year = str(parts[0][0])

            venues = item.get("container-title") or []
            venue = _collapse_ws(str(venues[0])) if isinstance(venues, list) and venues else ""
            abstract = _strip_markup(str(item.get("abstract") or ""))
            if abstract:
                snippet = abstract[:900]
            else:
                meta = ", ".join(p for p in (venue, pub_year) if p)
                snippet = f"{title} ({meta})" if meta else title

            results.append(
                NormalizedSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    provider=self.name,
                    published_date=pub_year,
                    score=0.75,
                    is_academic=True,
                )
            )
            if len(results) >= limit:
                break
        return results
