"""Helpers for detecting explicit web-search requests and extracting clean queries."""

from __future__ import annotations

import re

_WEB_SEARCH_TRIGGER_PHRASES = (
    "search online",
    "search the web",
    "search the internet",
    "search for",
    "look up",
    "look it up",
    "check online",
    "web search",
    "find online",
    "browse",
    "google",
)

_WEB_AFTER_TRIGGER_RE = re.compile(
    r"(?i)\b(?:search(?:\s+online|\s+the\s+web|\s+the\s+internet)?|"
    r"look\s+(?:up|it\s+up)|check\s+online|find\s+online|web\s+search|browse|google)\b"
    r"(?:\s+(?:about|for|on|into)\b)?\s+([^?!.;\n]+)"
)

_WEB_TRAILING_FILLER_RE = re.compile(
    r"(?i)(?:[?!.,;:]+\s*(?:it'?s\s+probably|probably|please|thanks|thank\s+you|"
    r"for\s+me|or\s+something\s+like\s+that|something\s+like\s+that).*|"
    r"\s+(?:please|for\s+me|thanks|thank\s+you|or\s+something\s+like\s+that|"
    r"something\s+like\s+that|online|on\s+the\s+web|on\s+the\s+internet|"
    r"from\s+the\s+web|from\s+the\s+internet)\s*)$"
)

_WEB_LEADING_POSSESSIVE_RE = re.compile(r"(?i)^(?:our|my|the)\s+")

_WEB_QUERY_STRIP_RE = re.compile(
    r"(?i)\b("
    r"i'?m sorry|sorry|if you could not hear it properly|could not hear|"
    r"can you|could you|please|actually,?\s*i meant|i meant|"
    r"search online|search the web|search the internet|search for|"
    r"look it up|look up|check online|web search|find online|browse|google|"
    r"it'?s probably|probably|or something like that|something like that|"
    r"some|a new|new"
    r")\b"
)

_IGNORED_TAIL_WORDS = frozenset(
    {
        "it",
        "that",
        "this",
        "me",
        "more",
        "please",
        "online",
        "web",
        "internet",
        "the web",
        "the internet",
    }
)


def user_requested_web_search(user_text: str) -> bool:
    """Return True if *user_text* explicitly asks to search/browse online."""
    lowered = user_text.lower()
    return any(phrase in lowered for phrase in _WEB_SEARCH_TRIGGER_PHRASES)


def _strip_leading_possessive(text: str) -> str:
    candidate = _WEB_LEADING_POSSESSIVE_RE.sub("", text).strip()
    return candidate if len(candidate.split()) >= 2 else text


def build_web_search_query(user_text: str) -> str:
    """Extract a concise search query, stripping conversational preamble and filler."""
    raw = user_text.strip()
    match = _WEB_AFTER_TRIGGER_RE.search(raw)
    if match:
        tail = match.group(1).strip()
        tail = re.sub(r"[?!.,;:()\"']+", " ", tail)
        tail = " ".join(tail.split()).strip()
        tail = _WEB_TRAILING_FILLER_RE.sub("", tail).strip()
        tail = _strip_leading_possessive(tail)
        if len(tail) >= 2 and tail.lower() not in _IGNORED_TAIL_WORDS:
            return tail

    cleaned = _WEB_QUERY_STRIP_RE.sub(" ", raw)
    cleaned = re.sub(r"[?!.,;:()\"']+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    cleaned = _WEB_TRAILING_FILLER_RE.sub("", cleaned).strip()
    cleaned = _strip_leading_possessive(cleaned)
    return cleaned if len(cleaned) >= 3 else raw


# Backwards-compatible internal aliases used by existing tests/callers.
_user_requested_web_search = user_requested_web_search
_build_web_search_query = build_web_search_query
