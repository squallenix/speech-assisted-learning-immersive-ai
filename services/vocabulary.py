"""Personal vocabulary service for confirmed entities, dynamic Whisper hotwords, and pronunciation maps."""

from __future__ import annotations

import re
from typing import Any

from storage.sqlite import SQLiteStorage

_SPLIT_RE = re.compile(r"[,;\n]+")


class VocabularyService:
    """User-confirmed vocabulary store feeding dynamic STT hotwords, entity resolution, and TTS overrides."""

    def __init__(self, storage: SQLiteStorage) -> None:
        self.storage = storage

    def add_or_update_entry(
        self,
        canonical_name: str,
        *,
        alias: str | None = None,
        spoken_override: str | None = None,
        entity_type: str = "term",
        language: str = "en",
        notes: str = "",
        backend: str = "all",
    ) -> int:
        aliases = [a.strip() for a in _SPLIT_RE.split(alias or "") if a.strip()]
        entity_id = self.storage.upsert_entity(
            canonical_name,
            entity_type=entity_type,
            language=language,
            notes=notes,
            aliases=aliases or None,
        )
        if spoken_override and spoken_override.strip():
            self.storage.upsert_pronunciation(
                canonical_name,
                spoken_override.strip(),
                entity_id=entity_id,
                backend=backend,
                active=True,
            )
        return entity_id

    def list_entities(self) -> list[dict[str, Any]]:
        return self.storage.list_entities()

    def delete_entity(self, entity_id: int) -> bool:
        return self.storage.delete_entity(entity_id)

    def upsert_pronunciation(
        self,
        display_text: str,
        spoken_override: str,
        *,
        entity_id: int | None = None,
        backend: str = "all",
        active: bool = True,
    ) -> int:
        return self.storage.upsert_pronunciation(
            display_text,
            spoken_override,
            entity_id=entity_id,
            backend=backend,
            active=active,
        )

    def list_pronunciations(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return self.storage.list_pronunciations(active_only=active_only)

    def delete_pronunciation(self, pronunciation_id: int) -> bool:
        return self.storage.delete_pronunciation(pronunciation_id)

    def get_active_pronunciation_map(self, backend: str = "kokoro") -> dict[str, str]:
        target_backend = (backend or "kokoro").strip().lower()
        overrides: dict[str, str] = {}
        for row in self.storage.list_pronunciations(active_only=True):
            row_backend = str(row.get("backend") or "all").strip().lower()
            if row_backend not in {"all", "any", target_backend}:
                continue
            display = str(row.get("display_text") or "").strip()
            spoken = str(row.get("spoken_override") or "").strip()
            if display and spoken:
                overrides[display] = spoken
        return overrides

    def build_dynamic_hotwords(
        self,
        *,
        manual_hotwords: str = "",
        active_topic_name: str | None = None,
        max_terms: int = 24,
        max_chars: int = 280,
    ) -> str:
        """Build a compact deduplicated hotword string for Faster-Whisper without over-biasing."""
        candidates: list[str] = []
        for token in _SPLIT_RE.split(manual_hotwords or ""):
            cleaned = token.strip()
            if cleaned:
                candidates.append(cleaned)

        if active_topic_name:
            topic_clean = active_topic_name.replace("_", " ").replace("-", " ").strip()
            if topic_clean:
                candidates.append(topic_clean)

        for entity in self.storage.list_entities():
            canonical = str(entity.get("canonical_name") or "").strip()
            if canonical:
                candidates.append(canonical)

        seen_lower: set[str] = set()
        selected: list[str] = []
        total_len = 0
        for term in candidates:
            low = term.lower()
            if low in seen_lower:
                continue
            projected = total_len + len(term) + (2 if selected else 0)
            if len(selected) >= max_terms or projected > max_chars:
                break
            seen_lower.add(low)
            selected.append(term)
            total_len = projected
        return ", ".join(selected)
