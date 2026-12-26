# Changelog

All notable changes to **Local Study Companion** are documented in this file.

## [1.0.0] — 2026-12-25

### Added
- **Core M0–M6 Platform:**
  - Local LM Studio OpenAI-compatible streaming provider (`providers/lmstudio.py`), deterministic turn orchestration (`core/controller.py`, `core/turn_runner.py`), SQLite WAL + FTS5 schema (`storage/migrations/0001_initial.sql`), and offline `--fake` mode.
  - Push-to-talk CPU voice pipeline (`faster-whisper` INT8 STT, `kokoro-onnx` TTS with Windows SAPI fallback, bounded playback queue, turn-scoped cancellation, and sentence-buffered streaming with URL/code/citation stripping).
  - Topic-scoped hybrid RAG (`FastEmbedCPU` + `ChromaVectorStore` + SQLite FTS5 RRF), incremental file sync, `PrepareSessionService`, `ContextBuilder`, Markdown note exports, evidence-backed misconceptions, Discussion / Research / Exam modes, and non-destructive context compaction (`StudyMemoryService`).
  - Optional SSRF-safe web research (`services/web.py`), one-click **Save & Learn Sources**, optional cloud advisor (`providers/cloud.py` — NVIDIA Build & OpenRouter) with `PrivacyGuard`, and 35-claim benchmark harness (`scripts/benchmark.py`).
- **Voice, VAD & Vocabulary Upgrades (`voice-assistant-upgrade-roadmap-2026.md`):**
  - Bundled **Silero VAD v6 ONNX** auto-detection (zero extra downloads) with tuned thresholds (`0.35`, `150 ms`, `800 ms`), `300 ms` circular pre-roll buffer, optional adaptive silence endpointing, and max-utterance cap.
  - Audio clipping ratio telemetry, gentle normalization, opt-in debug WAV capture under `study_data/audio_debug/`, and removal of double filtering (`vad_filter=False`) so short commands (`"Yes"`, `"No"`, `"Stop"`) are preserved.
  - SQLite migration `0002_voice_and_search.sql` adding `entities`, `entity_aliases`, `pronunciations`, `search_cache`, and `provider_health`.
  - Dynamic STT hotwords, conservative alias/fuzzy entity resolution preserving `raw_text`, multilingual STT language selector (`en` or auto-detect, `task="transcribe"`), spoken-only pronunciation overrides (defaulting to `backend="all"`), and tone-aware prosody with trailing-silence trimming and 8 ms cosine fade-in/out.
- **Modular Multi-Provider Search (`services/search/`):**
  - Free keyless academic APIs (**arXiv Atom**, **OpenAlex** with abstract reconstruction, **Crossref**) with automatic `text/academic-abstract` fallback on blocked/paywalled DOIs.
  - Optional **Tavily** and **Brave Search** API key support (stored strictly in Windows Credential Manager via `SecretStore`), optional self-hosted **SearXNG**, and deterministic **DDGS** fallback.
  - SQLite TTL `search_cache` (never caches empty/error responses), per-provider cooldown circuit breaker, URL deduplication, and `[Web Search Status]` error injection.
- **Carbon Studio UI, Persistence & Normalization:**
  - Compact `1140 × 700` dark layout (min `900 × 580`), crisp rounded pill controls (`ui/carbon_studio.qss`, `ui/theme.py`), 23 local HiDPI Lucide SVG icons (`ui/icons/`, `ui/icons.py`), hideable **Knowledge** stack, collapsible sidebar & right **Studio Inspector** (`Sources`, `Overview`, `Diagnostics` with `Pipeline` latency strip, `Notes`), and 5-tab **Settings** dialog (including **Vocabulary** tab and non-editable **54-voice Kokoro dropdown** loaded from `models/kokoro/voices-v1.0.bin`).
  - Full SQLite persistence of menus, study/inference modes, model ID, sidebar/inspector/Knowledge Stack visibility, active tab/topic, composer toggles (`TTS`, `Edit before send`, `Broaden search`), window size, and Settings values.
  - Text, LaTeX, Markdown, and speech normalization (`services/text_normalizer.py`, XSS-safe `markdown-it-py` rendering with `html=False`), protecting code spans and currency literals while converting LaTeX math and em-dashes to clean Unicode (display) and natural spoken English (TTS).
  - Inline **`▶ Re-hear voice` / `■ Stop voice`** button beneath every Tutor reply (`QTextBrowser` + `VoicePipeline.speak_text()`), allowing on-demand playback of current and past session messages even when `TTS: Off`.
  - Portable `run_companion.cmd` and `run_companion.ps1` launchers keeping all caches, models, and temp files inside the workspace directory.

### Fixed
- Reloaded persisted `local.*`, `cloud.*`, `privacy.allow_web_search`, `inference.mode`, `voice.*`, `search.*`, and `ui.*` settings properly on restart so menu/model changes are not overwritten by `.env`.
- Fixed Qt 6 QSS border-radius clamping that caused rounded pill buttons and chips to render square.
- Fixed Settings dialog audio dropdown widths (`Input Microphone` / `Output Speaker`), combo box chevron arrows, and escaped literal `&` mnemonics (`&&`).
- Fixed streaming `Tutor` header concatenation (`TutorPerplexity`) by inserting a fresh body block with clean normal-weight formatting.
- Fixed voice recording/STT error badge and input-box re-enable ordering in `ui/workers.py`.
- Fixed Inspector `×` close button sync with top-bar `Inspector` toggle.
- Fixed pronunciation override backend matching so user-entered overrides work across Kokoro, Windows SAPI, and fake TTS backends.
