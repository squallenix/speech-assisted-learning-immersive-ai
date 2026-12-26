# Local Study Companion (v1.0.0)

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Platform Windows](https://img.shields.io/badge/platform-Windows-0078D4?logo=windows&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![Tests 130 passed](https://img.shields.io/badge/tests-130%20passed-brightgreen)

A local-first Windows desktop voice and text technical study companion built to challenge your understanding of technical topics, ground corrections in your local study materials, optionally verify claims via web/academic research or a cloud advisor, and export source-linked Markdown notes.

- **Local-first by default:** All final user-facing answers (spoken and transcript) are generated locally through LM Studio. Cloud advisory and external search are strictly off by default and require explicit opt-in.
- **Workspace-local resources:** All pip caches, model caches (`HF_HOME`, `FASTEMBED_CACHE_PATH`, `XDG_CACHE_HOME`, `TORCH_HOME`), STT/TTS/embedding/VAD weights (`models/`), temporary SAPI WAVs (`.cache/tmp`), debug WAVs (`study_data/audio_debug/`), SQLite DB (`study_data/app.sqlite3`), ChromaDB index (`study_data/vector_index/`), exported notes (`study_data/generated_notes/`), and benchmarks (`study_data/benchmarks/`) live inside this workspace directory instead of `C:\Users`.
- **Target environment:** Windows 64-bit, Python 3.12, 8 GB+ VRAM GPU recommended for local LLMs (tested on NVIDIA RTX 5060, 16 GB RAM, SSD).
- **Specs, roadmap & changelog:** See [Local_Study_Companion_Build_Spec.md](Local_Study_Companion_Build_Spec.md), [voice-assistant-upgrade-roadmap-2026.md](voice-assistant-upgrade-roadmap-2026.md), and [CHANGELOG.md](CHANGELOG.md).

## Installation from Source

```powershell
git clone https://github.com/squallenix/speech-assisted-learning-immersive-ai.git
cd speech-assisted-learning-immersive-ai

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[all,dev]"

copy .env.example .env
```

> **Note:** On Windows, `.\run_companion.cmd` and `.\run_companion.ps1` automatically keep caches, model downloads, and temp files inside the workspace folder.

## Quick Launch (Windows)

```powershell
# Portable launcher (CMD or PowerShell — sets workspace-local cache/temp/model env vars)
.\run_companion.cmd
.\run_companion.ps1

# Offline demo with no LM Studio server, mic, or downloaded models required
.\run_companion.cmd --fake

# Environment & runtime diagnostics
.\run_companion.cmd --doctor

# Initialize/migrate SQLite schema only
.\run_companion.cmd --init-db
```

## Key Features

### Carbon Studio Desktop UI (`ui/`)
- **Minimal dark layout (`1140 × 700` launch, `900 × 580` min):** Neutral carbon surfaces (`#0E0E10`–`#25252B`), rounded pill controls (`ui/carbon_studio.qss`, `ui/theme.py`), and workspace-local Lucide SVG icons (`ui/icons/`, rendered at 2× HiDPI via `ui/icons.py`).
- **Collapsible workspace panels:** Far-left icon rail, collapsible left **Sessions / Knowledge** sidebar (hamburger toggle), hideable **Knowledge** stack (header eye-off icon or menu toggle), and collapsible right **Studio Inspector** (`Sources`, `Overview`, `Diagnostics` with live `Pipeline` latency strip, `Notes`).
- **Persistent state:** All menu choices, study/inference modes, selected model, sidebar/inspector/Knowledge Stack visibility, active tab, active topic, toggles (`TTS`, `Edit before send`, `Broaden search`), window size, and Settings values are persisted in SQLite (`ui.*`, `voice.*`, `local.*`, `cloud.*`, `search.*`). API keys are stored exclusively in Windows Credential Manager via `keyring` (never SQLite).
- **Unified composer & per-chat replay:** Push-to-talk `Speak (Ctrl+Space)` button with active vermilion listening strip (`Edit before send` + live mic meter + `Stop`), `Mic ready` / rejection status badge, `Web` and `TTS` pill toggles, `Tools ▾` menu (`Search Web...`, `Fetch Public URL...`, `Ask Exam Question`, `Verify with Cloud Advisor`), and an inline **`▶ Re-hear voice` / `■ Stop voice`** button beneath every Tutor reply (via `QTextBrowser` + `VoicePipeline.speak_text()`, works on current and past sessions even when `TTS: Off`).
- **5-tab Settings dialog:** `Local LLM`, `Voice & Audio` (non-editable dropdown populated with all **54** Kokoro voices from `models/kokoro/voices-v1.0.bin`), `Cloud & Privacy`, `Vocabulary` (user-confirmed terms, aliases & spoken-only TTS overrides), and `Storage & Advanced`.

### Voice, VAD, Vocabulary & Prosody Pipeline (`services/`)
- **Audio capture (`services/audio.py`):** 16 kHz mono SoundDevice capture with RMS, peak-frame RMS, clipping ratio diagnostics (warns above 1% clipping), gentle normalization, and opt-in debug WAV capture under `study_data/audio_debug/`.
- **Silero VAD v6 ONNX (`services/vad.py`):** Automatically reuses bundled `silero_vad_v6.onnx` from `faster-whisper` (zero extra downloads) or `models/silero-vad/silero_vad.onnx`, with NumPy energy fallback, circular pre-roll buffering (`300 ms`), and optional adaptive silence endpointing + max-utterance cap.
- **STT & personal vocabulary (`services/stt.py`, `services/vocabulary.py`, `services/entity_resolution.py`):** CPU INT8 `faster-whisper` (`vad_filter=False` to avoid double filtering, short commands like `"Yes"`/`"Stop"` preserved, `STT_LANGUAGE=en` or auto-detect multilingual with `task="transcribe"`). Dynamic hotwords combine manual entries, active topic names, and confirmed vocabulary; conservative alias/fuzzy entity resolution preserves `raw_text`.
- **TTS & prosody (`services/tts.py`, `services/pronunciation.py`, `services/prosody.py`, `services/speech_buffer.py`):** Local Kokoro ONNX (`54` selectable voices) with Windows SAPI fallback, spoken-only pronunciation overrides (never altering visible text or search queries), tone-aware bounded speed & pause adjustments, trailing-silence trim, and 8 ms cosine fade-in/out to prevent clicks.

### Text, LaTeX & Markdown Normalization (`services/text_normalizer.py`, `ui/formatters.py`)
- **Input cleanup:** Unicode NFC, zero-width character stripping, curly-quote & NBSP normalization.
- **Display rendering:** Converts inline/display LaTeX math (`($\ln$)` → `(ln)`, `$1 \text{ nat} \approx 1.44 \text{ bits}$` → `1 nat ≈ 1.44 bits`, `\frac`, `\sqrt`, Greek, superscripts/subscripts) to crisp Unicode and renders Markdown (`**bold**`, `*italic*`, `` `code` ``, fenced blocks, lists, blockquotes) safely via `markdown-it-py` (`html=False` — untrusted HTML is strictly escaped). Code spans (`` `$HOME` ``) and currency amounts (`$5 and $10`) are protected.
- **Speech normalization:** Turns LaTeX/Unicode math into natural spoken English (`"natural log"`, `"1 nat approximately 1.44 bits"`) and converts word-joining em-dashes into spoken pauses for Kokoro TTS.

### Modular Multi-Provider Search & Learning (`services/search/`, `services/web.py`)
- **Free keyless academic APIs (on when Web Search is enabled):** **arXiv Atom**, **OpenAlex** (with abstract reconstruction), and **Crossref** for research/paper/technique queries with automatic `text/academic-abstract` fallback when publisher DOIs block HTTP fetches.
- **Optional hosted / self-hosted providers:** **Tavily** and **Brave Search** (keys stored in Windows Credential Manager), optional local/self-hosted **SearXNG**, and **DDGS** fallback.
- **Reliability & safety:** SQLite `search_cache` with category TTLs (never caches empty/error responses), per-provider cooldown circuit breakers (`provider_health`), URL canonicalization/deduplication, and strict SSRF validation (`validate_public_http_url` on every hop and fallback snippet).
- **One-click `Save & Learn Sources`:** Saves fetched web/academic sources into a study topic folder and indexes them into ChromaDB + FTS5 so the tutor retains them across sessions.

## Optional Model Downloads (Workspace `models/` — Never `C:\`)

Models are **not** downloaded automatically. Download explicitly when ready:

```powershell
.\.venv\Scripts\python.exe scripts/download_voice_models.py --stt base.en   # models/faster-whisper/
.\.venv\Scripts\python.exe scripts/download_voice_models.py --kokoro        # models/kokoro/
.\.venv\Scripts\python.exe scripts/download_voice_models.py --embed         # models/fastembed/
.\.venv\Scripts\python.exe scripts/download_voice_models.py --all           # all three
```

Optional custom Silero VAD: place `silero_vad.onnx` at `models/silero-vad/silero_vad.onnx` (otherwise the bundled `silero_vad_v6.onnx` in `faster-whisper` is used automatically).

## LM Studio & Optional Cloud Advisor Setup

1. **LM Studio (Local Final Generator):** Download a chat GGUF model (e.g., Qwen 3.5 9B Q4_K_M), load it, and start the Local Server (`http://127.0.0.1:1234/v1` or `:1235/v1`, `8192` context tokens). For Qwen 3.5 speed, you can set `LOCAL_REASONING_EFFORT=none` in **Settings → Local LLM**.
2. **Optional Cloud Advisor (NVIDIA Build or OpenRouter — OFF by default):** Open **Settings → Cloud & Privacy**, enable **Enable optional cloud advisor**, enter your base URL (`https://integrate.api.nvidia.com/v1` or `https://openrouter.ai/api/v1`), paste the exact model ID, and enter your API key (saved to Windows Credential Manager via `keyring`, never SQLite). Topics marked **Local-only** are strictly blocked from leaving the device.

## Project Architecture

```text
app.py                      # Entrypoint, CLI flags, startup persisted-settings loader
config.py                   # Pydantic AppConfig & SecretStore (Windows Credential Manager)
core/
  controller.py             # StudyController (sessions, topics, settings, delegation)
  turn_runner.py            # Streaming turn orchestration, web status injection, cloud advisory
  web_query.py              # Explicit web search intent detection & query cleanup
  prompts.py, context.py, events.py, routing.py, schemas.py
providers/
  base.py, lmstudio.py, cloud.py, fake.py
services/
  audio.py, vad.py, stt.py, tts.py, voice_pipeline.py
  speech_buffer.py, prosody.py, pronunciation.py, text_normalizer.py
  vocabulary.py, entity_resolution.py
  ingestion.py, retrieval.py, prepare.py, memory.py, notes.py, privacy.py, web.py
  search/
    provider.py, academic_provider.py, web_providers.py, cache.py, manager.py
storage/
  sqlite.py, repos_knowledge.py, repos_study.py, repos_vocab_search.py
  migrations/0001_initial.sql, 0002_voice_and_search.sql
ui/
  main_window.py, layout_builder.py, study_mixin.py, voice_mixin.py
  settings.py, formatters.py, theme.py, carbon_studio.qss, icons.py, workers.py
  icons/                    # Local Lucide SVG icons (23 icons + combo chevron)
scripts/
  doctor.py, download_voice_models.py, benchmark.py
tests/
  test_*.py                 # 130 automated tests (UI, replay, search, voice, prosody, normalizer, RAG, SSRF)
```

## Evaluation & Benchmarking

```powershell
.\.venv\Scripts\python.exe scripts/benchmark.py --mode fake --limit 10
.\.venv\Scripts\python.exe scripts/benchmark.py --mode local
.\.venv\Scripts\python.exe scripts/benchmark.py --mode local --held-out-only
.\.venv\Scripts\python.exe scripts/benchmark.py --mode hybrid --held-out-only
```

Reports are saved under `study_data/benchmarks/` with accuracy, abstention appropriateness, invented source IDs (target: `0`), unauthorized cloud calls (target: `0`), latency p50/p95, peak RSS RAM, and GPU VRAM.

## Windows Packaging (Optional PyInstaller One-Dir)

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe -m PyInstaller --onedir --windowed --name LocalStudyCompanion app.py
```

Copy `.env.example` beside `LocalStudyCompanion.exe` as `.env` and point `STUDY_MATERIALS_DIR`, `STUDY_DATA_DIR`, `CACHE_DIR`, and `MODELS_DIR` to your preferred non-`C:` SSD folders.

## Tested Versions (v1.0.0)

| Component | Tested Version | Notes |
|---|---|---|
| Python | 3.12.9 (64-bit Windows) | Pinned `>=3.12,<3.13` |
| GPU | NVIDIA GeForce RTX 5060 (8151 MiB) | Detected via `nvidia-smi` |
| PySide6 | 6.12.1 | Carbon Studio dark UI + HiDPI `QtSvg` icons |
| markdown-it-py | 4.4.0 | Safe (`html=False`) Markdown rendering |
| sounddevice / numpy | 0.5.6 / 2.5.5 | 17 input / 17 output audio devices |
| faster-whisper / ctranslate2 | 1.2.1 / 4.9.4 | CPU INT8 STT (`base.en` cached locally) |
| kokoro-onnx / onnxruntime | 0.6.1 / 1.32.0 | 54 Kokoro voices + SAPI fallback + Silero VAD v6 ONNX |
| PyMuPDF | 2.3 | `import pymupdf`; encrypted & scanned PDF detection |
| FastEmbed / ChromaDB | 0.10.0 / 1.5.9 | `embedding_function=None` (no `C:` downloads) |
| ddgs / trafilatura | 9.16.1 / 2.4.0 | Optional fallback web search & extraction |
| SQLite | 3.45.3 | `journal_mode=wal` + `FTS5` (migrations `0001`–`0002`) |
| openai / httpx / keyring | 3.76.1 / 0.29.0 / 25.7.0 | Local/cloud clients, academic APIs, OS Credential Manager |
| pytest / pytest-asyncio | 9.2.0 / 1.5.0 | **130/130 automated tests passing** |

## Implementation Checklist

- [x] **M0–M6 Core:** Local LM Studio streaming, CPU voice pipeline, topic-scoped hybrid RAG, SSRF-safe web research, Markdown exports, misconceptions, optional cloud advisor with `PrivacyGuard`, context compaction, and benchmark harness.
- [x] **Voice & Search Roadmap Upgrades:** Silero VAD v6 ONNX + pre-roll + adaptive endpointing, dynamic hotwords & entity resolution, spoken-only pronunciation overrides, tone-aware prosody & click-free audio polish, clipping diagnostics, multilingual STT option, free academic APIs (`arXiv`, `OpenAlex`, `Crossref`), optional `Tavily`/`Brave`/`SearXNG`, SQLite TTL cache & circuit breaker.
- [x] **UI, Persistence, Replay & Normalization Polish:** Carbon Studio redesign (`1140 × 700` compact launch, rounded pills, 23 Lucide SVG icons, hideable Knowledge Stack, 54-voice Kokoro dropdown, Vocabulary tab), full SQLite UI/menu/settings persistence, LaTeX/Markdown/TTS normalization, streaming header glue fix, and inline per-chat **`▶ Re-hear voice` / `■ Stop voice`** replay.

## Verified Live Checks

- `.\run_companion.cmd --doctor`: all checks `[OK]` (LM Studio reachable on `127.0.0.1:1235`, Whisper `base.en`, Kokoro ONNX, `silero-vad-onnx-v6 (cpu)`, FastEmbed, SQLite WAL/FTS5).
- Live academic search: `ArxivSearchProvider` and `OpenAlexSearchProvider` returned real papers and abstracts with zero API keys.
- Live OpenRouter cloud advisor health & advisory verified (`nvidia/nemotron-3.5-super-vl:free`).
- Run `scripts/benchmark.py --mode local` or `--mode hybrid` when you want full hardware/quality benchmark reports in `study_data/benchmarks/`.

## Contributing, Security & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **Security & Privacy:** Report vulnerabilities privately via GitHub Security Advisories — see [SECURITY.md](SECURITY.md).
- **License:** Released under the [MIT License](LICENSE). Third-party asset and dependency licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
