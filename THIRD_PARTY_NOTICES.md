# Third-Party Notices

Local Study Companion uses open-source libraries, assets, and optional local models. Each component remains subject to its respective license.

## Bundled Assets

| Asset | Location | License | Source |
|---|---|---|---|
| **Lucide Icons** (23 SVG icons + muted chevron variant) | `ui/icons/*.svg` | ISC License | https://lucide.dev / https://github.com/lucide-icons/lucide |

## Key Python Dependencies

| Package | License | Notes |
|---|---|---|
| **PySide6 / Qt for Python** | LGPLv3 / GPLv3 (commercial option) | Native Windows desktop UI and `QtSvg` icon rendering |
| **faster-whisper** | MIT | Local CPU INT8 speech-to-text |
| **CTranslate2** | MIT | Inference backend for Faster-Whisper |
| **Silero VAD** (`silero_vad_v6.onnx`) | MIT | Bundled inside `faster-whisper` assets; CPU ONNX voice activity detection |
| **kokoro-onnx** | MIT | Local ONNX runtime wrapper for Kokoro TTS |
| **Kokoro-82M** (optional download) | Apache-2.0 | Weights downloaded by user into `models/kokoro/` |
| **FastEmbed** | Apache-2.0 | Local CPU embeddings (`BAAI/bge-small-en-v1.5`) |
| **ChromaDB** | Apache-2.0 | Persistent local vector store |
| **PyMuPDF** (`pymupdf`) | AGPLv3 / commercial option | Optional PDF parsing. If redistributing closed-source binaries, review AGPLv3 terms or obtain a commercial license from Artifex. |
| **Trafilatura** | Apache-2.0 | Optional web page text extraction |
| **DDGS** (`ddgs`) | MIT | Optional keyless fallback web search |
| **markdown-it-py** | MIT | Safe (`html=False`) Markdown rendering |
| **sounddevice** | MIT | Local microphone capture and speaker playback |
| **NumPy** | BSD-3-Clause | Audio DSP and vector math |
| **Pydantic / pydantic-settings** | MIT | Typed configuration and schema validation |
| **HTTPX** | BSD-3-Clause | HTTP client for web/academic APIs |
| **OpenAI Python SDK** | Apache-2.0 | OpenAI-compatible client for LM Studio and optional cloud advisors |
| **keyring** | MIT | OS credential storage (Windows Credential Manager) |
| **pytest / pytest-asyncio** | MIT / Apache-2.0 | Automated offline test suite |

## External Keyless APIs (Opt-In Only)

When the user explicitly enables **Web Research**, the app may query public academic APIs according to each provider's terms of service:

- **arXiv Atom API** — https://info.arxiv.org/help/api/index.html
- **OpenAlex API** — https://docs.openalex.org/
- **Crossref REST API** — https://www.crossref.org/documentation/retrieve-metadata/rest-api/
