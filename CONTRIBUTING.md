# Contributing to Local Study Companion

Thank you for your interest in improving **Local Study Companion**! Contributions that keep the app reliable, modular, local-first, and privacy-respecting are warmly welcome.

## Development Setup

1. **Fork and clone** the repository:
   ```powershell
   git clone https://github.com/squallenix/speech-assisted-learning-immersive-ai.git
   cd speech-assisted-learning-immersive-ai
   ```
2. **Create a Python 3.12 virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -e ".[all,dev]"
   ```
3. **Create your local config (optional):**
   ```powershell
   copy .env.example .env
   ```
   Never commit `.env` or any API keys.

## Running the App & Diagnostics

```powershell
# Launch offline demo (no LM Studio server, mic, or model downloads needed)
.\run_companion.cmd --fake

# Run environment diagnostics
.\run_companion.cmd --doctor

# Run full automated offline test suite
.\.venv\Scripts\python.exe -m pytest -v
```

On headless systems or CI, set `QT_QPA_PLATFORM=offscreen` when running UI tests:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -v
```

## Engineering Guidelines

- **Local-first by default:** The local LLM always generates the final user-facing answer. Any cloud, web, or heavy ML feature must remain strictly opt-in and off by default.
- **Workspace-local storage:** Keep caches, models, temp files, databases, and debug artifacts inside the workspace (`.cache/`, `models/`, `study_data/`), never hardcoded to `C:\Users`.
- **Credential safety:** Store secrets only in OS Credential Manager (`SecretStore` / `keyring`). Never write keys to SQLite, logs, tests, or exported notes.
- **SSRF & untrusted content:** Any new outbound HTTP fetch must reuse `validate_public_http_url` and enforce timeouts, size caps, and redirect limits. Escape all untrusted HTML in UI formatters.
- **Small, modular files:** Keep modules focused and readable (matching the split across `core/`, `providers/`, `services/`, `services/search/`, `storage/`, and `ui/`).
- **Offline deterministic tests:** Add unit/regression tests under `tests/` using fakes/mocks (`FakeLLMProvider`, `FakeSTTService`, `FakeTTSService`, `httpx.MockTransport`). Do not make tests require live network access, downloaded gigabyte checkpoints, or API keys.

## Submitting a Pull Request

1. Create a feature branch from `main`.
2. Make focused changes with tests covering new behavior or bug fixes.
3. Run `.\.venv\Scripts\python.exe -m pytest -v` and confirm all tests pass.
4. Update `README.md` or `CHANGELOG.md` if user-facing behavior or configuration changed.
5. Open a PR filling out the checklist in `.github/pull_request_template.md`.
