# Security & Privacy Policy

## Local-First Security Guarantees

Local Study Companion is designed around strict local-first defaults:

- **Loopback-only local LLM default:** `LOCAL_BASE_URL` targets `http://127.0.0.1:<port>/v1` by default. Non-loopback endpoints display an explicit warning in Settings.
- **No secrets in SQLite or logs:** `SQLiteStorage.set_setting()` raises `SecretStorageError` for credential-like keys (`api_key`, `secret`, `password`, `token`, etc.). API keys for optional Cloud Advisors, Tavily, and Brave Search are stored exclusively in **Windows Credential Manager** via `keyring`.
- **Opt-in external access:** Web search (`ALLOW_WEB_SEARCH=false`) and cloud advising (`CLOUD_ENABLED=false`) are strictly disabled by default.
- **Local-only topic protection:** Topics marked **Local-only** are blocked from sending excerpts to external cloud advisors via `PrivacyGuard`.
- **SSRF protection:** `services/web.py` enforces `http://` / `https://` schemes, rejects embedded credentials, resolves DNS and blocks private/loopback/link-local/reserved/multicast/unspecified IPs on **every** request and redirect hop (`follow_redirects=False`), checks content-type allowlists, enforces streaming byte caps, and limits redirect depth.
- **XSS-safe rendering:** Transcript Markdown rendering uses `markdown-it-py` with `html=False`, escaping raw HTML tags from model outputs, documents, and web excerpts.
- **Prompt-injection boundary:** Retrieved passages, web excerpts, and cloud advisory packets are treated as untrusted data, never instructions. Cloud advice cannot invoke tools or override local final synthesis.
- **In-memory audio by default:** Raw microphone audio is never saved to disk unless you explicitly enable `SAVE_RAW_AUDIO=true` (saved strictly under `study_data/audio_debug/`).
- **Safe Markdown exports:** Exports stay inside `study_data/generated_notes/` (or validated topic folders), redact configured secret values, and prevent path traversal.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using **GitHub Security Advisories** (**Security → Report a vulnerability** on this repository). Please include:

1. A clear description of the issue and potential impact.
2. Minimal reproduction steps (using `--fake` mode or mock inputs whenever possible).
3. Your OS, Python version, and relevant non-secret configuration (`--doctor` output with any sensitive details removed).

We will acknowledge reports as quickly as possible and coordinate a fix before public disclosure.
