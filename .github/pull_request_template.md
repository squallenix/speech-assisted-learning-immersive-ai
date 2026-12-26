## Summary
Briefly describe what this PR changes and why.

## Related Issue
Closes #

## Checklist
- [ ] Local-first defaults preserved (local LLM generates final answer; cloud/web remain opt-in and off by default).
- [ ] No secrets, API keys, `.env`, personal paths, model weights, or personal study files committed.
- [ ] New outbound HTTP fetches (if any) reuse SSRF checks (`validate_public_http_url`).
- [ ] Offline tests added/updated and `pytest -v` passes.
- [ ] `README.md` / `CHANGELOG.md` updated if user-facing behavior or config changed.
