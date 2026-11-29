# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- **Google Antigravity provider**: Added backend fetcher (`backend/fetchers/antigravity.py`), OAuth 2.0 (PKCE) remote browser sign-in flow, Refresh Token / credential JSON import (`acp_token.json`, `oauth_creds.json`, `antigravity-accounts.json`, `auth.json`), and `retrieveUserQuotaSummary` + `fetchAvailableModels` quota collection for Gemini, Claude & GPT, and Argon pools.
- **Dashboard & Settings UI**: Added Antigravity provider template, SVG icon, multi-group quota card rendering, session/weekly threshold alerts, and per-bucket usage history metrics.
- **Configuration & Tests**: Documented optional `ANTIGRAVITY_OAUTH_*` / `ANTIGRAVITY_USER_AGENT` env vars in `.env.example` and `README.md`, with 12 unit tests in `backend/tests/test_antigravity.py`.

## [v1.11.2] - 2026-11-23

### Fixed

- Downsample usage history across the full range instead of truncating to newest rows.

## [v1.11.1] - 2026-11-16

### Fixed

- Chart Mistral spend in EUR in usage history.

## [v1.11.0] - 2026-11-16

### Added & Fixed

- Show more detail on the usage history graph and wrap interval buttons on the history modal.

## [v1.10.0] - 2026-11-16

### Added

- Add `1h`, `3h`, and `6h` ranges to usage history.

## [v1.9.0] - 2026-11-14

### Added

- Add Mistral AI provider template (Vibe and Studio monthly usage).

## [v1.8.0] - 2026-11-11

### Added & Fixed

- Add OpenCode provider (Go meters, Zen balance, and monthly spend).
- Fix Ollama Cloud fetcher to read usage from `/dashboard` and show monthly cost and requests.
