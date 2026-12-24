# Agent Trace Collector — Repository Guidelines

## Always Update Version & "What's New" on Shipped Changes

Whenever shipping user-facing features, fixes, or performance improvements (before committing/pushing or deploying):

1. **Bump SemVer** (`minor` for new features, `patch` for fixes/perf) and keep all 3 locations in sync (verified automatically by `tests/test_dashboard.mjs`):
   - `src/changelog.json` — update top-level `version` and `released_at` (`YYYY-MM-DD`), and prepend a new entry to `releases` with concise `highlights` (this powers the dashboard **What's New** modal and `GET /api/version`).
   - `rust/Cargo.toml` — update `[workspace.package].version`.
   - `docs/index.html` — update `og:title`, `.version-badge`, and footer version strings.
2. **Validate before pushing**:
   - Run `(cd rust && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace) && node --test tests/test_dashboard.mjs`.

## Data Safety & Local Rollout

- **Never corrupt or delete existing data**: do not run destructive DB migrations, do not mutate stored trajectories in place, and never touch `./exports/_archive_backup/`, `.env`, or `certs/`.
- **Safe container rollout**: rebuild only `web` and `worker` without touching `db`:
  ```bash
  docker compose up -d --build --no-deps web worker
  ```
- **Post-rollout check**: confirm `GET /api/version` returns the bumped version and latest **What's New** release title.
