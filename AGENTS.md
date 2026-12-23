# Agent Trace Collector — Repository Guidelines

## Always Update Version & "What's New" on Shipped Changes

Whenever shipping user-facing features, fixes, or performance improvements (before committing/pushing or deploying):

1. **Bump SemVer** (`minor` for new features, `patch` for fixes/perf) and keep all 5 locations in sync:
   - `src/changelog.json` — update top-level `version` and `released_at` (`YYYY-MM-DD`), and prepend a new entry to `releases` with concise `highlights` (this powers the dashboard **What's New** modal and `GET /api/version`).
   - `src/__init__.py` — update `__version__`.
   - `pyproject.toml` — update `[project].version`.
   - `docs/index.html` — update `og:title`, `.version-badge`, and footer version strings.
   - `tests/test_collector.py` — update the `load_local_changelog()` version/date assertions (`test_v1102_drawer_tech_lens_minimap_and_line_navigation`).
2. **Validate before pushing**:
   - Run `python3 -m json.tool src/changelog.json >/dev/null && python3 -m unittest discover -s tests -v`.

## Data Safety & Local Rollout

- **Never corrupt or delete existing data**: do not run destructive DB migrations, do not mutate stored trajectories in place, and never touch `./exports/_archive_backup/`, `.env`, or `certs/`.
- **Safe container rollout**: rebuild only `web` and `worker` without touching `db`:
  ```bash
  docker compose up -d --build --no-deps web worker
  ```
- **Post-rollout check**: confirm `GET /api/version` returns the bumped version and latest **What's New** release title.
