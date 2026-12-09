#!/usr/bin/env sh
# Optional Claude Code SessionEnd / Stop hook to wake agent-trace-worker immediately on session exit.
curl -fsS -m 1 -X POST http://127.0.0.1:8430/api/wake >/dev/null 2>&1 || true
