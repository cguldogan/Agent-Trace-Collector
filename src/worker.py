"""Dedicated 24/7 Background Trace Collector Worker (`agent-trace-worker`).

- Runs an initial incremental scan across all 7 agent trace mounts on startup.
- Sleeps completely idle for `scan_interval_sec` (default 3600s = 1h, configurable
  via `SCAN_INTERVAL_SEC` or dynamically in the Web UI).
- Listens on Postgres `LISTEN trace_scan_wake` so "Scan Now" or `POST /api/wake`
  triggers an immediate sweep without waiting for the timer.
- Updates a lightweight DB heartbeat every 60s while idle (for Docker HEALTHCHECK)
  without touching mounted trace files.
- Never deletes archived sessions when host files disappear — marks them as
  `deleted_on_host` / `source_deleted = TRUE` ("Rescued").
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import inspect
import logging
import os
import select
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from .curation import JudgeClient
from .db import PostgresTraceStore
from .parsers import NormalizedSession
from .parsers.antigravity import discover_antigravity_files, parse_antigravity_file
from .parsers.claude_code import discover_claude_entries, discover_claude_files, parse_claude_file
from .parsers.codex import discover_codex_entries, discover_codex_files, parse_codex_file
from .parsers.copilot import discover_copilot_entries, discover_copilot_files, parse_copilot_file
from .parsers.kilo import get_kilo_signature, parse_kilo_db
from .parsers.omp import discover_omp_entries, discover_omp_files, parse_omp_file
from .parsers.opencode import get_opencode_signature, parse_opencode_db

log = logging.getLogger("trace_worker")
ADVISORY_LOCK_ID = 8430001


def default_trace_roots() -> Dict[str, str]:
    home = os.environ.get("HOST_HOME") or os.path.expanduser("~")
    return {
        "claude-code": os.environ.get("CLAUDE_DIR", os.path.join(home, ".claude", "projects")),
        "codex": os.environ.get("CODEX_DIR", os.path.join(home, ".codex")),
        "opencode": os.environ.get("OPENCODE_DIR", os.path.join(home, ".local", "share", "opencode")),
        "omp": os.environ.get("OMP_DIR", os.path.join(home, ".omp")),
        "antigravity": os.environ.get("ANTIGRAVITY_DIR", os.path.join(home, ".gemini", "antigravity-cli", "brain")),
        "copilot-cli": os.environ.get("COPILOT_DIR", os.path.join(home, ".copilot")),
        "kilo": os.environ.get("KILO_DIR")
        or os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"), "kilo"),
    }


_FAST_ENTRY_DISCOVERERS: Dict[str, Callable[[str], List[Tuple[str, int, int]]]] = {
    "claude-code": discover_claude_entries,
    "codex": discover_codex_entries,
    "omp": discover_omp_entries,
    "copilot-cli": discover_copilot_entries,
}

FILE_AGENTS: List[Tuple[str, Callable[[str], List[str]], Callable[[str], List[NormalizedSession]]]] = [
    ("claude-code", discover_claude_files, parse_claude_file),
    ("codex", discover_codex_files, parse_codex_file),
    ("omp", discover_omp_files, parse_omp_file),
    ("antigravity", discover_antigravity_files, parse_antigravity_file),
    ("copilot-cli", discover_copilot_files, parse_copilot_file),
]

SQLITE_AGENTS: List[Tuple[str, Callable[[str], Optional[Tuple[str, int, int]]], Callable[[str], List[NormalizedSession]]]] = [
    ("opencode", get_opencode_signature, parse_opencode_db),
    ("kilo", get_kilo_signature, parse_kilo_db),
]


def default_backup_path() -> Optional[str]:
    exports_dir = os.environ.get("EXPORTS_DIR")
    if not exports_dir:
        if os.path.isdir("/app/exports"):
            exports_dir = "/app/exports"
        else:
            return None
    return os.path.join(exports_dir, "_archive_backup", "sessions-latest.jsonl.gz")


_BACKUP_DIRTY_LOCK = threading.Lock()
_BACKUP_DIRTY = False


def is_archive_backup_dirty() -> bool:
    with _BACKUP_DIRTY_LOCK:
        return _BACKUP_DIRTY


_LIBC_MALLOC_TRIM: Any = None
try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.malloc_trim.argtypes = [ctypes.c_size_t]
    _libc.malloc_trim.restype = ctypes.c_int
    _LIBC_MALLOC_TRIM = _libc.malloc_trim
except Exception:
    _LIBC_MALLOC_TRIM = None


def _release_idle_memory() -> None:
    """Return freed Python/glibc heap pages to the OS after bursty scan/backup/judge cycles."""
    gc.collect()
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def maybe_run_archive_backup(
    store: Any,
    *,
    force: bool = False,
    dirty: bool = True,
    min_age_sec: Optional[int] = None,
    backup_path: Optional[str] = None,
) -> int:
    """Write an atomic rolling `.jsonl.gz` snapshot to the host-mounted exports folder so
    rescued trajectories and LLM judgments survive even if the Docker DB volume is deleted.
    Respects `BACKUP_MIN_INTERVAL_SEC` (default 3600s) unless `force=True`."""
    global _BACKUP_DIRTY
    if not hasattr(store, "export_backup_snapshot"):
        return 0
    bpath = backup_path or default_backup_path()
    if not bpath:
        return 0
    eff_min_age = (
        int(min_age_sec)
        if min_age_sec is not None
        else max(0, int(os.environ.get("BACKUP_MIN_INTERVAL_SEC", "14400")))
    )
    file_exists = os.path.isfile(bpath)
    if not force:
        if not dirty and file_exists:
            return 0
        if file_exists:
            try:
                age = time.time() - os.stat(bpath).st_mtime
                if age < eff_min_age:
                    if dirty:
                        with _BACKUP_DIRTY_LOCK:
                            _BACKUP_DIRTY = True
                    return 0
            except OSError:
                pass
    try:
        written = store.export_backup_snapshot(bpath)
        if written > 0:
            with _BACKUP_DIRTY_LOCK:
                _BACKUP_DIRTY = False
            log.info("archive backup snapshot updated: %d session(s) -> %s", written, bpath)
        return written
    except Exception as exc:
        log.warning("archive backup snapshot failed: %s", exc)
        return 0
    finally:
        _release_idle_memory()


def run_scan_cycle(
    store: Any,
    roots: Optional[Dict[str, str]] = None,
    force: bool = False,
    concurrency: int = 3,
    run_backup: bool = True,
) -> Dict[str, int]:
    """Run one complete incremental scan & tombstone sweep across all configured agents."""
    t0 = time.monotonic()
    roots = roots or default_trace_roots()
    interval_sec = store.get_scan_interval(int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))

    total_files_ingested = 0
    total_sessions_upserted = 0
    total_files_rescued = 0
    total_files_skipped = 0
    errors: List[str] = []

    # 1. File-based agents (claude-code, codex, omp, antigravity)
    for agent_name, discover_fn, parse_fn in FILE_AGENTS:
        root_dir = roots.get(agent_name, "")
        if not root_dir or not os.path.isdir(root_dir):
            continue

        store.update_heartbeat(
            scan_interval_sec=interval_sec,
            mode="scanning",
            current_agent=agent_name,
        )

        known_sigs = store.load_source_signatures(agent=agent_name)
        entry_discover_fn = _FAST_ENTRY_DISCOVERERS.get(agent_name)
        if entry_discover_fn is not None:
            discovered_entries = entry_discover_fn(root_dir)
            seen_keys = {p for p, _, _ in discovered_entries}
        else:
            discovered_paths = discover_fn(root_dir)
            seen_keys = set(discovered_paths)
            discovered_entries = []
            for path in discovered_paths:
                try:
                    st = os.stat(path)
                    discovered_entries.append((path, st.st_mtime_ns, st.st_size))
                except OSError:
                    continue

        # Detect files deleted by CLI cleanup -> mark rescued!
        # Guard against transient empty VirtioFS/Docker bind-mount blips during macOS sleep/wake:
        active_known = sum(1 for v in known_sigs.values() if v[2] == "active")
        if seen_keys or active_known <= 2:
            rescued = store.mark_missing_sources_deleted(agent_name, seen_keys)
            total_files_rescued += rescued
        else:
            log.warning(
                "%s: mount %s returned 0 files while %d active sources exist; skipping tombstone sweep",
                agent_name,
                root_dir,
                active_known,
            )

        to_parse: List[Tuple[str, int, int]] = []
        for path, mtime_ns, size_b in discovered_entries:
            prev = known_sigs.get(path)
            if not force and prev and prev[0] == mtime_ns and prev[1] == size_b and prev[2] == "active":
                total_files_skipped += 1
                continue
            to_parse.append((path, mtime_ns, size_b))

        if not to_parse:
            continue

        log.info("%s: %d changed/new file(s) to ingest (%d unchanged skipped)", agent_name, len(to_parse), total_files_skipped)
        store.update_heartbeat(
            scan_interval_sec=interval_sec,
            mode="scanning",
            current_agent=f"{agent_name} (0/{len(to_parse)})",
            active_items=[{
                "id": "",
                "agent": agent_name,
                "project": f"{len(to_parse)} changed file(s)",
                "title": f"Ingesting {agent_name} logs...",
            }],
        )

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            future_map = {
                pool.submit(parse_fn, path): (path, mtime_ns, size_b)
                for path, mtime_ns, size_b in to_parse
            }
            done_in_agent = 0
            for fut in as_completed(future_map):
                path, mtime_ns, size_b = future_map[fut]
                done_in_agent += 1
                try:
                    sessions = fut.result()
                    up = store.upsert_source_and_sessions(
                        source_key=path,
                        agent=agent_name,
                        mtime_ns=mtime_ns,
                        size_bytes=size_b,
                        sessions=sessions,
                    )
                    total_files_ingested += 1
                    total_sessions_upserted += up
                except Exception as exc:
                    err_msg = f"{agent_name}:{os.path.basename(path)}: {exc}"
                    log.warning("parse error on %s: %s", path, exc)
                    errors.append(err_msg)
                    store.upsert_source_and_sessions(
                        source_key=path,
                        agent=agent_name,
                        mtime_ns=mtime_ns,
                        size_bytes=size_b,
                        sessions=[],
                        error=str(exc)[:400],
                    )

                if done_in_agent % 25 == 0:
                    store.update_heartbeat(
                        scan_interval_sec=interval_sec,
                        mode="scanning",
                        current_agent=f"{agent_name} ({done_in_agent}/{len(to_parse)})",
                    )

    # 2. SQLite-based agents (opencode, kilo): one database per agent
    for sq_agent, sig_fn, parse_fn in SQLITE_AGENTS:
        sq_root = roots.get(sq_agent, "")
        sq_sig = sig_fn(sq_root) if sq_root and os.path.isdir(sq_root) else None
        if not sq_sig:
            continue
        db_path, mtime_ns, size_b = sq_sig
        known_sq = store.load_source_signatures(agent=sq_agent)
        prev = known_sq.get(db_path)
        if force or not prev or prev[0] != mtime_ns or prev[1] != size_b or prev[2] != "active":
            store.update_heartbeat(
                scan_interval_sec=interval_sec,
                mode="scanning",
                current_agent=sq_agent,
            )
            try:
                known_watermarks = (
                    store.load_session_watermarks(sq_agent)
                    if (not force and hasattr(store, "load_session_watermarks"))
                    else None
                )
                sq_sessions = (
                    parse_fn(sq_root, known_sessions=known_watermarks)
                    if known_watermarks
                    else parse_fn(sq_root)
                )
                up = store.upsert_source_and_sessions(
                    source_key=db_path,
                    agent=sq_agent,
                    mtime_ns=mtime_ns,
                    size_bytes=size_b,
                    sessions=sq_sessions,
                )
                total_files_ingested += 1
                total_sessions_upserted += up
                log.info("%s: ingested %d session(s)", sq_agent, up)
            except Exception as exc:
                log.warning("%s db error: %s", sq_agent, exc)
                errors.append(f"{sq_agent}: {exc}")
        else:
            total_files_skipped += 1

    # 3. Optional deterministic corpus build/test verification metadata (`corpus-results.jsonl`)
    corpus_res_path = os.environ.get("CORPUS_RESULTS_FILE") or os.path.join(
        os.environ.get("HOST_HOME") or os.path.expanduser("~"), "src", "corpus-results.jsonl"
    )
    if corpus_res_path and os.path.isfile(corpus_res_path) and hasattr(store, "sync_corpus_verification_results"):
        try:
            st_cr = os.stat(corpus_res_path)
            known_cr = store.load_source_signatures(agent="corpus-meta")
            prev_cr = known_cr.get(corpus_res_path)
            if force or not prev_cr or prev_cr[0] != st_cr.st_mtime_ns or prev_cr[1] != st_cr.st_size:
                synced = store.sync_corpus_verification_results(corpus_res_path)
                store.upsert_source_and_sessions(
                    source_key=corpus_res_path,
                    agent="corpus-meta",
                    mtime_ns=st_cr.st_mtime_ns,
                    size_bytes=st_cr.st_size,
                    sessions=[],
                )
                log.info("corpus-meta: linked ground-truth build checks onto %d session(s)", synced)
        except Exception as exc:
            log.warning("corpus-meta sync error: %s", exc)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    next_scan = datetime.now(timezone.utc) + timedelta(seconds=interval_sec)
    store.update_heartbeat(
        scan_interval_sec=interval_sec,
        next_scan_at=next_scan,
        mode="idle",
        current_agent=None,
        cycles_delta=1,
        files_ingested_delta=total_files_ingested,
        sessions_upserted_delta=total_sessions_upserted,
        files_rescued_delta=total_files_rescued,
        last_cycle_ms=elapsed_ms,
        last_error="; ".join(errors[:3]) if errors else None,
    )
    log.info(
        "cycle finished in %d ms: files_ingested=%d sessions_upserted=%d rescued=%d skipped=%d",
        elapsed_ms,
        total_files_ingested,
        total_sessions_upserted,
        total_files_rescued,
        total_files_skipped,
    )
    if run_backup:
        maybe_run_archive_backup(
            store,
            dirty=(total_sessions_upserted > 0 or total_files_rescued > 0),
        )
    _release_idle_memory()
    return {
        "files_ingested": total_files_ingested,
        "sessions_upserted": total_sessions_upserted,
        "files_rescued": total_files_rescued,
        "files_skipped": total_files_skipped,
        "elapsed_ms": elapsed_ms,
        "errors": len(errors),
    }


def _supports_kwarg(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def run_llm_judge_batch(
    store: Any,
    force_run: bool = False,
    drain_backlog: bool = False,
    run_backup: bool = True,
) -> Dict[str, int]:
    """Run configured local LLM Quality Judge + Semantic PII Auditor in parallel streams.
    When `drain_backlog=True`, continues draining batches until all queued sessions are evaluated."""
    if not hasattr(store, "get_llm_config"):
        return {"scored": 0, "failed": 0}
    cfg = store.get_llm_config(mask_secret=False)
    if not force_run and not cfg.get("enabled"):
        return {"scored": 0, "failed": 0}
    if not cfg.get("base_url") or not cfg.get("model"):
        return {"scored": 0, "failed": 0}

    interval_sec = store.get_scan_interval(int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
    batch_limit = int(cfg.get("batch_size") or 25)
    target_model = str(cfg.get("model"))
    rejudge_outdated = bool(cfg.get("rejudge_outdated_models", False))
    include_subagents = bool(cfg.get("include_subagents", False))

    client = JudgeClient.from_config(cfg)
    uncapped_client = JudgeClient.from_config({**cfg, "max_pii_chunks": 0, "enable_pii_audit": True})
    pass1_only_client = JudgeClient.from_config({**cfg, "enable_pii_audit": False})
    workers = max(1, min(8, int(cfg.get("concurrency") or 2)))
    quarantine_on_pii = bool(cfg.get("quarantine_on_llm_pii", True))
    auto_scrub_pii = bool(cfg.get("auto_scrub_pii", True))
    model_label = target_model

    total_scored = 0
    total_failed = 0
    attempted_ids: Set[str] = set()
    max_rounds = 40 if drain_backlog else 1

    can_lazy_load_msgs = hasattr(store, "get_session_messages") and _supports_kwarg(store.fetch_unjudged_sessions, "include_messages")
    settle_sec = 0 if force_run else max(0, int(os.environ.get("JUDGE_SETTLE_SEC", "600")))
    supports_settle = _supports_kwarg(store.fetch_unjudged_sessions, "settle_sec")
    for _round in range(max_rounds):
        fetch_kwargs: Dict[str, Any] = {
            "limit": batch_limit,
            "target_model": target_model,
            "rejudge_outdated": rejudge_outdated,
            "include_subagents": include_subagents,
        }
        if can_lazy_load_msgs:
            fetch_kwargs["include_messages"] = False
        if supports_settle and settle_sec > 0:
            fetch_kwargs["settle_sec"] = settle_sec
        pending = [
            r for r in store.fetch_unjudged_sessions(**fetch_kwargs)
            if r["id"] not in attempted_ids
        ]
        if not pending:
            break

        if _round == 0:
            ok_reach, reach_err = client.probe_reachable(timeout_sec=2.0)
            if not ok_reach:
                log.info(
                    "LLM Judge endpoint (%s) not reachable (%s); skipping LLM batch (deterministic heuristic scores remain active)",
                    cfg.get("base_url"),
                    reach_err,
                )
                return {"scored": 0, "failed": 0, "unreachable": 1}

        count_kwargs: Dict[str, Any] = {
            "target_model": target_model,
            "rejudge_outdated": rejudge_outdated,
            "include_subagents": include_subagents,
        }
        if (
            hasattr(store, "count_pending_llm_sessions")
            and settle_sec > 0
            and _supports_kwarg(store.count_pending_llm_sessions, "settle_sec")
        ):
            count_kwargs["settle_sec"] = settle_sec
        total_remaining = (
            store.count_pending_llm_sessions(**count_kwargs)
            if hasattr(store, "count_pending_llm_sessions")
            else len(pending)
        )
        log.info(
            "LLM judge (%s): scoring batch of %d (remaining=%d) with concurrency=%d",
            model_label,
            len(pending),
            total_remaining,
            workers,
        )
        store.update_heartbeat(
            scan_interval_sec=interval_sec,
            mode="judging",
            current_agent=f"{model_label} (0/{total_remaining})",
        )

        import threading

        active_lock = threading.Lock()
        active_map: Dict[str, Dict[str, Any]] = {}
        done_in_batch = 0

        def _judge_row(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            sid_local = r["id"]
            is_single_uncapped = r.get("judged_by_model") == "pending_single_rejudge"
            base_title = (r.get("title") or sid_local)[:78]
            with active_lock:
                active_map[sid_local] = {
                    "id": sid_local,
                    "agent": r.get("agent") or "",
                    "project": r.get("project") or "",
                    "title": base_title,
                    "base_title": base_title,
                    "primary_model": r.get("primary_model") or "",
                    "message_count": int(r.get("message_count") or len(r.get("messages") or [])),
                    "phase": "judging",
                    "chunk_done": 0,
                    "chunk_total": 0,
                }
                snap = list(active_map.values())
            store.update_heartbeat(
                scan_interval_sec=interval_sec,
                mode="judging",
                current_agent=f"{model_label} ({done_in_batch}/{total_remaining})",
                active_items=snap,
            )

            last_hb_ts = [0.0]

            def _on_chunk(done_c: int, tot_c: int) -> None:
                if tot_c <= 1:
                    return
                if tot_c > 24 and done_c not in (0, 1, tot_c) and done_c % 2 != 0:
                    return
                now_mono = time.monotonic()
                is_boundary = done_c in (0, 1, tot_c)
                with active_lock:
                    if sid_local in active_map:
                        active_map[sid_local]["phase"] = "pii_chunks"
                        active_map[sid_local]["chunk_done"] = int(done_c)
                        active_map[sid_local]["chunk_total"] = int(tot_c)
                        active_map[sid_local]["title"] = f"[Chunk {done_c}/{tot_c}] {base_title}"
                    if not is_boundary and (now_mono - last_hb_ts[0]) < 1.5:
                        return
                    last_hb_ts[0] = now_mono
                    csnap = list(active_map.values())
                store.update_heartbeat(
                    scan_interval_sec=interval_sec,
                    mode="judging",
                    current_agent=f"{model_label} ({done_in_batch}/{total_remaining} • chunk {done_c}/{tot_c})",
                    active_items=csnap,
                )

            priv = ((r.get("metadata") or {}).get("privacy")) or {}
            is_hard_quarantined = bool(
                priv.get("sensitive_files_written")
                or priv.get("financial_records_detected")
                or priv.get("personal_mail_detected")
                or priv.get("llm_sensitive_domain")
            )
            if is_single_uncapped:
                chosen_client = uncapped_client
            elif is_hard_quarantined:
                chosen_client = pass1_only_client
            else:
                chosen_client = client
            cancel_fn = None
            if hasattr(store, "is_session_judge_skipped"):
                _skip_cache: Dict[str, Any] = {"ts": 0.0, "val": False}

                def _cached_cancel() -> bool:
                    now_m = time.monotonic()
                    if _skip_cache["ts"] > 0.0 and (now_m - _skip_cache["ts"]) < 2.5:
                        return bool(_skip_cache["val"])
                    val = bool(store.is_session_judge_skipped(sid_local))
                    _skip_cache["ts"] = now_m
                    _skip_cache["val"] = val
                    return val

                cancel_fn = _cached_cancel
            try:
                if cancel_fn and cancel_fn():
                    return {"pii_cancelled": True}
                meta_obj = r.get("metadata") or {}
                cached_chunks_meta = meta_obj.get("pii_clean_chunks") if isinstance(meta_obj, dict) else None
                known_clean_hashes = None
                if (
                    not is_single_uncapped
                    and r.get("judged_by_model") != "pending_privacy_rescan"
                    and isinstance(cached_chunks_meta, dict)
                    and cached_chunks_meta.get("model") == model_label
                    and isinstance(cached_chunks_meta.get("hashes"), list)
                ):
                    known_clean_hashes = cached_chunks_meta["hashes"]
                row_msgs = (
                    r["messages"]
                    if "messages" in r and r["messages"] is not None
                    else (store.get_session_messages(sid_local) if can_lazy_load_msgs else [])
                )
                return chosen_client.judge_messages(
                    row_msgs,
                    int(r.get("tool_error_count") or 0),
                    chunk_workers=bg_chunk_workers,
                    progress_cb=_on_chunk,
                    skip_pass2_if_unusable=(not is_single_uncapped and bool(r.get("privacy_quarantine"))),
                    cancel_check=cancel_fn,
                    project=str(r.get("project") or ""),
                    cwd=str(r.get("cwd") or ""),
                    title=str(r.get("title") or ""),
                    known_clean_chunk_hashes=known_clean_hashes,
                    chunk_semaphore=chunk_sem,
                )
            finally:
                with active_lock:
                    active_map.pop(sid_local, None)

        bg_chunk_workers = max(1, min(4, workers))
        chunk_sem = threading.Semaphore(max(2, workers * 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_judge_row, row): row for row in pending}
            for fut in as_completed(futs):
                row_meta = futs[fut]
                sid = row_meta["id"]
                is_targeted_rejudge = row_meta.get("judged_by_model") in ("pending_single_rejudge", "pending_privacy_rescan")
                attempted_ids.add(sid)
                done_in_batch += 1
                try:
                    verdict = fut.result()
                    if verdict and verdict.get("pii_cancelled"):
                        log.info("LLM judge skipped/cancelled mid-run for %s", sid)
                    elif verdict:
                        store.save_llm_verdict(
                            sid,
                            verdict,
                            judge_model=model_label,
                            quarantine_on_pii=quarantine_on_pii,
                            auto_scrub_pii=auto_scrub_pii,
                            allow_regex_promotion=is_targeted_rejudge,
                        )
                        total_scored += 1
                    else:
                        total_failed += 1
                except Exception as exc:
                    log.warning("LLM judge error for %s: %s", sid, exc)
                    total_failed += 1

                with active_lock:
                    snap_after = list(active_map.values())
                store.update_heartbeat(
                    scan_interval_sec=interval_sec,
                    mode="judging",
                    current_agent=f"{model_label} ({done_in_batch}/{total_remaining})",
                    active_items=snap_after,
                )

    store.update_heartbeat(scan_interval_sec=interval_sec, mode="idle", current_agent=None)
    if total_scored > 0 or total_failed > 0:
        log.info("LLM judge batch complete: scored=%d failed=%d", total_scored, total_failed)
    if run_backup and total_scored > 0:
        maybe_run_archive_backup(store, dirty=True)
    _release_idle_memory()
    return {"scored": total_scored, "failed": total_failed}


def run_auto_scrub_quarantined(store: Any) -> Dict[str, int]:
    """Scrub and promote eligible Quarantined trajectories to Scrubbed:
    1. Multi-turn coding sessions that only had incidental surrogate-replaced assistant tokens
       (no sensitive credential files written) and already passed LLM PII check promote immediately.
    2. Sessions flagged by LLM semantic PII (or not yet LLM-checked) run through the active
       Local LLM to extract `{find, replace}` surrogates and scrub them in-place.
    """
    if not hasattr(store, "fetch_quarantined_sessions"):
        return {"promoted": 0, "kept_quarantined": 0}

    cfg = store.get_llm_config(mask_secret=False) if hasattr(store, "get_llm_config") else {}
    interval_sec = store.get_scan_interval(int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
    can_lazy_scrub = hasattr(store, "get_session_messages") and _supports_kwarg(store.fetch_quarantined_sessions, "include_messages")
    rows = (
        store.fetch_quarantined_sessions(limit=500, include_messages=False)
        if can_lazy_scrub
        else store.fetch_quarantined_sessions(limit=500)
    )
    if not rows:
        return {"promoted": 0, "kept_quarantined": 0}

    promoted = 0
    kept = 0
    needs_llm: List[Dict[str, Any]] = []

    for row in rows:
        priv = (row.get("metadata") or {}).get("privacy") or {}
        sens_written = bool(priv.get("sensitive_files_written"))
        fin_or_mail = bool(
            priv.get("financial_records_detected")
            or priv.get("personal_mail_detected")
            or priv.get("llm_sensitive_domain")
            or row.get("task_type") == "non_coding"
        )
        asst_turns = int(row.get("assistant_turn_count") or 1)
        asst_hits = int(priv.get("assistant_secret_hits") or 0)
        asst_sec_turns = int(priv.get("assistant_secret_turns") or (1 if asst_hits > 0 else 0))
        regex_must_quarantine = (
            sens_written
            or fin_or_mail
            or (asst_turns <= 2 and asst_hits > 0)
            or (asst_sec_turns >= 3 and (asst_sec_turns / max(1, asst_turns)) > 0.30)
        )
        if regex_must_quarantine:
            kept += 1
            continue

        # If already verified clean by LLM semantic audit, promote immediately!
        if row.get("llm_pii_clean") is True:
            store.promote_quarantined_to_scrubbed(row["id"])
            promoted += 1
        else:
            needs_llm.append(row)

    if needs_llm and cfg.get("base_url") and cfg.get("model"):
        import threading

        client = JudgeClient.from_config({**cfg, "enable_pii_audit": True})
        workers = max(1, min(8, int(cfg.get("concurrency") or 2)))
        model_label = str(cfg.get("model"))
        scrub_lock = threading.Lock()
        scrub_active: Dict[str, Dict[str, Any]] = {}
        done = 0

        store.update_heartbeat(
            scan_interval_sec=interval_sec,
            mode="judging",
            current_agent=f"Auto-Scrub {model_label} (0/{len(needs_llm)})",
            active_items=[],
        )

        def _scrub_row(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            sid_local = r["id"]
            base_title = (r.get("title") or sid_local)[:78]
            with scrub_lock:
                scrub_active[sid_local] = {
                    "id": sid_local,
                    "agent": r.get("agent") or "",
                    "project": r.get("project") or "",
                    "title": base_title,
                    "base_title": base_title,
                    "primary_model": r.get("primary_model") or "",
                    "message_count": int(r.get("message_count") or len(r.get("messages") or [])),
                    "phase": "auto_scrub",
                    "chunk_done": 0,
                    "chunk_total": 0,
                }
                ssnap = list(scrub_active.values())
            store.update_heartbeat(
                scan_interval_sec=interval_sec,
                mode="judging",
                current_agent=f"Auto-Scrub {model_label} ({done}/{len(needs_llm)})",
                active_items=ssnap,
            )

            last_scrub_hb = [0.0]

            def _on_scrub_chunk(done_c: int, tot_c: int) -> None:
                if tot_c <= 1:
                    return
                if tot_c > 24 and done_c not in (0, 1, tot_c) and done_c % 2 != 0:
                    return
                now_mono = time.monotonic()
                is_boundary = done_c in (0, 1, tot_c)
                with scrub_lock:
                    if sid_local in scrub_active:
                        scrub_active[sid_local]["chunk_done"] = int(done_c)
                        scrub_active[sid_local]["chunk_total"] = int(tot_c)
                        scrub_active[sid_local]["title"] = f"[Chunk {done_c}/{tot_c}] {base_title}"
                    if not is_boundary and (now_mono - last_scrub_hb[0]) < 1.5:
                        return
                    last_scrub_hb[0] = now_mono
                    csnap = list(scrub_active.values())
                store.update_heartbeat(
                    scan_interval_sec=interval_sec,
                    mode="judging",
                    current_agent=f"Auto-Scrub {model_label} ({done}/{len(needs_llm)} • chunk {done_c}/{tot_c})",
                    active_items=csnap,
                )

            try:
                row_msgs = (
                    r["messages"]
                    if "messages" in r and r["messages"] is not None
                    else (store.get_session_messages(sid_local) if can_lazy_scrub else [])
                )
                return client.judge_messages(
                    row_msgs,
                    int(r.get("tool_error_count") or 0),
                    chunk_workers=scrub_chunk_workers,
                    progress_cb=_on_scrub_chunk,
                    chunk_semaphore=scrub_chunk_sem,
                )
            finally:
                with scrub_lock:
                    scrub_active.pop(sid_local, None)

        scrub_chunk_workers = max(1, min(4, workers))
        scrub_chunk_sem = threading.Semaphore(max(2, workers * 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_scrub_row, r): r["id"] for r in needs_llm}
            for fut in as_completed(futs):
                sid = futs[fut]
                done += 1
                try:
                    verdict = fut.result()
                    if verdict:
                        now_clean = store.save_llm_verdict(
                            sid,
                            verdict,
                            judge_model=model_label,
                            quarantine_on_pii=True,
                            auto_scrub_pii=True,
                            allow_regex_promotion=True,
                        )
                        if now_clean:
                            promoted += 1
                        else:
                            kept += 1
                    else:
                        kept += 1
                except Exception as exc:
                    log.warning("auto-scrub LLM error for %s: %s", sid, exc)
                    kept += 1
                with scrub_lock:
                    ssnap_after = list(scrub_active.values())
                store.update_heartbeat(
                    scan_interval_sec=interval_sec,
                    mode="judging",
                    current_agent=f"Auto-Scrub {model_label} ({done}/{len(needs_llm)})",
                    active_items=ssnap_after,
                )

    store.update_heartbeat(scan_interval_sec=interval_sec, mode="idle", current_agent=None)
    log.info("Auto-scrub quarantined finished: promoted=%d kept_quarantined=%d", promoted, kept)
    if promoted > 0:
        maybe_run_archive_backup(store, dirty=True)
    _release_idle_memory()
    return {"promoted": promoted, "kept_quarantined": kept}


def run_tech_tag_verification(store: Any, force_all: bool = False) -> Dict[str, int]:
    """Run fast 1-shot LLM SFT tech-stack verification across unverified sessions (preserving scores & PII audit state)."""
    if not hasattr(store, "fetch_unverified_tech_tag_sessions"):
        return {"verified": 0, "failed": 0}
    cfg = store.get_llm_config(mask_secret=False) if hasattr(store, "get_llm_config") else {}
    if not cfg.get("base_url") or not cfg.get("model"):
        return {"verified": 0, "failed": 0}

    client = JudgeClient.from_config(cfg)
    initial_total = (
        store.count_unverified_tech_tag_sessions(include_subagents=bool(cfg.get("include_subagents", True)))
        if hasattr(store, "count_unverified_tech_tag_sessions")
        else 0
    )
    if not force_all and initial_total <= 0:
        return {"verified": 0, "failed": 0}

    ok_reach, reach_err = client.probe_reachable(timeout_sec=2.0)
    if not ok_reach:
        log.info(
            "LLM Tech-Verifier endpoint (%s) not reachable (%s); keeping deterministic tech tags v3",
            cfg.get("base_url"),
            reach_err,
        )
        return {"verified": 0, "failed": 0, "unreachable": 1}

    if force_all and hasattr(store, "reset_tech_tag_verification"):
        reset_n = store.reset_tech_tag_verification()
        log.info("Reset tech_tags_verified_version on %d sessions for full LLM tech-stack verification", reset_n)
        initial_total = (
            store.count_unverified_tech_tag_sessions(include_subagents=bool(cfg.get("include_subagents", True)))
            if hasattr(store, "count_unverified_tech_tag_sessions")
            else reset_n
        )

    interval_sec = store.get_scan_interval(int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
    include_subagents = bool(cfg.get("include_subagents", True))
    model_label = str(cfg.get("model") or "llm")
    # 1-shot tech verification uses ~1.2K tokens/call; run 2x configured concurrency (up to 6 streams) for fast drain
    workers = max(2, min(6, int(cfg.get("concurrency") or 2) * 2))

    verified_total = 0
    failed_total = 0
    attempted: Set[str] = set()
    if initial_total <= 0:
        return {"verified": 0, "failed": 0}

    import threading

    tv_lock = threading.Lock()
    tv_active: Dict[str, Dict[str, Any]] = {}
    can_lazy_tv = hasattr(store, "get_session_messages") and _supports_kwarg(
        store.fetch_unverified_tech_tag_sessions, "include_messages"
    )

    for _round in range(40):
        tv_kwargs: Dict[str, Any] = {
            "limit": 60,
            "include_subagents": include_subagents,
        }
        if can_lazy_tv:
            tv_kwargs["include_messages"] = False
        batch = [
            r for r in store.fetch_unverified_tech_tag_sessions(**tv_kwargs)
            if r["id"] not in attempted
        ]
        if not batch:
            break

        def _verify_one(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            sid_local = r["id"]
            base_title = (r.get("title") or sid_local)[:78]
            with tv_lock:
                tv_active[sid_local] = {
                    "id": sid_local,
                    "agent": r.get("agent") or "",
                    "project": r.get("project") or "",
                    "title": f"[Tech Verify] {base_title}",
                    "base_title": base_title,
                    "primary_model": r.get("primary_model") or "",
                    "message_count": int(r.get("message_count") or len(r.get("messages") or [])),
                    "phase": "tech_verify",
                    "chunk_done": 0,
                    "chunk_total": 0,
                }
                snap = list(tv_active.values())
            store.update_heartbeat(
                scan_interval_sec=interval_sec,
                mode="judging",
                current_agent=f"Tech Verify {model_label} ({verified_total}/{initial_total})",
                active_items=snap,
            )
            try:
                row_msgs = (
                    r["messages"]
                    if "messages" in r and r["messages"] is not None
                    else (store.get_session_messages(sid_local) if can_lazy_tv else [])
                )
                return client.verify_tech_stacks(
                    row_msgs,
                    project=str(r.get("project") or ""),
                    cwd=str(r.get("cwd") or ""),
                    title=str(r.get("title") or ""),
                    topic=str(r.get("topic") or ""),
                    judge_reason=str(r.get("judge_reason") or ""),
                    task_type=str(r.get("task_type") or ""),
                    current_tags=list(r.get("tech_tags") or []),
                )
            finally:
                with tv_lock:
                    tv_active.pop(sid_local, None)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_verify_one, row): row["id"] for row in batch}
            for fut in as_completed(futs):
                sid = futs[fut]
                attempted.add(sid)
                try:
                    res = fut.result()
                    if res is not None:
                        store.save_verified_tech_tags(
                            sid,
                            res.get("tech_stacks") or [],
                            model_name=model_label,
                            reason=str(res.get("reason") or ""),
                        )
                        verified_total += 1
                    else:
                        failed_total += 1
                except Exception as exc:
                    log.warning("Tech-stack LLM verify error for %s: %s", sid, exc)
                    failed_total += 1
                with tv_lock:
                    snap_after = list(tv_active.values())
                store.update_heartbeat(
                    scan_interval_sec=interval_sec,
                    mode="judging",
                    current_agent=f"Tech Verify {model_label} ({verified_total}/{initial_total})",
                    active_items=snap_after,
                )

    store.update_heartbeat(scan_interval_sec=interval_sec, mode="idle", current_agent=None)
    log.info("LLM tech-stack verification complete: verified=%d failed=%d", verified_total, failed_total)
    _release_idle_memory()
    return {"verified": verified_total, "failed": failed_total}


def run_daemon(store: PostgresTraceStore, concurrency: int = 3) -> int:
    default_interval = int(os.environ.get("SCAN_INTERVAL_SEC", "3600"))
    store.init_schema(default_interval_sec=default_interval)

    stop_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    lock_conn = store.connect(autocommit=True, direct=True)
    got_lock = lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (ADVISORY_LOCK_ID,)).fetchone()["ok"]
    if not got_lock:
        log.error("Another agent-trace-worker already holds advisory lock %d; exiting.", ADVISORY_LOCK_ID)
        lock_conn.close()
        return 1

    listen_conn = store.connect(autocommit=True, direct=True)
    listen_conn.execute("LISTEN trace_scan_wake;")
    log.info("agent-trace-worker started (default interval=%ds, concurrency=%d)", default_interval, concurrency)

    force_next = False
    try:
        while not stop_requested:
            try:
                scan_res = run_scan_cycle(store, force=force_next, concurrency=concurrency, run_backup=False)
                force_next = False
                judge_res = run_llm_judge_batch(store, force_run=False, run_backup=False)
                tv_res: Dict[str, int] = {"verified": 0}
                if hasattr(store, "get_llm_config") and store.get_llm_config(mask_secret=False).get("enabled"):
                    tv_res = run_tech_tag_verification(store, force_all=False)
                cycle_dirty = bool(
                    scan_res.get("sessions_upserted", 0) > 0
                    or scan_res.get("files_rescued", 0) > 0
                    or judge_res.get("scored", 0) > 0
                    or tv_res.get("verified", 0) > 0
                    or is_archive_backup_dirty()
                )
                maybe_run_archive_backup(store, dirty=cycle_dirty)
            except Exception as exc:
                log.exception("scan/judge cycle failed: %s", exc)
                store.update_heartbeat(mode="idle", last_error=str(exc)[:400])

            interval_sec = store.get_scan_interval(default_interval)
            deadline = time.monotonic() + interval_sec
            next_scan_dt = datetime.now(timezone.utc) + timedelta(seconds=interval_sec)
            store.update_heartbeat(scan_interval_sec=interval_sec, next_scan_at=next_scan_dt, mode="idle")

            while not stop_requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                wait_chunk = min(60.0, remaining)
                readable, _, _ = select.select([listen_conn.fileno()], [], [], wait_chunk)
                if readable:
                    wake_for_scan = False
                    wake_for_judge_only = False
                    wake_for_autoscrub = False
                    wake_for_privacy_rescan = False
                    wake_for_tech_verify = False
                    wake_for_tech_verify_force = False
                    for notify in listen_conn.notifies(timeout=0.05):
                        payload = (notify.payload or "").strip()
                        log.info("received wake notification: %s", payload)
                        if payload == "force_scan":
                            force_next = True
                            wake_for_scan = True
                        elif payload == "rescan_privacy_all":
                            wake_for_privacy_rescan = True
                        elif payload == "run_llm_judge":
                            wake_for_judge_only = True
                        elif payload == "auto_scrub_quarantined":
                            wake_for_autoscrub = True
                        elif payload == "verify_tech_tags":
                            wake_for_tech_verify = True
                        elif payload == "verify_tech_tags_force":
                            wake_for_tech_verify = True
                            wake_for_tech_verify_force = True
                        elif payload == "config_updated":
                            interval_sec = store.get_scan_interval(default_interval)
                            deadline = time.monotonic() + interval_sec
                            next_scan_dt = datetime.now(timezone.utc) + timedelta(seconds=interval_sec)
                            store.update_heartbeat(
                                scan_interval_sec=interval_sec,
                                next_scan_at=next_scan_dt,
                                mode="idle",
                            )
                        else:
                            wake_for_scan = True
                    if wake_for_scan:
                        break
                    if wake_for_privacy_rescan:
                        try:
                            cfg_now = store.get_llm_config(mask_secret=False)
                            llm_on = bool(cfg_now.get("enabled", True))
                            stats_res = store.rescrub_all_stored_sessions(
                                queue_llm_rejudge=llm_on,
                                force_rejudge_all=False,
                                include_subagents=bool(cfg_now.get("include_subagents", False)),
                                progress_cb=lambda done_n, tot_n, cur_title, cur_sid="": store.update_heartbeat(
                                    scan_interval_sec=interval_sec,
                                    mode="scanning",
                                    current_agent=f"Presidio Rescan ({done_n}/{tot_n})",
                                    active_items=[{
                                        "id": cur_sid,
                                        "agent": "presidio",
                                        "project": f"{done_n} / {tot_n} archived sessions",
                                        "title": f"Deterministic Firewall: {cur_title}",
                                        "phase": "presidio",
                                    }],
                                ),
                            )
                            log.info(
                                "Full-corpus Presidio rescan complete: scanned=%d modified=%d new_redactions=%d newly_quarantined=%d queued_llm=%d",
                                stats_res["sessions_scanned"],
                                stats_res["sessions_modified"],
                                stats_res["new_redactions"],
                                stats_res["newly_quarantined"],
                                stats_res["queued_for_llm"],
                            )
                            if llm_on:
                                run_llm_judge_batch(store, force_run=True, drain_backlog=True)
                        except Exception as rexc:
                            log.warning("full-corpus privacy rescan failed: %s", rexc)
                        store.update_heartbeat(
                            scan_interval_sec=interval_sec,
                            next_scan_at=next_scan_dt,
                            mode="idle",
                        )
                    if wake_for_autoscrub:
                        try:
                            run_auto_scrub_quarantined(store)
                        except Exception as sexc:
                            log.warning("auto-scrub failed: %s", sexc)
                        store.update_heartbeat(
                            scan_interval_sec=interval_sec,
                            next_scan_at=next_scan_dt,
                            mode="idle",
                        )
                    if wake_for_judge_only:
                        try:
                            run_llm_judge_batch(store, force_run=True, drain_backlog=True)
                        except Exception as jexc:
                            log.warning("on-demand judge batch failed: %s", jexc)
                        store.update_heartbeat(
                            scan_interval_sec=interval_sec,
                            next_scan_at=next_scan_dt,
                            mode="idle",
                        )
                    if wake_for_tech_verify:
                        try:
                            run_tech_tag_verification(store, force_all=wake_for_tech_verify_force)
                        except Exception as texc:
                            log.warning("on-demand tech-tag LLM verification failed: %s", texc)
                        store.update_heartbeat(
                            scan_interval_sec=interval_sec,
                            next_scan_at=next_scan_dt,
                            mode="idle",
                        )
                else:
                    # Quiet 60s idle heartbeat (zero disk I/O on trace mounts)
                    store.update_heartbeat(
                        scan_interval_sec=interval_sec,
                        next_scan_at=next_scan_dt,
                        mode="idle",
                    )
    finally:
        if stop_requested and is_archive_backup_dirty():
            try:
                maybe_run_archive_backup(store, force=True)
            except Exception:
                pass
        listen_conn.close()
        lock_conn.close()
        if hasattr(store, "close"):
            try:
                store.close()
            except Exception:
                pass
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Background multi-agent SFT trace collector worker")
    ap.add_argument("--once", action="store_true", help="Run a single scan cycle and exit")
    ap.add_argument("--force", action="store_true", help="Re-parse all files ignoring mtime/size cache")
    ap.add_argument("--check-heartbeat", action="store_true", help="Exit 0 if worker heartbeat is fresh")
    ap.add_argument("--backup-now", action="store_true", help="Export an immediate rolling .jsonl.gz archive backup")
    ap.add_argument("--restore-backup", type=str, default="", help="Restore/merge sessions from a .jsonl.gz archive backup")
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("WORKER_CONCURRENCY", "3")))
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = PostgresTraceStore()

    if args.check_heartbeat:
        return 0 if store.check_worker_healthy(max_age_sec=180) else 1

    if args.restore_backup:
        store.init_schema(default_interval_sec=int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
        restored = store.restore_backup_snapshot(args.restore_backup)
        log.info("restored/merged %d session(s) from %s", restored, args.restore_backup)
        return 0

    if args.backup_now:
        store.init_schema(default_interval_sec=int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
        bpath = default_backup_path() or os.path.abspath("./exports/_archive_backup/sessions-latest.jsonl.gz")
        written = maybe_run_archive_backup(store, force=True, backup_path=bpath)
        log.info("backup complete: %d session(s) -> %s", written, bpath)
        return 0

    if args.once:
        store.init_schema(default_interval_sec=int(os.environ.get("SCAN_INTERVAL_SEC", "3600")))
        run_scan_cycle(store, force=args.force, concurrency=args.concurrency)
        return 0

    return run_daemon(store, concurrency=args.concurrency)


if __name__ == "__main__":
    raise SystemExit(main())
