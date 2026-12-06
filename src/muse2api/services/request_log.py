"""Request log: one SQLite row per ``/v1/*`` request, for the dashboard and ``/admin/stats``.

Rows are written by ``api.middleware.RequestLogMiddleware``. Code deeper in the
stack (the gateway) adds to the in-flight row through ``current_record``. Async
image/video submits return 200 straight away, so the task's outcome is written back
onto the submit row when it finishes (``finish_task``) and counts as an error. All
database work runs in a worker thread; a failed write is logged and dropped,
never surfaced to the client.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeVar, cast

from . import _request_log_queries as _q
from ._request_log_queries import FAILED, STATUS_CLASSES, STATUS_FILTERS, WINDOWS, RequestQuery

_T = TypeVar("_T")

log = logging.getLogger(__name__)

# The row being built for the current request. It holds a mutable dict rather than
# values so that writes from copied contexts (streaming body tasks) are still seen.
current_record: ContextVar[dict[str, Any] | None] = ContextVar("current_record", default=None)

COLUMNS = ("ts", "method", "path", "model", "key_id", "key_name", "account_id", "status_code",
           "latency_ms", "stream", "poll", "error", "client_ip", "user_agent", "task_id")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL    NOT NULL,
    method      TEXT    NOT NULL,
    path        TEXT    NOT NULL,
    model       TEXT,
    key_id      TEXT,
    key_name    TEXT,
    account_id  TEXT,
    status_code INTEGER NOT NULL,
    latency_ms  INTEGER NOT NULL,
    stream      INTEGER NOT NULL DEFAULT 0,
    poll        INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    client_ip   TEXT,
    user_agent  TEXT,
    task_id     TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests (ts);
CREATE INDEX IF NOT EXISTS idx_requests_key ON requests (key_id, ts);
CREATE INDEX IF NOT EXISTS idx_requests_account ON requests (account_id, ts);
CREATE INDEX IF NOT EXISTS idx_requests_task ON requests (task_id);
"""

# Columns added after the first release; created on open when missing.
_ADDED_COLUMNS = {"task_status": "TEXT", "task_ms": "INTEGER"}

# Row-insert SQL kept in sync with COLUMNS (static literal, no user input).
_INSERT_SQL = (
    "INSERT INTO requests (ts, method, path, model, key_id, key_name, account_id, "
    "status_code, latency_ms, stream, poll, error, client_ip, user_agent, task_id) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

__all__ = [
    "COLUMNS",
    "FAILED",
    "RequestLog",
    "RequestQuery",
    "STATUS_CLASSES",
    "STATUS_FILTERS",
    "WINDOWS",
    "current_record",
    "note_account",
]


def note_account(account_id: str) -> None:
    """Record the account serving the current request (the last one wins on failover)."""
    record = current_record.get()
    if record is not None:
        record["account_id"] = account_id



class RequestLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._conn: sqlite3.Connection | None = None
        # One connection shared by worker threads; sqlite3 objects are not thread-safe.
        self._lock = threading.Lock()
        # Outcomes of tasks that finished before their submit row was written.
        self._early: dict[str, tuple[Any, ...]] = {}

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA)
            have = {r[1] for r in conn.execute("PRAGMA table_info(requests)")}
            for col, kind in _ADDED_COLUMNS.items():
                if col not in have:
                    # col/kind come only from the fixed _ADDED_COLUMNS constant.
                    conn.execute(f"ALTER TABLE requests ADD COLUMN {col} {kind}")
            self._conn = conn
        return self._conn

    def _call(self, fn: Callable[[sqlite3.Connection], _T], *args: Any) -> _T:
        with self._lock:
            return fn(self._db(), *args)

    async def open(self) -> None:
        try:
            await asyncio.to_thread(self._call, lambda _db: None)
        except Exception:
            # Not fatal: the connection is retried on the next write.
            log.exception("failed to open request log %s", self.path)

    async def close(self) -> None:
        def _close() -> None:
            with self._lock:
                if self._conn is not None:
                    self._conn.close()
                    self._conn = None

        await asyncio.to_thread(_close)

    async def add(self, record: dict[str, Any]) -> None:
        record = {"stream": 0, "poll": 0, **record}
        row = tuple(record.get(c) for c in COLUMNS)
        task_id = None if record["poll"] else record.get("task_id")

        def run(db: sqlite3.Connection) -> None:
            db.execute(_INSERT_SQL, row)
            # Under the same lock as finish_task, so an outcome is never stashed
            # just after this row went in.
            if task_id and (early := self._early.pop(task_id, None)):
                db.execute(_FINISH_SQL, early)

        try:
            await asyncio.to_thread(self._call, run)
        except Exception:
            log.exception("failed to write request log row")

    async def finish_task(self, task_id: str, status: str, finished_at: float,
                          error: str | None = None, account_id: str | None = None) -> None:
        """Write an async task's outcome onto the request that submitted it."""
        args = (status, finished_at, error, account_id, task_id)

        def run(db: sqlite3.Connection) -> None:
            if not db.execute(_FINISH_SQL, args).rowcount:
                # The task beat the response out (e.g. no account available); the
                # submit row picks the outcome up when the middleware writes it.
                self._early[task_id] = args
                while len(self._early) > 200:
                    self._early.pop(next(iter(self._early)))

        try:
            await asyncio.to_thread(self._call, run)
        except Exception:
            log.exception("failed to record outcome of task %s", task_id)

    async def backfill_tasks(self, tasks: list[Any]) -> None:
        """Fill in outcomes for submit rows logged before outcomes were recorded."""
        rows: list[tuple[str, float, str | None, None, str]] = []
        for t in tasks:
            if not t.finished:
                continue
            err: dict[str, Any]
            t_error = getattr(t, "error", None)
            if isinstance(t_error, dict):
                err = cast(dict[str, Any], t_error)
            else:
                err = {}
            rows.append((t.status.value, t.updated_at, err.get("message"), None, t.id))
        if not rows:
            return
        sql = _FINISH_SQL + " AND task_status IS NULL"
        try:
            await asyncio.to_thread(self._call, lambda db: db.executemany(sql, rows))
        except Exception:
            log.exception("failed to backfill task outcomes")

    async def prune(self, retention_days: float) -> int:
        cutoff = time.time() - retention_days * 86400
        try:
            cur = await asyncio.to_thread(
                self._call, lambda db: db.execute("DELETE FROM requests WHERE ts < ?", (cutoff,)))
        except Exception:
            log.exception("failed to prune request log")
            return 0
        if cur.rowcount:
            log.info("pruned %d request log rows older than %s days", cur.rowcount, retention_days)
        return cur.rowcount

    async def query(self, f: RequestQuery = RequestQuery()) -> dict[str, Any]:
        return await _q.query(self, f)

    async def stats(self, window: str) -> dict[str, Any]:
        return await _q.stats(self, window)

    async def key_usage(self) -> dict[str, Any]:
        return await _q.key_usage(self)


_FINISH_SQL = (
    "UPDATE requests SET task_status = ?, task_ms = CAST((? - ts) * 1000 AS INTEGER), "
    "error = COALESCE(error, ?), account_id = COALESCE(account_id, ?) "
    "WHERE task_id = ? AND poll = 0"
)


