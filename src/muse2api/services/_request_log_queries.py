"""SQLite query and stats aggregation helpers for RequestLog."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

FAILED = "(status_code >= 400 OR task_status = 'failed')"
WINDOWS = {"1h": (3600, 60), "24h": (86400, 1800), "7d": (7 * 86400, 3 * 3600)}
STATUS_CLASSES = ("2xx", "3xx", "4xx", "5xx")
STATUS_FILTERS = (*STATUS_CLASSES, "failed")


@dataclass(frozen=True)
class RequestQuery:
    """Filter bundle for ``RequestLog.query``."""
    key_id: str | None = None
    account_id: str | None = None
    status: str | None = None
    path: str | None = None
    since: float | None = None
    hide_polls: bool = False
    limit: int = 100
    offset: int = 0


def _percentile(sorted_values: list[int], q: float) -> int | None:
    if not sorted_values:
        return None
    # Nearest-rank percentile.
    idx = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[idx]



async def query(rl: Any, f: RequestQuery = RequestQuery()) -> dict[str, Any]:
    where: list[str] = ["1=1"]
    args: list[Any] = []
    if f.key_id:
        where.append("key_id = ?")
        args.append(f.key_id)
    if f.account_id:
        where.append("account_id = ?")
        args.append(f.account_id)
    if f.status == "failed":
        where.append(FAILED)
    elif f.status in STATUS_CLASSES:
        low = int(f.status[0]) * 100
        where.append("status_code >= ? AND status_code < ?")
        args += [low, low + 100]
    if f.path:
        where.append("path LIKE ? ESCAPE '\\'")
        escaped = f.path.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        args.append(escaped + "%")
    if f.since:
        where.append("ts >= ?")
        args.append(f.since)
    if f.hide_polls:
        where.append("poll = 0")
    cond = " AND ".join(where)

    def run(db: sqlite3.Connection) -> dict[str, Any]:
        # cond is assembled only from fixed fragments below with ? placeholders.
        total = db.execute(f"SELECT COUNT(*) FROM requests WHERE {cond}", args).fetchone()[0]  # noqa: S608
        rows = db.execute(
            f"SELECT * FROM requests WHERE {cond} ORDER BY id DESC LIMIT ? OFFSET ?",  # noqa: S608
            [*args, f.limit, f.offset]).fetchall()
        return {"data": [_row(r) for r in rows], "total": total}

    return await asyncio.to_thread(rl._call, run)


async def stats(rl: Any, window: str) -> dict[str, Any]:
    length, bucket = WINDOWS[window]
    now = time.time()
    # Align buckets to the bucket size so the chart does not shift on every refresh.
    start = (now - length) // bucket * bucket + bucket
    n_buckets = int((now - start) // bucket) + 1
    # Task polls are cheap and frequent; they would drown out real traffic.
    cond, args = "ts >= ? AND poll = 0", (start,)

    def grouped(db: sqlite3.Connection, cols: str) -> list[dict[str, Any]]:
        # cols comes only from fixed internal arguments; cond is whitelisted.
        rows = db.execute(
            f"SELECT {cols}, COUNT(*) AS count, SUM({FAILED}) AS errors "  # noqa: S608
            f"FROM requests WHERE {cond} GROUP BY {cols} ORDER BY count DESC LIMIT 50",
            args).fetchall()
        return [dict(r) for r in rows]

    def run(db: sqlite3.Connection) -> dict[str, Any]:
        total, errors, server_errors = db.execute(
            f"SELECT COUNT(*), COALESCE(SUM({FAILED}), 0), "  # noqa: S608
            f"COALESCE(SUM(status_code >= 500), 0) FROM requests WHERE {cond}",
            args).fetchone()
        latencies = [r[0] for r in db.execute(
            f"SELECT latency_ms FROM requests WHERE {cond} ORDER BY latency_ms", args)]  # noqa: S608
        series = [{"t": start + i * bucket, "count": 0, "errors": 0} for i in range(n_buckets)]
        for idx, count, errs in db.execute(
                f"SELECT CAST((ts - ?) / ? AS INTEGER) AS b, COUNT(*), "  # noqa: S608
                f"SUM({FAILED}) FROM requests WHERE {cond} GROUP BY b",
                (start, bucket, *args)):
            if 0 <= idx < n_buckets:
                series[idx]["count"], series[idx]["errors"] = count, errs
        return {
            "window": window,
            "since": start,
            "bucket_seconds": bucket,
            "total": total,
            "errors": errors,
            "server_errors": server_errors,
            "error_rate": errors / total if total else 0.0,
            "latency_ms": {"p50": _percentile(latencies, 0.50),
                           "p95": _percentile(latencies, 0.95)},
            "by_key": grouped(db, "key_id, key_name"),
            "by_account": grouped(db, "account_id"),
            "by_model": grouped(db, "model"),
            "by_status": grouped(db, "status_code"),
            "series": series,
        }

    return await asyncio.to_thread(rl._call, run)


async def key_usage(rl: Any) -> dict[str, Any]:
    """Per-key request counts in one GROUP BY: everything kept (see retention), the
    last 24h, and the failures among those (4xx/5xx or a failed task). Task polls are excluded, as in ``stats``."""
    since = time.time() - 86400

    def run(db: sqlite3.Connection) -> list[dict[str, Any]]:
        # A bare column next to MAX() takes its value from the max row in SQLite,
        # so key_name is the name used by the key's latest request.
        rows = db.execute(
            "SELECT key_id, key_name, MAX(ts) AS last_request_at, COUNT(*) AS total, "  # noqa: S608 - static column list
            "COALESCE(SUM(ts >= ?), 0) AS requests_24h, "
            f"COALESCE(SUM(ts >= ? AND {FAILED}), 0) AS errors_24h "
            "FROM requests WHERE poll = 0 AND key_id IS NOT NULL "
            "GROUP BY key_id ORDER BY total DESC",
            (since, since)).fetchall()
        return [dict(r) for r in rows]

    return {"since": since, "data": await asyncio.to_thread(rl._call, run)}


def _row(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["stream"], d["poll"] = bool(d["stream"]), bool(d["poll"])
    return d
