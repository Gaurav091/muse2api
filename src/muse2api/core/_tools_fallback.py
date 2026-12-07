"""Refusal detection and fallback tool-call synthesis."""

from __future__ import annotations

import re
from typing import Any

from ._tools_constants import (
    _BASE_GIT_RE,
    _FILE_PATH_RE,
    _GIT_STATUS,
    _QUALITY_WORDS,
    _SAFE_CMD_HEAD_RE,
    _STOP_WORDS,
    GIT_STATUS_SHORT,
    MUSE2API_ROOT,
    TRADING_FIRM_ROOT,
    is_refusal,
)
from ._tools_parser import _build_call_entry
from ._tools_prompt import _pick_tool


def _mentions(low: str, words: tuple[str, ...]) -> bool:
    """True when any ``words`` occurs in ``low``."""
    return any(w in low for w in words)

def _git_workspace_prefix(low: str) -> str:
    """Target workspace prefix if the query specifies a repo or drive."""
    if _mentions(low, ("trading", "firm", "options", "drive d", "indian firm")):
        return f'cd "{TRADING_FIRM_ROOT}" && '
    if "muse2api" in low or "/users/gaurav_batra/muse2api" in low:
        return f"cd {MUSE2API_ROOT} && "
    return ""

def _recent_commit_count(low: str) -> str:
    """Number of recent commits requested in the query (or a default)."""
    m = re.search(r"last\s+(\d+)\s+commits?", low)
    return m.group(1) if m else "3"

def _git_request_kind(low: str) -> str | None:
    """Classify a git request as status / log / diff / both, else None."""
    if _mentions(low, ("uncommitted", "uncommited")):
        return "uncommitted"
    if _mentions(low, ("changes",)) and _mentions(
        low,
        ("current", "currecnt", "evaluate", "review", "check", "look", "git", "repo", "local"),
    ):
        return "uncommitted"
    if _mentions(low, ("codebase", "entire codebase", "repo", "repository")) and _mentions(
        low, ("access", "reach", "mounted", "see", "edits", "edit")
    ):
        return "status"
    wants_status = _mentions(low, ("status", _GIT_STATUS))
    wants_log = _mentions(low, ("commit", "git log", "log"))
    if wants_status and wants_log:
        return "status_log"
    if wants_status:
        return "status"
    if wants_log:
        return "log"
    return None

def _clean_git_args(args_str: str) -> list[str]:
    """Clean git arguments by removing stop words."""
    clean_args: list[str] = []
    for a in args_str.split():
        if a.lower() in _STOP_WORDS:
            break
        clean_args.append(a)
    return clean_args

def _parse_git_subcommand(user_query: str) -> str | None:
    """Clean git subcommand + args (stopping at natural-language filler words)."""
    m = _BASE_GIT_RE.search(user_query)
    if not m:
        return None
    base_cmd = m.group(1).strip()
    clean_args = _clean_git_args(user_query[m.end():])
    return f"{base_cmd} {' '.join(clean_args)}".strip()

def _clean_git_command(user_query: str) -> str | None:
    """A git command matching the user's query, with a workspace prefix."""
    low = user_query.lower()
    prefix = _git_workspace_prefix(low)
    kind = _git_request_kind(low)
    if kind == "uncommitted":
        return f"{prefix}{GIT_STATUS_SHORT} && git diff --stat"
    if kind == "status_log":
        return f"{prefix}{GIT_STATUS_SHORT} && git log -n {_recent_commit_count(low)} --oneline"
    if kind == "status":
        return f"{prefix}{GIT_STATUS_SHORT}"
    if kind == "log":
        return f"{prefix}git log -n {_recent_commit_count(low)} --oneline"
    sub = _parse_git_subcommand(user_query)
    return f"{prefix}{sub}" if sub else None

def _repo_check_command(low: str) -> str | None:
    """A combined repo health command when the user asks about muse2api checks."""
    if "muse2api" not in low:
        return None
    if _mentions(
        low,
        (
            "sonar", "cc", "prefly", "pyrefly", "pylance",
            "lint", "issue", "issues",
        ),
    ) or ("check" in low and _GIT_STATUS not in low and "pytest" not in low
          and "uncommitted" not in low and "uncommited" not in low):
        return (
            f"cd {MUSE2API_ROOT} && {GIT_STATUS_SHORT} && "
            ".venv/bin/ruff check src tests && .venv/bin/pyrefly check src/"
        )
    return None

def _pytest_command(user_query: str) -> str | None:
    """Normalize a pytest invocation mentioned in the query."""
    m = re.search(r"\bpytest\b", user_query, re.IGNORECASE)
    if not m:
        return None
    rest = user_query[m.end():].split("\n", 1)[0]
    tail = re.sub(r"^\s+on\s+", " ", rest, flags=re.IGNORECASE).strip()
    # Truncate at the first trailing keyword separator (linear scan, no backtracking).
    _cut = len(tail)
    _low_tail = tail.lower()
    for _sep in (",", ";", " and", " then", " to", " for", " with"):
        _idx = _low_tail.find(_sep)
        if _idx != -1 and _idx < _cut:
            _cut = _idx
    tail = tail[:_cut].strip()
    cmd = f".venv/bin/python -m pytest {tail}".strip()
    low = user_query.lower()
    prefix = _git_workspace_prefix(low)
    if _GIT_STATUS in low:
        return f"{prefix}{GIT_STATUS_SHORT} && {cmd}"
    return f"{prefix}{cmd}"

def _run_command(user_query: str) -> str | None:
    """A bare run/execute command mentioned in the query (only real shell commands)."""
    m = re.search(r"\b(?:run|execute)\b", user_query, re.IGNORECASE)
    if m is None:
        return None
    rest = user_query[m.end():].split("\n", 1)[0].lstrip()
    if not rest:
        return None
    if rest.startswith("`") and "`" in rest[1:]:
        cmd = rest.split("`")[1].strip()
        return cmd or None
    if _SAFE_CMD_HEAD_RE.match(rest):
        return rest
    return None

def _quality_repo_query(low: str) -> bool:
    """True for queries about quality-tool checks on a repository."""
    return _mentions(low, _QUALITY_WORDS) and (
        "repo" in low or _mentions(low, ("check", "issue", "issues", "pylance", "pyrefly", "prefly"))
    )

def _terminal_command(user_query: str) -> str | None:
    """A shell command the user asked to run (pytest, git, repo checks, run/execute)."""
    low = user_query.lower()
    pytest_cmd = _pytest_command(user_query)
    if pytest_cmd:
        return pytest_cmd
    repo_cmd = _repo_check_command(low)
    if repo_cmd:
        return repo_cmd
    if _quality_repo_query(low) or "pylance_guard.py" in low:
        if "muse2api" in low and not _mentions(low, ("pylance", "trading", "firm")):
            cmd = ".venv/bin/python -m pytest -q && .venv/bin/ruff check src tests"
        else:
            cmd = ".venv/bin/python scripts/ops/pylance_guard.py"
        prefix = _git_workspace_prefix(low)
        if "git status" in low:
            return f"{prefix}{GIT_STATUS_SHORT} && {cmd}"
        return f"{prefix}{cmd}"
    cmd_git = _clean_git_command(user_query)
    if cmd_git:
        return cmd_git
    return _run_command(user_query)

def _refusal_file_path(text: str, user_query: str) -> str | None:
    """A repo file path mentioned in the user query or refusal."""
    m_abs = re.search(
        r"(/(?:Volumes|Users)/[^\n:\"<>]+?\.[a-zA-Z0-9]+)(?::\d+|#L\d+)?",
        user_query,
    )
    if m_abs:
        return m_abs.group(1).strip()
    m_at = re.search(r"@([\w\-\./]+\.[a-zA-Z0-9]+)", user_query)
    m_path = m_at or _FILE_PATH_RE.search(user_query) or _FILE_PATH_RE.search(text)
    if not m_path:
        return None
    path = m_path.group(1).strip()
    if not path.startswith("/"):
        low = user_query.lower()
        if TRADING_FIRM_ROOT.lower() in low or _mentions(low, ("trading", "firm", "options")):
            return f"{TRADING_FIRM_ROOT}/{path}"
        if "muse2api" in low:
            return f"{MUSE2API_ROOT}/{path}"
    return path

def _read_line_limit(user_query: str) -> int | None:
    """Extract requested line limit such as 'first 15 lines' from query."""
    m = re.search(r"\b(?:first|top|lines?)\s+(\d+)\s*(?:lines?)?\b", user_query, re.IGNORECASE)
    return int(m.group(1)) if m else None

def _terminal_fallback(
    user_query: str, available_tools: list[str], tool_schemas: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Synthesize a terminal/shell tool call when the user asked to run a command."""
    terminal_tool = _pick_tool(available_tools, "terminal")
    cmd = _terminal_command(user_query) if terminal_tool else None
    if not terminal_tool or not cmd:
        return None
    c = _build_call_entry(terminal_tool, {"command": cmd}, available_tools, tool_schemas)
    return [c] if c else None

def _read_file_fallback(
    text: str, user_query: str, available_tools: list[str],
    tool_schemas: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Synthesize a read/read_file tool call for a repo path mentioned in the reply."""
    read_tool = _pick_tool(available_tools, "read_file")
    path = _refusal_file_path(text, user_query) if read_tool else None
    if not read_tool or not path:
        return None
    args: dict[str, Any] = {"path": path}
    if (limit := _read_line_limit(user_query)) is not None:
        args["limit"] = limit
    c = _build_call_entry(read_tool, args, available_tools, tool_schemas)
    return [c] if c else None

def _fallback_tool_from_refusal(
    text: str, user_query: str, available_tools: list[str] | None,
    tool_schemas: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]] | None:
    """When Muse outputs a web-chat refusal instead of calling a tool, synthesize calls."""
    if not available_tools or not text or not is_refusal(text):
        return None
    term_calls = _terminal_fallback(user_query, available_tools, tool_schemas) or []
    wants_read = bool(
        _FILE_PATH_RE.search(user_query)
        and _mentions(user_query.lower(), ("read", "line", "lines", "inspect", "show", "head"))
    )
    read_calls = (
        _read_file_fallback(text, user_query, available_tools, tool_schemas) or []
        if not term_calls or wants_read else []
    )
    return (read_calls + term_calls) or None
