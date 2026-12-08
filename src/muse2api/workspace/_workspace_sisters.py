"""Sister-module resolution and git dirty-file context helpers."""

import subprocess
from pathlib import Path

from ._workspace_index import (
    EXT_PY,
    EXT_TOML,
    GAP_REVERSAL_TRIGGER,
    GIT_BIN,
    LIQUIDITY_SWEEP_STRATEGY,
    MIN_STATUS_LINE_LEN,
    PYPROJECT_FILE,
    STAT_ARG,
)


def _add_dirty_file(line: str, base: Path, found: list[Path]) -> bool:
    """Append one porcelain status line's file when it is a tracked code file."""
    if len(line) < MIN_STATUS_LINE_LEN:
        return False
    rel_f = line[3:].strip()
    if not rel_f.endswith((EXT_PY, EXT_TOML)):
        return False
    f_path = base / rel_f
    if f_path.is_file() and f_path not in found:
        found.append(f_path)
        return True
    return False


def _attach_dirty_files(text: str, base: Path, found: list[Path], max_count: int = 3) -> None:
    """Attach recently modified git files only when explicitly discussing patches or reviews."""
    t_lower = text.lower()
    patch_triggers = (
        "patch",
        "uncommitted",
        "dirty",
        "git diff",
        "git status",
        "review my changes",
        "review diff",
        "review modified",
    )
    if not any(k in t_lower for k in patch_triggers):
        return
    try:
        res = subprocess.run(
            [GIT_BIN, "status", "--porcelain"],
            cwd=base,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return

    if res.returncode == 0:
        count = 0
        for line in res.stdout.splitlines():
            if _add_dirty_file(line, base, found):
                count += 1
                if count >= max_count:
                    break


def _attach_project_manifest(base: Path, found: list[Path]) -> None:
    """Attach pyproject.toml from the repo root when present."""
    pyproj = base / PYPROJECT_FILE
    if pyproj.exists() and pyproj not in found:
        found.append(pyproj)


def get_git_context(base: Path, text: str) -> str:
    """Retrieve git context (log, diff, status) if git commands or history are mentioned."""
    t_lower = text.lower()
    git_triggers = (
        "commit",
        "commits",
        "git log",
        "git history",
        "git diff",
        "last 5 commits",
        "last five commits",
        "recent commits",
    )
    if not any(k in t_lower for k in git_triggers):
        return ""
    try:
        status_res = subprocess.run(
            [GIT_BIN, "status", "--short"],
            cwd=base,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        git_fmt = "--pretty=format:Commit: %h | Date: %ad | Subject: %s"
        log_res = subprocess.run(
            [GIT_BIN, "log", "-5", STAT_ARG, git_fmt],
            cwd=base,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        recent_diff = subprocess.run(
            [GIT_BIN, "show", STAT_ARG, "HEAD"],
            cwd=base,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return (
            f"\n[Local Git Context — 5 Most Recent Commits and Diff Stat]\n"
            f"Active Branch & Status:\n{status_res.stdout.strip() or 'Clean working tree'}\n\n"
            f"Recent Commits:\n{log_res.stdout.strip()}\n\n"
            f"Latest Commit Diff Stat:\n{recent_diff.stdout[:3000].strip()}\n"
        )
    except (subprocess.SubprocessError, OSError) as e:
        return f"\n[Git Context Fetch Error: {e}]\n"




def _resolve_sister_imports(text: str, base: Path, found: list[Path]) -> None:
    """If inspecting a python file, resolve imported sister modules in the same package."""
    _attach_sister_modules(text, base, found)
    _attach_sweep_modules(text, base, found)
    _attach_dirty_files(text, base, found)
    _attach_project_manifest(base, found)


def _has_gap_triggers(text: str) -> bool:
    """Check if text mentions gap reversal or aging gap strategies."""
    t_lower = text.lower()
    return any(k in t_lower for k in (GAP_REVERSAL_TRIGGER, "aging_gap", "aging_detector"))


def _get_gap_sisters() -> tuple[str, ...]:
    """Get the list of sister module names for gap strategies."""
    return (
        "config.py",
        "gap_quality_filters.py",
        "models.py",
        "__init__.py",
        "aging_detector.py",
        "aging_execution.py",
        "aging_runner.py",
        "dynamic_ledger.py",
        "runner.py",
        "gap_entry_confirmation.py",
    )


def _attach_gap_sisters(pkg_dir: Path, sisters: tuple[str, ...], found: list[Path]) -> None:
    """Attach gap sister files if present and not already listed."""
    for s_name in sisters:
        s_path = pkg_dir / s_name
        if s_path.exists() and s_path not in found:
            found.append(s_path)


def _attach_sister_modules(text: str, base: Path, found: list[Path]) -> None:
    """Attach sibling modules next to any inspected Python file only when relevant."""
    _ = base
    if not _has_gap_triggers(text):
        return
    gap_sisters = _get_gap_sisters()
    for f in found:
        if GAP_REVERSAL_TRIGGER in str(f):
            pkg_dir = f if f.is_dir() else f.parent
            _attach_gap_sisters(pkg_dir, gap_sisters, found)
            break


def _has_sweep_triggers(text: str) -> bool:
    """Check if text mentions liquidity sweep or related strategies."""
    t_lower = text.lower()
    sweep_triggers = (
        "liquidity_sweep",
        "sw_sl",
        "sweep",
        "eqh_eql",
        "pdh_pdl",
        "naturalgas",
        "crudeoil",
        "silverm",
        "ultra_accuracy_95",
        "re-entry",
        "sl floor",
        "sl_hit",
        "sl hit",
        "reclaim",
    )
    return any(k in t_lower for k in sweep_triggers)


def _get_sweep_core() -> tuple[str, ...]:
    """Get the core sweep module names."""
    return (
        "option_sweep_detector.py",
        "option_sweep_scanner.py",
        "config.py",
        "commodity_params.py",
        "runner.py",
        "_runner_dispatch_impl.py",
        "models.py",
    )


def _attach_sweep_modules(text: str, base: Path, found: list[Path]) -> None:
    """Attach liquidity sweep strategy modules when triggered."""
    if not _has_sweep_triggers(text):
        return
    sweep_dir = base / LIQUIDITY_SWEEP_STRATEGY
    if sweep_dir.is_dir():
        if sweep_dir not in found:
            found.append(sweep_dir)
        for s_name in _get_sweep_core():
            s_path = sweep_dir / s_name
            if s_path.exists() and s_path not in found:
                found.append(s_path)

