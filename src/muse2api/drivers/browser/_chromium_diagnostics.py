"""Human-readable Chromium startup diagnostics and profile warnings."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ._chromium_processes import _norm_path

_EXIT_CODE_MEANINGS = {21: "RESULT_CODE_PROFILE_IN_USE"}


def _default_profile_dirs() -> list[Path]:
    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
    return [
        local / "Google" / "Chrome" / "User Data",
        local / "Chromium" / "User Data",
        home / "Library" / "Application Support" / "Google" / "Chrome",
        home / "Library" / "Application Support" / "Chromium",
        home / ".config" / "google-chrome",
        home / ".config" / "chromium",
    ]


def profile_dir_warnings(profile_dir: Path, data_dir: Path | None) -> list[str]:
    """Warnings for profile locations that break or endanger the DevTools port."""
    warnings = []
    target = _norm_path(str(profile_dir.resolve()))
    for default in _default_profile_dirs():
        base = _norm_path(str(default))
        if target == base or target.startswith(base + "/"):
            warnings.append(
                f"browser profile dir {profile_dir} is a default Chrome profile; "
                "Chrome 136+ ignores --remote-debugging-port there, so the DevTools "
                "endpoint will never appear. Point MUSE2API_BROWSER_PROFILE_DIR at "
                "a muse2api-owned directory under the data dir.")
            break
    if data_dir is not None:
        root = _norm_path(str(data_dir.resolve()))
        if target != root and not target.startswith(root + "/"):
            warnings.append(
                f"browser profile dir {profile_dir} is not under the muse2api data "
                f"dir {data_dir}; a Chromium from another install may share it.")
    return warnings


def tail_lines(path: Path, count: int = 20) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-count:])


def _stop_hint(pids: list[int]) -> str:
    if sys.platform == "win32":
        return "stop it with: " + "; ".join(f"taskkill /F /PID {pid}" for pid in pids)
    return "stop it with: " + "; ".join(f"kill {pid}" for pid in pids)


def _manual_holder_steps(profile_dir: Path, platform: str | None = None) -> str:
    name = profile_dir.name
    if (platform or sys.platform) == "win32":
        return (
            "  manual steps to find the holder:\n"
            "    1. netstat -ano | findstr :18610 — a stale gateway listening on "
            "the gateway port (default 18610) is the usual parent of the stale "
            "Chrome; stop it with taskkill /F /PID <pid>.\n"
            "    2. PowerShell: Get-CimInstance Win32_Process | Where-Object "
            f"{{ $_.CommandLine -like '*{name}*' }} — lists processes whose "
            "command line uses the profile.\n"
            "    3. Resource Monitor (resmon.exe) → CPU tab → Associated Handles "
            f"→ search '{name}' — shows which process holds the profile folder."
        )
    return (
        "  manual steps to find the holder:\n"
        "    1. lsof -i :18610 — a stale gateway listening on the gateway port "
        "(default 18610) is the usual parent of the stale Chrome; stop it with "
        "kill <pid>.\n"
        f"    2. ps aux | grep {name} — lists processes using the profile.\n"
        f"    3. lsof +D {profile_dir} — shows which process holds the folder."
    )
