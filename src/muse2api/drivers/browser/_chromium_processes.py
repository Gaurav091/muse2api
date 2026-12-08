"""Chromium process enumeration and profile-holder detection."""

from __future__ import annotations

import contextlib
import os
import re
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    command_line: str


_USER_DATA_DIR_RE = re.compile(r"--user-data-dir=(?:\"([^\"]+)\"|(\S+))")


def _norm_path(raw: str) -> str:
    text = raw.strip().strip('"').replace("\\", "/").rstrip("/")
    if "\\" in raw or (len(text) > 1 and text[1] == ":"):
        text = text.casefold()  # Windows-style path: case-insensitive
    return text


def _norm_variants(raw: str) -> set[str]:
    variants = {_norm_path(raw)}
    path = Path(raw.strip().strip('"')).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    resolved = _norm_path(str(path))
    variants.add(resolved)
    # A holder must never be missed over case alone (worst case on a truly
    # case-sensitive filesystem: a false positive with a clear message).
    variants.add(resolved.casefold())
    return variants


def is_chrome_process(proc: ProcessInfo) -> bool:
    cmdline = proc.command_line.lower()
    tokens = cmdline.split()
    exe = tokens[0].strip('"').replace("\\", "/").rsplit("/", 1)[-1] if tokens else ""
    return (exe in ("chrome", "chromium", "chrome.exe", "chromium.exe",
                    "google-chrome", "google-chrome-stable")
            or "chrome.exe" in cmdline or "chromium.exe" in cmdline)


def profile_possible_holders(profile_dir: Path,
                             processes: list[ProcessInfo]) -> list[ProcessInfo]:
    """Chrome processes that are not exact owners but whose command line
    mentions the profile directory name — possible holders, worth naming
    when Chrome later reports the profile as in use."""
    name = profile_dir.name.casefold()
    if not name:
        return []
    owners = {p.pid for p in profile_owners(profile_dir, processes)}
    return [p for p in processes
            if p.pid not in owners and is_chrome_process(p)
            and name in p.command_line.replace("\\", "/").casefold()]


def profile_owners(profile_dir: Path, processes: list[ProcessInfo]) -> list[ProcessInfo]:
    """Running processes whose command line points Chromium at ``profile_dir``."""
    targets = _norm_variants(str(profile_dir))
    owners = []
    for proc in processes:
        if proc.pid == os.getpid():
            continue
        match = _USER_DATA_DIR_RE.search(proc.command_line)
        if match and _norm_variants(match.group(1) or match.group(2)) & targets:
            owners.append(proc)
    return owners


def parse_process_lines(lines: list[str]) -> list[ProcessInfo]:
    """Parse '<pid>\\t<command line>' lines (the Windows enumeration format)."""
    out = []
    for line in lines:
        pid_text, sep, cmdline = line.partition("\t")
        if not sep or not cmdline.strip():
            continue
        with contextlib.suppress(ValueError):
            out.append(ProcessInfo(int(pid_text.strip()), cmdline.strip()))
    return out


@dataclass
class ProcessScan:
    """Outcome of a process enumeration: the processes found, and — kept
    separate — the error when the scan itself failed or was inconclusive,
    so 'no holder found' is never confused with 'could not look'."""

    processes: list[ProcessInfo]
    error: str | None = None

    @property
    def chrome_count(self) -> int:
        return sum(1 for p in self.processes if is_chrome_process(p))


def _run_scan_command(argv: list[str], timeout: float = 15) -> tuple[str, str | None]:
    """Run an enumeration command; (stdout, error) — error is None on success."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", f"{argv[0]} process scan timed out after {timeout:g}s"
    except OSError as exc:
        return "", f"{argv[0]} process scan could not run: {exc}"
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()
        detail = tail[-1] if tail else f"exit code {done.returncode}"
        return "", f"{argv[0]} process scan failed: {detail}"
    return done.stdout, None


def scan_processes(platform: str | None = None) -> ProcessScan:
    """Snapshot running processes, reporting scan failure instead of hiding it."""
    platform = platform or sys.platform
    if platform == "win32":
        script = ("Get-CimInstance Win32_Process | "
                  "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
        stdout, error = _run_scan_command(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script])
        return ProcessScan(parse_process_lines(stdout.splitlines()), error)
    if platform == "darwin":
        stdout, error = _run_scan_command(["ps", "-axo", "pid=,command="])
        out = []
        for line in stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                out.append(ProcessInfo(int(parts[0]), parts[1]))
        return ProcessScan(out, error)
    try:
        entries = list(Path("/proc").iterdir())
    except OSError as exc:
        return ProcessScan([], f"/proc process scan could not run: {exc}")
    out = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        with contextlib.suppress(OSError):
            raw = (entry / "cmdline").read_bytes()
            if raw:
                text = raw.replace(b"\0", b" ").decode("utf-8", "replace")
                out.append(ProcessInfo(int(entry.name), text))
    return ProcessScan(out)


def list_processes() -> list[ProcessInfo]:
    return scan_processes().processes


def devtools_active_port(profile_dir: Path) -> int | None:
    """Port named by the profile's DevToolsActivePort file, if it has one."""
    try:
        first = (profile_dir / "DevToolsActivePort").read_text(
            encoding="utf-8").splitlines()[0]
        return int(first.strip())
    except (OSError, ValueError, IndexError):
        return None


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.socket() as sock:
            sock.bind((host, port))
    except OSError:
        return True
    return False
