"""Chromium process management.

Process enumeration/profile-holder detection lives in
``_chromium_processes`` and human-readable diagnostics in
``_chromium_diagnostics``; both are re-exported here for existing callers.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import subprocess
from pathlib import Path
from typing import TextIO

import httpx

from ._chromium_diagnostics import (
    _EXIT_CODE_MEANINGS,
    _manual_holder_steps,
    _stop_hint,
    profile_dir_warnings,
    tail_lines,
)
from ._chromium_find import find_chromium
from ._chromium_processes import (
    ProcessInfo,
    ProcessScan,
    _norm_path,
    devtools_active_port,
    is_chrome_process,
    list_processes,
    parse_process_lines,
    port_in_use,
    profile_owners,
    profile_possible_holders,
    scan_processes,
)

log = logging.getLogger(__name__)

__all__ = [
    "ChromiumProcess",
    "ProcessInfo",
    "ProcessScan",
    "_manual_holder_steps",
    "_norm_path",
    "devtools_active_port",
    "find_chromium",
    "is_chrome_process",
    "list_processes",
    "parse_process_lines",
    "port_in_use",
    "profile_dir_warnings",
    "profile_owners",
    "profile_possible_holders",
    "scan_processes",
    "tail_lines",
]


class ChromiumProcess:
    def __init__(self, executable: str, port: int, profile_dir: Path, *,
                 headless: bool = True, proxy: str = "", data_dir: Path | None = None):
        self.executable = executable
        self.port = port
        self.profile_dir = profile_dir
        self.headless = headless
        self.proxy = proxy
        self.data_dir = data_dir
        self.output_log = profile_dir.parent / "chromium-output.log"
        self.proc: asyncio.subprocess.Process | None = None
        self._log_handle: TextIO | None = None
        self._scan: ProcessScan | None = None
        self._possible: list[ProcessInfo] = []

    @property
    def http_base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def browser_ws_url(self) -> str | None:
        try:
            # Local DevTools port must not follow http_proxy/https_proxy.
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                r = await client.get(f"{self.http_base}/json/version")
                return r.json().get("webSocketDebuggerUrl")
        except (httpx.HTTPError, ValueError):
            return None

    def _chrome_args(self) -> list[str]:
        """Command-line arguments for the Chromium process."""
        args = [
            self.executable,
            f"--remote-debugging-port={self.port}",
            "--remote-allow-origins=*",
            f"--user-data-dir={self.profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
            "--autoplay-policy=no-user-gesture-required",
            "--window-size=1440,2200",
            "about:blank",
        ]
        if self.proxy:
            args.insert(1, f"--proxy-server={self.proxy}")
        if self.headless:
            args[1:1] = ["--headless=new", "--disable-gpu"]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            args.insert(1, "--no-sandbox")
        return args

    def _clear_profile_locks(self) -> None:
        for lock in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
            with contextlib.suppress(FileNotFoundError):
                (self.profile_dir / lock).unlink()

    def _preflight(self) -> None:
        """Fail fast, with the cause, when the profile or the debug port is taken."""
        owners = profile_owners(self.profile_dir, self._scan.processes if self._scan else [])
        if owners:
            pids = [p.pid for p in owners]
            active = devtools_active_port(self.profile_dir)
            detail = (f" (its DevToolsActivePort file names port {active})"
                      if active else "")
            message = (
                f"Chromium is already running with profile {self.profile_dir} "
                f"(PID {', '.join(map(str, pids))}){detail} but does not answer on "
                f"port {self.port} — a stale gateway/Chromium from a previous run "
                "holds the profile, so a new instance hands off to it and exits "
                f"without opening the debug port. {_stop_hint(pids)}, then start "
                "again.")
            raise RuntimeError(message)
        if port_in_use(self.port):
            message = (
                f"TCP port {self.port} is already in use by another process, so "
                "Chromium cannot open its DevTools endpoint there; free the port "
                "or set a different MUSE2API_CDP_PORT.")
            raise RuntimeError(message)

    async def _scan_holders(self) -> None:
        self._scan = await asyncio.to_thread(scan_processes)
        owners = profile_owners(self.profile_dir, self._scan.processes)
        self._possible = profile_possible_holders(self.profile_dir, self._scan.processes)
        if self._scan.error:
            log.warning("profile holder scan inconclusive: %s", self._scan.error)
        else:
            log.info("profile holder scan: %d processes, %d chrome.exe, "
                     "%d exact holder(s), %d possible",
                     len(self._scan.processes), self._scan.chrome_count,
                     len(owners), len(self._possible))
        if self._possible:
            log.warning("possible profile holders (command line mentions '%s'): "
                        "PID %s", self.profile_dir.name,
                        ", ".join(str(p.pid) for p in self._possible))

    async def start(self) -> str:
        """Start (or attach to an already running) Chromium; return the browser ws URL."""
        if url := await self.browser_ws_url():
            log.info("attached to existing Chromium on port %s", self.port)
            return url

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        for warning in profile_dir_warnings(self.profile_dir, self.data_dir):
            log.warning("%s", warning)
        await self._scan_holders()
        self._preflight()
        self._clear_profile_locks()

        args = self._chrome_args()
        log.info("launching Chromium: %s", subprocess.list2cmdline(args))
        self._log_handle = await asyncio.to_thread(
            self.output_log.open, "a", encoding="utf-8")
        self.proc = await asyncio.create_subprocess_exec(
            *args, stdout=self._log_handle, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        for _ in range(60):
            if url := await self.browser_ws_url():
                return url
            if self.proc.returncode is not None:
                break
            await asyncio.sleep(0.5)
        raise RuntimeError(self._failure_message(args))

    def _profile_in_use_section(self) -> str:
        lines = ["Chromium exited with code 21 (RESULT_CODE_PROFILE_IN_USE): "
                 "the profile is in use by another Chrome process."]
        if self._possible:
            lines.append("  possible holder PID(s): "
                         + ", ".join(str(p.pid) for p in self._possible))
            return "\n".join(lines) + "\n"
        scan = self._scan
        if scan is not None and scan.error:
            lines.append(
                "  no holder was identified — the pre-launch scan was "
                f"inconclusive ({scan.error}), so a holder may have been missed.")
        elif scan is not None:
            lines.append(
                "  no holder was identified — the pre-launch scan covered "
                f"{scan.chrome_count} chrome.exe process(es) and found none; "
                "the holder may have started after the scan or hold the profile "
                "without a matching command line.")
        else:
            lines.append("  no holder was identified — no pre-launch scan ran.")
        lines.append(_manual_holder_steps(self.profile_dir))
        return "\n".join(lines) + "\n"

    def _failure_message(self, args: list[str]) -> str:
        if self._log_handle:
            self._log_handle.flush()
        exit_code = self.proc.returncode if self.proc else None
        tail = tail_lines(self.output_log)
        if exit_code is None:
            code_text = "still running when the wait timed out"
        elif exit_code in _EXIT_CODE_MEANINGS:
            code_text = f"{exit_code} ({_EXIT_CODE_MEANINGS[exit_code]})"
        else:
            code_text = str(exit_code)
        head = self._profile_in_use_section() if exit_code == 21 else ""
        return (
            head
            + "Chromium did not expose a DevTools endpoint\n"
            f"  command: {subprocess.list2cmdline(args)}\n"
            f"  user-data-dir: {self.profile_dir}\n"
            f"  remote-debugging-port: {self.port}\n"
            f"  exit code: {code_text}\n"
            f"  chromium output (last lines of {self.output_log}):\n"
            f"{tail or '(no output captured)'}"
        )

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.proc.kill()
        self.proc = None
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None
