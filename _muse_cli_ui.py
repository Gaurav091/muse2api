"""Terminal UI helpers, prompt session, and ANSI palette for muse_cli."""

import os
import shutil
from pathlib import Path
from typing import Any

from openai import OpenAI

Console: Any = None
Live: Any = None
Panel: Any = None
Markdown: Any = None
Table: Any = None
console: Any = None
HAVE_RICH = False
try:
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table

    HAVE_RICH = True
    console = Console()
except ImportError:
    pass

PromptSession: Any = None
ANSI: Any = None
InMemoryHistory: Any = None
FileHistory: Any = None
KeyBindings: Any = None
HAVE_PROMPT_TOOLKIT = False
try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import ANSI
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings

    HAVE_PROMPT_TOOLKIT = True
except ImportError:
    pass


__all__ = [
    "ADMIN_KEY", "ANSI", "API_KEY", "BASE_URL", "BOLD", "C_BLUE", "C_CYAN",
    "C_GRAY", "C_GREEN", "C_PURPLE", "C_RED", "C_WHITE", "C_YELLOW", "Console",
    "DEFAULT_MODEL", "FileHistory", "GATEWAY_BASE", "HAVE_PROMPT_TOOLKIT",
    "HAVE_RICH", "InMemoryHistory", "KeyBindings", "Live", "Markdown", "Panel",
    "PromptSession", "RST", "SESSION_USER_ID", "STATUS_CMD", "Table",
    "_create_prompt_session", "_emit_status_line", "_term_width", "client",
    "console", "print_user_box",
]

SESSION_USER_ID = os.environ.get("MUSE_SESSION_ID") or f"muse_cli_{os.getpid()}"
STATUS_CMD = "/status"


BASE_URL = os.environ.get("MUSE2API_BASE_URL", "http://127.0.0.1:18610/v1")
GATEWAY_BASE = BASE_URL.rstrip("/v1").rstrip("/")
API_KEY = os.environ.get("MUSE2API_API_KEY", "sk-muse2api-local-secret")
ADMIN_KEY = os.environ.get("MUSE2API_ADMIN_KEY", "sk-muse2api-admin-secret")
DEFAULT_MODEL = os.environ.get("MUSE2API_DEFAULT_MODEL", "muse-spark-1.3")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# ANSI Styling Palette (Fallback when Rich is not available)
RST = "\033[0m"
BOLD = "\033[1m"
C_CYAN = "\033[38;5;51m"
C_BLUE = "\033[38;5;39m"
C_GREEN = "\033[38;5;48m"
C_YELLOW = "\033[38;5;220m"
C_PURPLE = "\033[38;5;141m"
C_RED = "\033[38;5;203m"
C_GRAY = "\033[38;5;244m"
C_WHITE = "\033[38;5;255m"


_NEWLINE_KEYS: tuple[tuple[str, ...], ...] = (
    ("c-j",),
    ("escape", "enter"),
    ("escape", "c-j"),
    ("escape", "[", "1", "3", ";", "2", "u"),
    ("escape", "[", "2", "7", ";", "2", ";", "1", "3", "~"),
    ("escape", "O", "M"),
)


def _create_prompt_session() -> Any:
    """Create a prompt_toolkit PromptSession with bracketed paste and multi-line support."""
    if not HAVE_PROMPT_TOOLKIT:
        return None
    kb = KeyBindings()

    @kb.add("enter")
    def _handle_enter(event: Any) -> None:
        buf = event.current_buffer
        if buf.document.text_before_cursor.endswith("\\"):
            buf.delete_before_cursor(count=1)
            buf.newline()
        else:
            buf.validate_and_handle()

    def _insert_newline(event: Any) -> None:
        event.current_buffer.newline()

    for seq in _NEWLINE_KEYS:
        kb.add(*seq)(_insert_newline)

    hist_file = os.path.expanduser("~/.muse_history")
    try:
        history_backend = FileHistory(hist_file)
    except Exception:
        history_backend = InMemoryHistory()
    return PromptSession(history=history_backend, key_bindings=kb, multiline=True)

def _term_width() -> int:
    return min(shutil.get_terminal_size((80, 24)).columns, 100)


def print_user_box(prompt: str, paths: list[Path] | None = None) -> None:
    """Print structured container for the user's prompt."""
    if HAVE_RICH and console:
        console.print()
        console.print(Panel(prompt, title="[bold cyan]❯ QUESTION[/bold cyan]", border_style="cyan"))
        if paths:
            for p in paths:
                console.print(f"  [bold yellow]↳ ⚡ [Local Workspace Context: {p}][/bold yellow]")
        console.print()
    else:
        w = _term_width()
        div = "─" * max(10, w - 18)
        print(f"\n{BOLD}{C_CYAN}┌── ❯ QUESTION {div}{RST}")
        for line in prompt.splitlines():
            print(f"{BOLD}{C_CYAN}│{RST} {C_WHITE}{BOLD}{line}{RST}")
        print(f"{BOLD}{C_CYAN}└──{div}──{RST}")
        if paths:
            for p in paths:
                print(f"  {C_YELLOW}↳ ⚡ [Local Workspace Context: {p}]{RST}")


def _emit_status_line(message: str, *, ok: bool | None = None) -> None:
    """Print a status line via Rich (when available) or plain text."""
    if HAVE_RICH and console:
        if ok is True:
            console.print(f"[bold green]{message}[/bold green]\n")
        elif ok is False:
            console.print(f"[bold red]{message}[/bold red]\n")
        else:
            console.print(f"[bold yellow]{message}[/bold yellow]")
    else:
        print(message)

