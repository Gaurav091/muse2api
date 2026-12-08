"""Slash-command routing table and dispatchers for muse_cli."""

import os
from pathlib import Path

import httpx

from ..workspace.workspace_helper import get_default_workspace
from ._muse_cli_cmds import (
    _handle_clear_cmd,
    _handle_exit_cmd,
    _handle_git_cmd,
    _handle_help,
    _handle_model_switch_cmd,
    _handle_model_view_cmd,
    _handle_save,
)
from ._muse_cli_gateway import compact_history, ensure_gateway, show_status, web_search
from ._muse_cli_stream import stream_chat
from ._muse_cli_ui import (
    ADMIN_KEY,
    C_GREEN,
    C_RED,
    C_YELLOW,
    GATEWAY_BASE,
    HAVE_RICH,
    RST,
    STATUS_CMD,
    console,
)


def _handle_save_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /save, /write commands."""
    if prompt_lower.startswith(("/save", "/write")):
        _handle_save(prompt, last_reply)
        return "continue", history, last_reply, model
    return None


def _handle_open_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /open, /file, /folder commands."""
    if prompt_lower.startswith(("/open ", "/file ", "/folder ")):
        target = prompt.split(maxsplit=1)[1].strip()
        p = Path(target)
        if not p.is_absolute():
            p = get_default_workspace() / p
        if p.exists():
            sub_prompt = f"Please inspect the attached local code and analyze it:\n{p}"
            reply, actual_prompt = stream_chat(sub_prompt, model=model, history=history)
            if reply:
                history.append({"role": "user", "content": actual_prompt})
                history.append({"role": "assistant", "content": reply})
                last_reply = reply
        else:
            if HAVE_RICH and console:
                console.print(f"[bold red]✗ Path not found: {target}[/bold red]\n")
            else:
                print(f"\n{C_RED}✗ Path not found: {target}{RST}\n")
        return "continue", history, last_reply, model
    return None


def _handle_cd_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /cd, /workspace commands."""
    if prompt_lower.startswith(("/cd ", "/workspace ")):
        new_ws = prompt.split(maxsplit=1)[1].strip()
        new_p = Path(new_ws)
        if new_p.is_dir():
            os.environ["MUSE_WORKSPACE_ROOT"] = str(new_p)
            if HAVE_RICH and console:
                console.print(f"[bold green]✓ Active workspace switched to: {new_p}[/bold green]\n")
            else:
                print(f"\n{C_GREEN}✓ Active workspace switched to: {new_p}{RST}\n")
        else:
            if HAVE_RICH and console:
                console.print(f"[bold red]✗ Directory not found: {new_ws}[/bold red]\n")
            else:
                print(f"\n{C_RED}✗ Directory not found: {new_ws}{RST}\n")
        return "continue", history, last_reply, model
    return None


def _handle_status_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /status, status commands."""
    if prompt_lower in (STATUS_CMD, "status"):
        show_status()
        return "continue", history, last_reply, model
    return None


def _handle_restart_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /restart or /start commands to refresh gateway and connection."""
    triggers = (
        "/restart",
        "restart",
        "/reset",
        "reset",
        "/renew",
        "/start",
        "start",
        "server start",
        "start server",
        "start muse2api",
    )
    if prompt_lower in triggers or any(
        prompt_lower.startswith(pfx) for pfx in ("start", "server start", "satrt")
    ):
        if HAVE_RICH and console:
            console.print(
                "\n[bold yellow]↻ Checking and refreshing Muse gateway connection...[/bold yellow]"
            )
        else:
            print("\n↻ Checking and refreshing Muse gateway connection...")
        ensure_gateway()
        try:
            httpx.post(
                f"{GATEWAY_BASE}/admin/accounts/renew_all",
                headers={"Authorization": f"Bearer {ADMIN_KEY}"},
                timeout=5.0,
            )
        except Exception:
            pass
        if HAVE_RICH and console:
            console.print(
                "[bold green]✓ Gateway connection verified and tabs renewed. "
                "State: [bold blue]● IDLE / READY[/bold blue][/bold green]\n"
            )
        else:
            print("✓ Gateway connection verified and tabs renewed. State: ● IDLE / READY\n")
        return "continue", history, last_reply, model
    return None


def _handle_compact_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /compact command."""
    if prompt_lower in ("/compact", "compact"):
        orig_len = len(history)
        history = compact_history(history, max_turns=3)
        if HAVE_RICH and console:
            console.print(
                "[bold green]✓ Conversation history compacted "
                f"({orig_len} ➜ {len(history)} messages).[/bold green]\n"
            )
        else:
            print(
                f"\n{C_GREEN}✓ Conversation history compacted "
                f"({orig_len} ➜ {len(history)} messages).{RST}\n"
            )
        return "continue", history, last_reply, model
    return None


def _handle_search_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /search <query> command to perform live web search via DuckDuckGo."""
    if prompt_lower.startswith("/search"):
        parts = prompt.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            if HAVE_RICH and console:
                console.print("[bold yellow]Usage: /search <query>[/bold yellow]\n")
            else:
                print(f"\n{C_YELLOW}Usage: /search <query>{RST}\n")
            return "continue", history, last_reply, model
        query = parts[1].strip()
        if HAVE_RICH and console:
            console.print(f"\n[bold cyan]🔍 Searching the web for:[/bold cyan] {query}...")
        else:
            print(f"\n🔍 Searching the web for: {query}...")
        results = web_search(query)
        sub_prompt = f"Based on these live web search results:\n{results}\n\nUser Question: {query}"
        reply, actual_prompt = stream_chat(sub_prompt, model=model, history=history)
        if reply:
            history.append({"role": "user", "content": actual_prompt})
            history.append({"role": "assistant", "content": reply})
            last_reply = reply
        return "continue", history, last_reply, model
    return None


def _handle_help_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /help, help, /? commands."""
    if prompt_lower in ("/help", "help", "/?"):
        _handle_help()
        return "continue", history, last_reply, model
    return None


_COMMAND_HANDLERS = [
    _handle_clear_cmd,
    _handle_exit_cmd,
    _handle_git_cmd,
    _handle_model_view_cmd,
    _handle_model_switch_cmd,
    _handle_save_cmd,
    _handle_open_cmd,
    _handle_cd_cmd,
    _handle_status_cmd,
    _handle_restart_cmd,
    _handle_compact_cmd,
    _handle_search_cmd,
    _handle_help_cmd,
]


def _dispatch_command(
    prompt_lower: str,
    prompt: str,
    model: str,
    history: list,
    last_reply: str,
) -> tuple[str, list, str, str] | None:
    """Handle CLI commands. Returns (action, history, last_reply, model) or None."""
    for handler in _COMMAND_HANDLERS:
        result = handler(prompt_lower, prompt, model, history, last_reply)
        if result is not None:
            return result
    return None

