"""Interactive slash-command implementations for muse_cli."""

import subprocess

from ..workspace.workspace_helper import (
    extract_code_block,
    get_default_workspace,
    save_code_to_file,
)
from ._muse_cli_gateway import display_models
from ._muse_cli_ui import (
    BOLD,
    C_BLUE,
    C_CYAN,
    C_GRAY,
    C_GREEN,
    C_RED,
    C_WHITE,
    C_YELLOW,
    DEFAULT_MODEL,
    HAVE_RICH,
    RST,
    STATUS_CMD,
    Panel,
    Table,
    console,
)


def _git_args(prompt: str) -> list[str]:
    """Command arguments: everything after ``git``, defaulting to ``status``."""
    cmd_args = prompt.strip().split()
    return cmd_args[1:] if len(cmd_args) > 1 else ["status"]


def _print_git_rich(args: list[str], output: str, returncode: int) -> None:
    console.print(
        Panel(
            output.strip(),
            title=(
                "[bold blue]⚡ Git: git "
                f"{' '.join(args)} (Exit: {returncode})[/bold blue]"
            ),
            border_style="blue",
        )
    )


def _print_git_plain(args: list[str], output: str, returncode: int) -> None:
    print(f"\n{BOLD}{C_BLUE}┌── ⚡ GIT EXECUTION: git {' '.join(args)} ──{RST}")
    for line in output.splitlines():
        print(f"{C_WHITE}{line}{RST}")
    print(f"{BOLD}{C_BLUE}└── [Exit code: {returncode}]{RST}\n")


def _handle_git(prompt: str) -> None:
    """Execute git commands in the active workspace and format output."""
    ws = get_default_workspace()
    args = _git_args(prompt)

    try:
        res = subprocess.run(
            ["git", *args],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        output = res.stdout or res.stderr or "No output."
        if HAVE_RICH and console:
            _print_git_rich(args, output, res.returncode)
        else:
            _print_git_plain(args, output, res.returncode)
    except Exception as e:
        if HAVE_RICH and console:
            console.print(f"[bold red]Error running git: {e}[/bold red]")
        else:
            print(f"{C_RED}Error running git: {e}{RST}\n")


def _handle_clear() -> tuple[list, str]:
    """Clear conversation history; return new history and empty last_reply."""
    ws = get_default_workspace()
    if HAVE_RICH and console:
        console.print(f"[bold green]✓ Local Workspace Access Active:[/bold green] {ws}")
        console.print("[bold yellow]✓ Conversation history cleared.[/bold yellow]\n")
    else:
        print(f"\n{C_GREEN}✓ Local Workspace Access Active:{RST} {ws}")
        print(f"{C_YELLOW}✓ Conversation history cleared.{RST}\n")
    return [], ""


def _handle_model_switch(prompt: str) -> str:
    """Switch active model from /model <id> command; return new model."""
    parts = prompt.split(maxsplit=1)
    if len(parts) > 1 and parts[1].strip():
        new_m = parts[1].strip()
        if HAVE_RICH and console:
            console.print(
                "[bold green]✓ Active model switched to: [bold cyan]"
                f"{new_m}[/bold cyan][/bold green]\n"
            )
        else:
            print(f"\n{C_GREEN}✓ Active model switched to: {BOLD}{new_m}{RST}\n")
        return new_m
    return DEFAULT_MODEL


def _handle_help() -> None:
    """Display styled command help."""
    commands = [
        ("/git <command>", "Run git operations directly (e.g. /git status, /git diff)"),
        ("/open <path>", "Open and attach local file or folder to conversation context"),
        ("/save <path>", "Save code block from last reply directly to file"),
        ("/search <query>", "Search the web via DuckDuckGo and feed live context to Muse"),
        ("/compact", "Compact long conversation history to conserve context window"),
        ("/model <id>", "View available models or switch active model"),
        ("/cd <dir>", "Switch active workspace root directory"),
        ("/restart", "Refresh gateway browser connection and renew tabs"),
        (STATUS_CMD, "Check gateway health and token quota"),
        ("clear", "Reset conversation context"),
        ("exit", "Exit session"),
    ]
    if HAVE_RICH and console:
        table = Table(title="Muse Interactive Commands", border_style="cyan")
        table.add_column("Command", style="bold cyan")
        table.add_column("Action", style="white")
        for cmd, desc in commands:
            table.add_row(cmd, desc)
        console.print(table)
    else:
        print(f"\n{BOLD}{C_WHITE}Muse Interactive Commands:{RST}")
        for cmd, desc in commands:
            print(f"  {BOLD}{C_CYAN}{cmd:<18}{RST} {C_GRAY}➜{RST} {desc}")
        print()


def _print_save_result(ok: bool, msg: str) -> None:
    """Print save result message depending on output mode."""
    if console is not None:
        if ok:
            console.print(f"[bold green]✓ {msg}[/bold green]\n")
        else:
            console.print(f"[bold red]✗ {msg}[/bold red]\n")
    else:
        if ok:
            print(f"\n{C_GREEN}✓ {msg}{RST}\n")
        else:
            print(f"\n{C_RED}✗ {msg}{RST}\n")


def _print_no_code_block() -> None:
    """Print 'no code block found' message."""
    if console is not None:
        console.print("[bold red]✗ No code block found in last reply to save.[/bold red]\n")
    else:
        print(f"\n{C_RED}✗ No code block found in last reply to save.{RST}\n")


def _handle_save(prompt: str, last_reply: str) -> None:
    """Save code block from last reply to specified or default path."""
    code = extract_code_block(last_reply)
    if not code:
        _print_no_code_block()
        return
    parts = prompt.split(maxsplit=1)
    target = parts[1].strip() if len(parts) > 1 else "output.py"
    _, msg = save_code_to_file(target, code)
    _print_save_result(bool(msg), msg)

def _handle_clear_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /clear, clear, /new, new commands."""
    if prompt_lower in ("/clear", "clear", "/new", "new"):
        clear_hist, clear_reply = _handle_clear()
        return "continue", clear_hist, clear_reply, model
    return None


def _handle_exit_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle exit, quit, :q commands."""
    if prompt_lower in ("exit", "quit", ":q"):
        if HAVE_RICH and console:
            console.print("[bold cyan]Goodbye! Happy coding with Muse.[/bold cyan]\n")
        else:
            print(f"\n{BOLD}{C_CYAN}Goodbye! Happy coding with Muse.{RST}\n")
        return "break", history, last_reply, model
    return None


def _handle_git_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /git, git commands."""
    if prompt_lower.startswith(("/git", "git")):
        _handle_git(prompt)
        return "continue", history, last_reply, model
    return None


def _handle_model_view_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /model, /models, model, models, /m commands."""
    if prompt_lower in ("/model", "/models", "model", "models", "/m"):
        display_models(current_model=model)
        return "continue", history, last_reply, model
    return None


def _handle_model_switch_cmd(prompt_lower, prompt, model, history, last_reply):
    """Handle /model <id>, /m <id> commands."""
    if prompt_lower.startswith(("/model ", "/m ")):
        new_model = _handle_model_switch(prompt)
        return "continue", history, last_reply, new_model
    return None
