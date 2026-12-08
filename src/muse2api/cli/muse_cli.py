#!/usr/bin/env python3
"""Interactive and command-line CLI for muse.ai (via muse2api gateway)."""

import sys

from ..workspace.workspace_helper import get_default_workspace
from ._muse_cli_dispatch import _dispatch_command
from ._muse_cli_gateway import display_models, ensure_gateway, get_git_info, show_status
from ._muse_cli_stream import stream_chat
from ._muse_cli_ui import (
    ANSI,
    BOLD,
    C_BLUE,
    C_CYAN,
    C_GRAY,
    C_GREEN,
    C_PURPLE,
    C_WHITE,
    C_YELLOW,
    DEFAULT_MODEL,
    HAVE_RICH,
    RST,
    STATUS_CMD,
    Panel,
    _create_prompt_session,
    _term_width,
    console,
)


def _print_start_banner(ws, remote: str, branch: str, model: str) -> None:
    """Print the session start banner (Rich panel or plain ANSI)."""
    if HAVE_RICH and console:
        info_panel = (
            "[bold cyan]Model:[/bold cyan] "
            f"{model}  │  [bold green]Tokens:[/bold green] 4B Free Web Tier\n"
            f"[bold cyan]Workspace:[/bold cyan] {ws}\n"
            f"[bold cyan]GitHub:[/bold cyan]    {remote} [magenta]({branch})[/magenta]\n"
            "[bold yellow]Commands:[/bold yellow] /git <cmd>, /open <file>, "
            "/save <file>, /search <query>, /compact, /help\n"
            "[dim cyan]Editor Tip: Enter sends │ Shift+Return (or Option+Return "
            "/ line ending with \\) for new line[/dim cyan]"
        )
        console.print(
            Panel(
                info_panel,
                title=(
                    "[bold blue]Muse.ai Terminal Workspace Bridge "
                    "[green]● ACTIVE[/green][/bold blue]"
                ),
                border_style="blue",
            )
        )
        return
    w = _term_width()
    print(f"\n{BOLD}{C_BLUE}" + "═" * w + f"{RST}")
    print(f"  {BOLD}{C_WHITE}Muse.ai Terminal Workspace Bridge{RST} {C_GREEN}● ACTIVE{RST}")
    print(
        f"  {C_GRAY}Model:{RST} {BOLD}{C_CYAN}{model}{RST}  │  "
        f"{C_GRAY}Tokens:{RST} {BOLD}{C_GREEN}4B Free Tier{RST}"
    )
    print(f"  {C_GRAY}Workspace:{RST} {C_WHITE}{ws}{RST}")
    print(f"  {C_GRAY}GitHub:{RST}    {C_YELLOW}{remote}{RST} {C_PURPLE}[{branch}]{RST}")
    print(
        f"  {C_GRAY}Shortcuts:{RST} {C_CYAN}/git <cmd>{RST}, {C_CYAN}/open <file>{RST}, "
        f"{C_CYAN}/save <file>{RST}, {C_CYAN}/help{RST}"
    )
    print(
        f"  {C_GRAY}Editor:{RST}    {C_YELLOW}Enter sends │ Shift+Return "
        f"or Option+Return for newline{RST}"
    )
    print(f"{BOLD}{C_BLUE}" + "═" * w + f"{RST}\n")


def _read_user_prompt(session, prompt_indicator: str) -> str:
    """Read one user prompt from the session prompt or stdin fallback."""
    if session is not None and sys.stdin.isatty():
        return session.prompt(
            ANSI(prompt_indicator),
            prompt_continuation=ANSI("\033[2m  ... \033[0m"),
        ).strip()
    return input(prompt_indicator).strip()


def interactive_chat(model: str = DEFAULT_MODEL):
    """Run interactive terminal session with rich visuals and git support."""
    ws = get_default_workspace()
    remote, branch = get_git_info(ws)
    _print_start_banner(ws, remote, branch, model)
    ensure_gateway()

    history: list[dict] = []
    last_reply = ""
    current_model = model
    session = _create_prompt_session()

    while True:
        try:
            prompt_indicator = f"\033[1;34m●\033[0m [{current_model}] You > "
            prompt = _read_user_prompt(session, prompt_indicator)
            if not prompt:
                continue

            dispatched = _dispatch_command(
                prompt.lower(), prompt, current_model, history, last_reply
            )
            if dispatched is not None:
                action, history, last_reply, current_model = dispatched
                if action == "break":
                    break
                continue

            reply, actual_prompt = stream_chat(prompt, model=current_model, history=history)
            if reply:
                history.append({"role": "user", "content": actual_prompt})
                history.append({"role": "assistant", "content": reply})
                last_reply = reply
        except KeyboardInterrupt:
            print("\n(Type 'exit' to quit chat session)\n")
            continue
        except EOFError:
            print("\nGoodbye!\n")
            break


def main():
    argv = sys.argv[1:]
    selected_model = DEFAULT_MODEL
    filtered_argv = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-m", "--model") and i + 1 < len(argv):
            selected_model = argv[i + 1]
            i += 2
        elif arg.startswith("--model="):
            selected_model = arg.split("=", 1)[1]
            i += 1
        else:
            filtered_argv.append(arg)
            i += 1

    if not filtered_argv:
        interactive_chat(model=selected_model)
        return

    first = filtered_argv[0].lower()
    if first in ("models", "/models", "model", "/model"):
        display_models(current_model=selected_model)
    elif first == "chat":
        interactive_chat(model=selected_model)
    elif first in ("status", STATUS_CMD):
        show_status()
    else:
        prompt = " ".join(filtered_argv)
        stream_chat(prompt, model=selected_model)


if __name__ == "__main__":
    main()
