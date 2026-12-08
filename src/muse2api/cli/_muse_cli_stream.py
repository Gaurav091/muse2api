"""Streaming output rendering and prompt execution for muse_cli."""

import sys
from pathlib import Path

from ..workspace.workspace_helper import (
    build_context_for_paths,
    extract_file_edits,
    find_local_paths,
    save_code_to_file,
)
from ._muse_cli_gateway import compact_history, ensure_gateway
from ._muse_cli_ui import (
    BOLD,
    C_BLUE,
    C_CYAN,
    C_GRAY,
    C_GREEN,
    C_PURPLE,
    C_RED,
    DEFAULT_MODEL,
    HAVE_RICH,
    RST,
    SESSION_USER_ID,
    Live,
    Markdown,
    Panel,
    _term_width,
    client,
    console,
    print_user_box,
)


def stream_chat(
    prompt: str,
    model: str = DEFAULT_MODEL,
    history: list | None = None,
) -> tuple[str, str]:
    """Stream chat response with live rendered Markdown tables and formatting."""
    paths = find_local_paths(prompt, history=history)
    ctx = build_context_for_paths(paths, prompt=prompt)
    print_user_box(prompt, paths)
    actual_prompt = f"{ctx}\n\n[User Instruction]: {prompt}"

    compacted = compact_history(list(history or []))
    messages = list(compacted)
    messages.append({"role": "user", "content": actual_prompt})

    if HAVE_RICH and console:
        full_text = _stream_rich(messages, model)
    else:
        full_text = _stream_ansi(messages, model)

    reply_str = "".join(full_text)
    if reply_str:
        _auto_apply_reply_edits(reply_str, prompt, paths)

    return reply_str, actual_prompt


def _auto_apply_reply_edits(
    reply: str,
    prompt: str,
    paths: list[Path],
) -> list[str]:
    """Automatically detect and save code edits from assistant reply to disk."""
    edits = extract_file_edits(reply, prompt, paths)
    if not edits:
        return []

    saved_paths: list[str] = []
    for target_path, code in edits:
        ok, msg = save_code_to_file(target_path, code)
        if ok:
            saved_paths.append(target_path)
            num_lines = len(code.splitlines())
            if HAVE_RICH and console:
                console.print(
                    Panel(
                        f"[bold green]✓ Agent Changes Applied to Disk:[/bold green]\n"
                        f"  [cyan]{target_path}[/cyan] ({num_lines} lines)\n\n"
                        f"[dim]↳ Live on disk. Visible in VS Code "
                        f"[bold]Source Control (Changes)[/bold] tab.[/dim]",
                        title="[bold green]● FILE SYSTEM WRITE SUCCESS[/bold green]",
                        border_style="green",
                    )
                )
            else:
                print(
                    f"\n{BOLD}{C_GREEN}✓ Agent Changes Applied to Disk:{RST} "
                    f"{C_CYAN}{target_path}{RST} ({num_lines} lines)"
                )
                print(
                    f"  {C_GRAY}↳ Live on disk. Visible in VS Code Source Control "
                    f"(Changes) tab.{RST}\n"
                )
        else:
            if HAVE_RICH and console:
                console.print(f"[bold red]✗ Failed to write {target_path}: {msg}[/bold red]")
            else:
                print(f"{C_RED}✗ Failed to write {target_path}: {msg}{RST}")
    return saved_paths


def _stream_rich(messages: list, model: str) -> list[str]:
    """Stream a reply with the Rich live panel; returns collected text chunks."""
    full_text: list[str] = []
    try:
        with Live(
            Panel(
                Markdown("Thinking..."),
                title=(
                    "[bold red]■ WORKING (Ctrl+C to Stop)[/bold red] │ "
                    f"[bold magenta]MUSE ({model})[/bold magenta]"
                ),
                border_style="magenta",
            ),
            refresh_per_second=8,
            console=console,
        ) as live:
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=True,
                    timeout=180.0,
                    user=SESSION_USER_ID,
                )
            except Exception as conn_err:
                if "connect" in str(conn_err).lower() and ensure_gateway():
                    stream = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        stream=True,
                        timeout=180.0,
                        user=SESSION_USER_ID,
                    )
                else:
                    raise conn_err
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                full_text.append(delta)
                live.update(
                    Panel(
                        Markdown("".join(full_text)),
                        title=(
                            "[bold red]■ WORKING[/bold red] │ "
                            f"[bold magenta]MUSE ({model})[/bold magenta]"
                        ),
                        border_style="magenta",
                    )
                )
            live.update(
                Panel(
                    Markdown("".join(full_text)),
                    title=(
                        "[bold blue]● IDLE / READY[/bold blue] │ "
                        f"[bold magenta]MUSE ({model})[/bold magenta]"
                    ),
                    border_style="blue",
                )
            )
        console.print()
    except KeyboardInterrupt:
        console.print("\n[bold red]■ STOPPED by user (Ctrl+C). Session preserved.[/bold red]\n")
    except Exception as e:
        console.print(f"[bold red][Error]: {e}[/bold red]\n")
    return full_text


def _stream_ansi(messages: list, model: str) -> list[str]:
    """Stream a reply with plain ANSI output; returns collected text chunks."""
    w = _term_width()
    div = "─" * max(10, w - 24)
    print(f"\n{BOLD}{C_PURPLE}╭── ■ WORKING │ MUSE ({model}) {div}{RST}")
    full_text: list[str] = []
    try:
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                timeout=180.0,
                user=SESSION_USER_ID,
            )
        except Exception as conn_err:
            if "connect" in str(conn_err).lower() and ensure_gateway():
                stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=True,
                    timeout=180.0,
                    user=SESSION_USER_ID,
                )
            else:
                raise conn_err
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_text.append(delta)
            sys.stdout.write(delta)
            sys.stdout.flush()
        print()
    except KeyboardInterrupt:
        print(f"\n{BOLD}{C_RED}■ STOPPED by user (Ctrl+C). Session preserved.{RST}\n")
    except Exception as e:
        print(f"\n{C_RED}[Error]: {e}{RST}")
    finally:
        div_end = "─" * max(10, w - 4)
        print(f"{BOLD}{C_BLUE}╰── ● IDLE {div_end}{RST}\n")
    return full_text


