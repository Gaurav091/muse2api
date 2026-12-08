"""Gateway lifecycle, status, search, and git info helpers for muse_cli."""

import re
import subprocess
from pathlib import Path
from typing import Any

import httpx

from ._muse_cli_ui import (
    ADMIN_KEY,
    BOLD,
    C_BLUE,
    C_CYAN,
    C_GRAY,
    C_GREEN,
    C_WHITE,
    C_YELLOW,
    GATEWAY_BASE,
    HAVE_RICH,
    RST,
    Table,
    _emit_status_line,
    _term_width,
    client,
    console,
)


def _gateway_reachable(timeout: float = 1.5) -> bool:
    """Probe the gateway health endpoint (True when HTTP 200)."""
    try:
        return httpx.get(f"{GATEWAY_BASE}/healthz", timeout=timeout).status_code == 200
    except Exception:
        return False


def ensure_gateway() -> bool:
    """Check if gateway is reachable; if not, automatically launch it."""
    if _gateway_reachable():
        return True

    script = Path("/Users/Gaurav_Batra/muse2api/scripts/start_gateway.sh")
    if not script.exists():
        script = Path(__file__).resolve().parents[3] / "scripts" / "start_gateway.sh"
    if not script.exists():
        return False

    _emit_status_line("\n↻ Gateway is offline. Auto-starting muse2api gateway on port 18610...")
    try:
        subprocess.run([str(script)], check=False, capture_output=True, timeout=10.0)
        import time

        for _ in range(16):
            time.sleep(0.5)
            if _gateway_reachable():
                _emit_status_line("✓ Gateway is online and ready.\n", ok=True)
                return True
    except Exception as e:
        _emit_status_line(f"✗ Failed to start gateway: {e}\n", ok=False)
    return False


def web_search(query: str, limit: int = 4) -> str:
    """Fetch live web snippets from DuckDuckGo."""
    try:
        resp = httpx.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6.0,
        )
        if resp.status_code == 200:
            snippets = re.findall(r"class=\x27result-snippet\x27>(.*?)</td>", resp.text, re.DOTALL)
            clean = [re.sub(r"<[^>]+>", "", s).strip() for s in snippets]
            if clean:
                return "\n".join(f"[Web Result {i + 1}]: {s}" for i, s in enumerate(clean[:limit]))
    except Exception as e:
        return f"[Web Search Error: {e}]"
    return "[No web search results found]"


def compact_history(history: list[dict], max_turns: int = 4) -> list[dict]:
    """Auto-compact history if it exceeds max_turns to prevent token explosion."""
    if len(history) <= max_turns * 2:
        return history
    older_turns = history[:-4]
    recent_turns = history[-4:]
    summary_parts = []
    for m in older_turns:
        role = m.get("role", "user")
        content = m.get("content", "")
        snippet = content[:140].replace("\n", " ").strip()
        summary_parts.append(f"{role.capitalize()}: {snippet}...")
    summary_msg = {
        "role": "system",
        "content": "[Previous Conversation Context Compacted]:\n" + "\n".join(summary_parts),
    }
    return [summary_msg] + recent_turns


def get_git_info(ws: Path) -> tuple[str, str]:
    """Retrieve remote URL and current branch if git is initialized."""
    try:
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=2.0,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "branch", "--show-current"], cwd=ws, capture_output=True, text=True, timeout=2.0
        ).stdout.strip()
        return remote or "No remote configured", branch or "main"
    except Exception:
        return "Not a git repository", ""


def _fetch_model_list():
    """Try to fetch model list from gateway; return items or empty list."""
    try:
        return client.models.list().data
    except Exception:
        return []


def _fetch_account_quota(headers: dict, account_id: str) -> dict:
    """Fetch quota for a single account."""
    q = httpx.get(
        f"{GATEWAY_BASE}/admin/accounts/{account_id}/quota", headers=headers, timeout=10.0
    )
    return q.json().get("quota", {}) if q.status_code == 200 else {}


def _render_status_account(t, rich: Any, lbl: str, st: str, qd: dict) -> None:
    """Render a single account status row."""
    if rich:
        t.add_row(lbl, st, qd.get("plan", "-"), str(qd.get("extra_left", "-")))
    else:
        print(f"  Account: {lbl}, Status: {st}")


def show_status():
    """Display gateway status and token quota."""
    headers = {"Authorization": f"Bearer {ADMIN_KEY}"}
    try:
        h = httpx.get(f"{GATEWAY_BASE}/healthz", timeout=5.0)
        acc = httpx.get(f"{GATEWAY_BASE}/admin/accounts", headers=headers, timeout=5.0).json()
        accounts = acc.get("data", acc) if isinstance(acc, dict) else acc
        if HAVE_RICH and console is not None:
            _show_status_rich(headers, accounts)
        else:
            _show_status_plain(headers, accounts, h)
    except Exception as e:
        if HAVE_RICH and console:
            console.print(f"[bold red]Status Error: {e}[/bold red]\n")
        else:
            print(f"[Error]: {e}\n")


def _show_status_rich(headers: dict, accounts: list) -> None:
    """Render gateway status as a Rich table."""
    t = Table(title=f"Gateway Status: {GATEWAY_BASE}", border_style="blue")
    t.add_column("Account", style="cyan")
    t.add_column("Status", style="green")
    t.add_column("Plan", style="yellow")
    t.add_column("Extra Left", style="bold green")
    for a in accounts:
        lbl = a.get("label", "default")
        st = a.get("status", "unknown")
        qd = _fetch_account_quota(headers, a.get("id"))
        _render_status_account(t, True, lbl, st, qd)
    console.print(t)


def _show_status_plain(headers: dict, accounts: list, h) -> None:
    """Render gateway status as plain text."""
    print(f"\nGateway Health: {h.status_code} ({h.text})")
    for a in accounts:
        qd = _fetch_account_quota(headers, a.get("id"))
        _render_status_account(
            None, False, a.get("label", "default"), a.get("status", "unknown"), qd
        )
    print()

def _format_model_row(table, m, current_model: str, rich: Any = False) -> None:
    """Print or add a single model row depending on available output mode."""
    is_active = m.id == current_model
    if rich:
        stat = "[bold green]➜ Active[/bold green]" if is_active else ""
        table.add_row(stat, m.id, getattr(m, "kind", "chat"), "4B Free Web Tokens")
    else:
        star = BOLD + C_GREEN + " ➜ " + RST if is_active else "   "
        act = BOLD + C_GREEN + "(Active)" + RST if is_active else ""
        kind = getattr(m, "kind", "chat")
        print(f"{star}{C_CYAN}{m.id:<30}{RST} {C_GRAY}[{kind}]{RST}{act}")


def _print_model_header(table, rich: Any, w: int) -> None:
    """Print header and table for model listing."""
    if rich:
        console.print()
        console.print(table)
        console.print(" [yellow]• Switch in chat:[/yellow]  [bold]/model <model_id>[/bold]")
        console.print(
            " [yellow]• Switch from CLI:[/yellow] [bold]muse -m <model_id> [prompt][/bold]\n"
        )
    else:
        print(f"{BOLD}{C_BLUE}" + "═" * w + f"{RST}")
        print(f"  {BOLD}{C_WHITE}Available Models (muse.ai Web Gateway - 4B Free Tokens){RST}")
        print(f"{BOLD}{C_BLUE}" + "═" * w + f"{RST}")


def _print_model_footer(w: int) -> None:
    """Print footer for model listing."""
    print(f"{C_GRAY}" + "─" * w + f"{RST}")
    print(f" {C_YELLOW}• Switch in chat:{RST}  {BOLD}/model <model_id>{RST}")
    print(f" {C_YELLOW}• Switch from CLI:{RST} {BOLD}muse -m <model_id> [prompt]\\n")


def display_models(current_model: str = ""):
    """Display available models with rich table formatting."""
    w = _term_width()

    table = None
    if HAVE_RICH and console is not None:
        table = Table(
            title="Available Models (muse.ai Web Gateway - 4B Free Tokens)",
            border_style="blue",
            header_style="bold cyan",
        )
        table.add_column("Status", justify="center", width=10)
        table.add_column("Model ID", style="bold white")
        table.add_column("Type", style="dim")
        table.add_column("Access Tier", style="green")

    items = _fetch_model_list()
    for m in items:
        _format_model_row(table, m, current_model, HAVE_RICH and console)

    if HAVE_RICH and console is not None:
        _print_model_header(table, HAVE_RICH and console, w)
    else:
        _print_model_header(None, HAVE_RICH and console, w)
        _print_model_footer(w)

