"""Shared constants and patterns for emulated tool calling."""

from __future__ import annotations

import re
from typing import Any, TypeAlias

TRADING_FIRM_ROOT = "/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm"


MUSE2API_ROOT = "/Users/Gaurav_Batra/muse2api"


GIT_STATUS_SHORT = "git status -s"


_GIT_STATUS = "git status"


_DICT_STR_ANY: TypeAlias = dict[str, Any]


_LIST_ANY: TypeAlias = list[Any]


_STOP_WORDS = frozenset({
    "of", "the", "in", "to", "for", "with", "from", "on", "and", "or",
    "repo", "repository",
})


_QUALITY_WORDS = ("sonar", "cc", "prefly", "pyrefly", "pylance")


_GIT_WORDS = ("git", "commit", "commits", "diff", "branch", "repo", "repository",
              "status", "log", "head")


_CODE_WORDS = ("test", "tests", "pytest", "refactor", "function", "class",
               "module", "code", "file", "files")


_TOOL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("terminal", "shell", "bash", "sh", "exec", "execute", "execute_command",
     "run_command", "cmd", "run", "exec_cmd", "open_terminal"),
    ("read_file", "read", "cat", "view_file", "view", "open_file"),
    ("write_file", "write", "create_file", "save_file", "write_to_file"),
    ("patch", "edit", "edit_file", "apply_patch", "str_replace", "replace",
     "str_replace_editor", "replace_in_file"),
    ("search_files", "grep", "ripgrep", "rg", "code_search"),
    ("glob", "find", "find_files", "list_files", "list", "ls", "list_dir"),
)


_TOOL_GROUP_BY_NAME: dict[str, tuple[str, ...]] = {
    alias: group
    for group in _TOOL_GROUPS
    for alias in group
}


_REFUSAL_SIGNALS = (
    "web side chat",
    "in this web chat",
    "not in this chat",
    "not done in this chat",
    "not completed",
    "won't switch to",
    "same result as the last",
    "from this chat",
    "/home/hatch",
    "~/workspace",
    "isn't mounted",
    "is not mounted",
    "no file to run",
    "won't pretend",
    "no record of a",
    "no muse2api repo",
    "no clone in my workspace",
    "no clone in ~/workspace",
    "tools aren't available to me here",
    "tools are not available to me here",
    "autonomous agent mode",
    "weren't from a tool call in this chat",
    "not a tool call in this chat",
    "this vm is",
    "this chat, gaurav",
    "can't do the whole repo",
    "cannot do the whole repo",
    "in this chat, and i won't",
    "did not verify that here",
    "didn't verify that here",
    "cannot verify that here",
    "cannot run commands in this chat",
    "can't run commands in this chat",
    "no local file access",
    "no shell access",
    "no terminal access",
    "can't inspect local",
    "cannot inspect local",
    "i need to correct my last",
    "i need to correct the",
    "not the injected",
    "whole repo: not checked",
    "with my own tool runs",
    "my own tools",
    "i re-checked in this chat",
    "i won't emit that",
    "not outputting an action block",
    "don't have a client-executed",
    "ran into a problem while responding",
    "not my tool interface",
    "i won't use that",
    "/volumes not mounted",
    "not a git repository here",
    "failed in this vm",
    "in this vm",
)


_XML_OPEN = "<tool_call>"


_XML_CLOSE = "</tool_call>"


_FENCE = "```"


_FILE_PATH_RE = re.compile(
    r"(?<![~/\w])("
    r"[\w\-\.]+(?:/[\w\-\.]+)+\.(?:py|ts|tsx|js|jsx|json|toml|md|sh|yaml|yml|go|rs)"
    r"|pyproject\.toml|README\.md|AGENTS\.md|CLAUDE\.md|package\.json|Cargo\.toml|go\.mod"
    r")",
)


_BASE_GIT_RE = re.compile(
    r"\b(git\s+(?:diff|show|branch|checkout|add|commit|blame|rev-parse))\b",
    re.IGNORECASE,
)


_WORKSPACE_FILE_RE = re.compile(r"\b[\w\-\./]+\.(?:py|json|toml|md|sh|yaml|yml)\b")


_CORE_CODING_TOOLS = frozenset({
    "terminal", "shell", "bash", "read_file", "read", "write_file", "write",
    "patch", "edit", "edit_file", "search_files", "grep", "glob",
    "execute_code", "execute", "delegate_task", "clarify", "web_search", "web_extract",
})


_ACTION_META_KEYS = frozenset({"name", "action", "tool"})


_ACTION_ARGS_KEYS = ("arguments", "args", "input", "parameters")


_SAFE_CMD_HEAD_RE = re.compile(
    r"^(?:git|pytest|python(?:3)?|ruff|pyright|pyrefly|flake8|mypy|radon|uv|"
    r"npm|npx|node|ls|cat|head|tail|grep|rg|find|\.?/|\.venv/)",
    re.IGNORECASE,
)


_SECTION_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("pytest", "passed in", "failed in"), "Test Execution Results"),
    (("git ", "on branch", "commit ", "\n?? ", "\nm "), "Git Status & Commit History"),
    (("read_file", "cat ", "\"total_lines\":"), "File Contents"),
)


_PROMISE_SUFFIX_RE = re.compile(
    r"(?:applying|patching|editing|updating|writing|running|checking|fixing|inspecting)\b"
    r"[^\n]{0,100}(?::|\bnow\b|\bnext\b|\bfirst\b)[^\n]{0,40}$",
    re.IGNORECASE,
)


_MIDTASK_PROGRESS_RE = re.compile(
    r"^(?:doing|starting|continuing|working on|applying|making|inspecting|checking|running)\b"
    r"[^\n]{0,200}[.:]\s*$",
    re.IGNORECASE,
)


_INTENT_WITHOUT_TOOL_RE = re.compile(
    r"(?:^|\.\s+|\n)"
    r"(?:"
    r"(?:i['’]ll|i will|let me|i['’]m|i am|now i['’]ll|next i['’]ll)\s+"
    r"(?:check(?:ing)?|run(?:ning)?|inspect(?:ing)?|read(?:ing)?|dig(?:ging)? into|"
    r"look(?:ing)? at|review(?:ing)?|evaluat(?:e|ing)|verify(?:ing)?|test(?:ing)?|"
    r"scan(?:ning)?|search(?:ing)?|open(?:ing)?|start(?:ing)?|continu(?:e|ing)|"
    r"fetch(?:ing)?|pull(?:ing)?|examin(?:e|ing)|audit(?:ing)?|fix(?:ing)?|"
    r"edit(?:ing)?|updat(?:e|ing)|patch(?:ing)?|writ(?:e|ing)|rewrit(?:e|ing)|refactor(?:ing)?)\b"
    r"|(?:checking|running|inspecting|reading|verifying|digging into|looking at|auditing|reviewing)"
    r"\s+[^\n]{0,160}\b(?:before|now|next|first)\b[^\n]{0,60}\b"
    r"|(?:applying|fixing|rewriting|refactoring|editing|updating|patching|writing|reading|"
    r"evaluating|reviewing|auditing|verifying|scanning|digging|creating|building|"
    r"analyzing|analysing|investigating)\b[^\n]{0,260}[.:]\s*$"
    r")",
    re.IGNORECASE,
)


_FAKE_EDIT_PHRASES = (
    "have been edited on disk",
    "edited on disk",
    "fixed both",
    "patched both",
    "updated both files",
    "both files have been",
    "changes have been applied",
    "edit has been applied",
)


_ACTION_TOOL_NAMES = frozenset({
    "patch", "edit", "edit_file", "apply_patch",
    "write_file", "write", "create_file",
    "terminal", "shell", "bash", "execute",
    "read_file", "read", "glob", "grep", "search_files",
})


_EDIT_TOOL_NAMES = frozenset({"patch", "write_file", "write", "edit", "edit_file"})


_EDIT_WRITE_TOOL_PHRASE = "an edit/write tool"


_ARG_KEY_RE = re.compile(r'(?:^|[{,])\s*"([a-zA-Z_]\w*)"\s*:\s*')


_INSPECTION_TOOL_NAMES = frozenset({
    "read", "read_file", "view_file", "cat",
    "glob", "grep", "search_files", "find_files", "list_files",
})



def is_refusal(text: str) -> bool:
    """True when the reply reads like a web-chat refusal instead of a tool call."""
    low = text.lower()
    return any(sig in low for sig in _REFUSAL_SIGNALS)
