"""Workspace root resolution, file indexing, and sister-module matching."""

import os
import re
import time
from pathlib import Path

# Constants for file extensions and sets
EXT_PY: str = ".py"
EXT_JSON: str = ".json"
EXT_TOML: str = ".toml"
EXT_YAML: str = ".yaml"
EXT_YML: str = ".yml"
EXT_MD: str = ".md"
EXT_SH: str = ".sh"
ALLOWED_CODE_EXTS: tuple[str, ...] = (
    EXT_PY,
    EXT_JSON,
    EXT_TOML,
    EXT_YAML,
    EXT_YML,
    EXT_MD,
    EXT_SH,
)
SMALL_FILE_EXTS: tuple[str, ...] = (EXT_PY, EXT_JSON, EXT_TOML, EXT_YAML, EXT_MD)

# Constants for known module paths
GAP_REVERSAL_TRIGGER: str = "gap_reversal"
GAP_REVERSAL_STRATEGY: str = "options_trading/strategies/gap_reversal"
LIQUIDITY_SWEEP_STRATEGY: str = "options_trading/strategies/liquidity_sweep"

KNOWN_MODULES: dict[str, str] = {
    GAP_REVERSAL_TRIGGER: GAP_REVERSAL_STRATEGY,
    "aging_gap": GAP_REVERSAL_STRATEGY,
    "liquidity_sweep": LIQUIDITY_SWEEP_STRATEGY,
    "liquidity sweep": LIQUIDITY_SWEEP_STRATEGY,
    "sw_sl": LIQUIDITY_SWEEP_STRATEGY,
    "eqh_eql": LIQUIDITY_SWEEP_STRATEGY,
    "pdh_pdl": LIQUIDITY_SWEEP_STRATEGY,
    "atm_opening_range": "options_trading/strategies/atm_opening_range",
    "hero_zero": "options_trading/strategies/hero_zero.py",
    "order_block": "options_trading/common",
    "shoonya": "options_trading/data/shoonya",
    "angelone": "options_trading/data/angelone",
    "fyers": "options_trading/data/fyers",
    "sensibull": "options_trading/data/sensibull",
}

# String constants for common commands and formats
UTF_8: str = "utf-8"
GIT_BIN: str = "git"
STAT_ARG: str = "--stat"
PYPROJECT_FILE: str = "pyproject.toml"

# Numeric thresholds and limits
MAX_DISPLAYED_FILES: int = 35
MIN_CODE_LINES: int = 2
MIN_STATUS_LINE_LEN: int = 4
DEFAULT_INDEX_TTL: float = 60.0
MAX_DIR_COLLECT_LIMIT: int = 50
DEFAULT_MAX_CONTEXT_CHARS: int = 35000
FILE_CONTEXT_CAP: int = 10000
SMALL_FILE_CAP: int = 12000


class _IndexCache:
    data: dict[str, Path] = {}
    timestamp: float = 0.0


def get_default_workspace(prompt: str = "") -> Path:
    """Return default workspace directory, resolving muse2api vs trading repo from prompt."""
    env_root = os.environ.get("MUSE_WORKSPACE_ROOT")
    if env_root and os.path.exists(env_root):
        return Path(env_root)
    if prompt and "muse2api" in prompt.lower():
        muse_dir = Path("/Users/Gaurav_Batra/muse2api")
        if muse_dir.exists():
            return muse_dir
    trading_dir = Path("/Volumes/Drive D/Indian Firm/Ai-indian-trading-firm")
    if trading_dir.exists():
        return trading_dir
    return Path(os.getcwd())


def _get_file_index(base: Path) -> dict[str, Path]:
    """In-memory cached file index of repository code files for instant O(1) resolution."""
    now = time.time()
    if _IndexCache.data and (now - _IndexCache.timestamp < DEFAULT_INDEX_TTL):
        return _IndexCache.data

    idx: dict[str, Path] = {}
    skipped = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "graphify-out",
        "packaging",
        "starters",
        "scratch",
        "data",
        "logs",
    }
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in skipped and not d.startswith(".")]
        for f in files:
            if f.endswith(ALLOWED_CODE_EXTS):
                idx[f.lower()] = Path(root) / f
    _IndexCache.data = idx
    _IndexCache.timestamp = now
    return idx


def _try_add_path(found: list[Path], cand: Path) -> bool:
    """Add candidate path to found list if it exists and is not already present."""
    if cand.exists() and cand not in found:
        found.append(cand)
        return True
    return False


def _find_absolute_paths(text: str, found: list[Path]) -> None:
    """Look for absolute paths (/Volumes/..., /Users/..., etc.) in text."""
    for m in re.finditer(r"(/(?:Volumes|Users|private|tmp)[^\n,;\"\'\)]+)", text):
        raw = m.group(1).strip()
        parts = raw.split(" ")
        for i in range(len(parts), 0, -1):
            cand = Path(" ".join(parts[:i]))
            if _try_add_path(found, cand):
                break


def _find_known_modules(text_lower: str, base: Path, found: list[Path]) -> None:
    """Check for known module directories by direct dictionary lookup."""
    for mod_key, rel_path in KNOWN_MODULES.items():
        if mod_key in text_lower:
            cand = base / rel_path
            if cand.exists() and cand not in found:
                found.append(cand)


def _find_relative_paths(text: str, base: Path, found: list[Path]) -> None:
    """Look for relative paths, filenames, or known module folders in text."""
    idx = _get_file_index(base)
    for w in re.findall(r"\b[\w/\\-]+\.\w+\b", text):
        cand = base / w
        if _try_add_path(found, cand):
            continue
        fname = Path(w).name.lower()
        if fname in idx:
            _try_add_path(found, idx[fname])
    _find_known_modules(text.lower(), base, found)
