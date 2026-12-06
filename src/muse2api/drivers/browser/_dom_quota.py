"""Quota / usage dialog text parsing for muse.ai."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_USAGE_HEADINGS = ("usage", "用量", "使用量")
_LANGUAGE_HEADINGS = ("language", "语言", "語言")
_PLAN = re.compile(r"(?:\bplan\b|計劃|计划|方案)", re.IGNORECASE)
_RESET_EN = re.compile(r"Weekly limit resets? on ([^\n]+)", re.IGNORECASE)
_RESET_ZH = re.compile(r"(?:每(?:週|周|星期)|週|周)(?:上限|限額|限额|額度|额度)"
                       r"(?:會|会|將|将)?(?:於|于|在)\s*([^\n]*?)\s*(?:重設|重置)\b")
_EXTRA = re.compile(r"^(?:(?:Additional|Extra)\s+tokens|(?:額外|额外)(?:的)?"
                    r"(?:符元|符記|代幣|代币|令牌|憑證|凭证|tokens))", re.IGNORECASE)
_PCT_USED = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:used|已用|已使用)", re.IGNORECASE)
_USED_PCT = re.compile(r"已(?:使)?用\s*(\d+(?:\.\d+)?)\s*%")


def _used_pct(line: str) -> float | None:
    m = _PCT_USED.search(line) or _USED_PCT.search(line)
    if not m:
        return None
    value = float(m.group(1))
    return value if 0 <= value <= 100 else None


def _usage_section(text: str | None) -> list[str]:
    """Return the dialog lines between the Usage and Language headings."""
    normalized = unicodedata.normalize("NFKC", text or "")
    lines = [ln.strip() for ln in normalized.splitlines() if ln.strip()]
    start = next((i + 1 for i, ln in enumerate(lines) if ln.lower() in _USAGE_HEADINGS), 0)
    lines = lines[start:]
    end = next((i for i, ln in enumerate(lines) if ln.lower() in _LANGUAGE_HEADINGS), len(lines))
    return lines[:end]


def _extra_tokens_left(lines: list[str]) -> str | None:
    """Extract the leftover 'additional tokens' reading from a line list."""
    for ln in lines:
        if m := re.search(r"\(([^)]+)\)", ln):
            return m.group(1).strip()
        if _used_pct(ln) is not None:
            continue
        if re.search(r"\b\d+[A-Z]?\s+(?:tokens?|令牌|憑證|代幣)"
                     r"(?:\s+(?:left|remaining))?\b", ln, re.IGNORECASE):
            return ln.strip()
    return None


def parse_usage_text(text: str | None) -> dict[str, Any]:
    """Parse the settings dialog's Usage section (English / zh-CN / zh-TW).

    Returns ``plan``, ``weekly_used_pct``, ``resets_at``, ``extra_left`` (each None when
    absent) and ``found``, which is True only when the weekly usage percentage was
    read: a plan label alone, or only the extra-token line, is not a quota reading."""
    lines = _usage_section(text)
    joined = "\n".join(lines)

    out: dict[str, Any] = {"plan": None, "weekly_used_pct": None, "resets_at": None,
                           "extra_left": None}
    out["plan"] = next((ln for ln in lines if _PLAN.search(ln)), None)
    if reset := (_RESET_EN.search(joined) or _RESET_ZH.search(joined)):
        out["resets_at"] = reset.group(1).strip()
    extra_at = next((i for i, ln in enumerate(lines) if _EXTRA.match(ln)), len(lines))
    out["weekly_used_pct"] = next(
        (v for ln in lines[:extra_at] if (v := _used_pct(ln)) is not None), None)
    out["extra_left"] = _extra_tokens_left(lines[extra_at:])
    out["found"] = out["weekly_used_pct"] is not None
    return out
