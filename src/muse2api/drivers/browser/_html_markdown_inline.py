"""Inline rendering for the bubble HTML→markdown converter."""

from __future__ import annotations

import re

from ._html_markdown_tree import (
    _AROUND_NL,
    _LANGUAGE,
    _WS_RUN,
    _ZERO_WIDTH,
    _is_block,
    _Node,
    _plain_text,
)


def _inline(children: list[_Node | str]) -> str:
    """Inline rendering WITHOUT edge stripping: a space at an element's edge
    is a word separator in the flow, and the final bubble often carries it
    inside the inline element (``<strong> displayed </strong>``). Stripping
    it here joined words ("neverdisplayed"); block-level callers strip the
    edges of the whole block instead, and _inline_node moves an element's
    own edge spaces outside its markdown markers."""
    parts: list[str] = []
    for child in children:
        if isinstance(child, str):
            parts.append(_WS_RUN.sub(" ", child))
        else:
            parts.append(_inline_node(child))
    text = ""
    for part in parts:
        # A boundary space may sit on both sides of an element junction
        # (trailing the previous text and leading the element); keep one.
        if text.endswith(" ") and part.startswith(" "):
            part = part[1:]
        text += part
    return _AROUND_NL.sub("\n", text)


def _edge_ws(text: str) -> tuple[str, str, str]:
    """(leading spaces, core, trailing spaces) of an inline element's text."""
    core = text.strip(" ")
    if not core:
        return text, "", ""
    lead = text[: len(text) - len(text.lstrip(" "))]
    trail = text[len(text.rstrip(" ")):]
    return lead, core, trail


def _inline_node(node: _Node) -> str:
    tag = node.tag
    if tag in ("strong", "b"):
        lead, core, trail = _edge_ws(_inline(node.children))
        return f"{lead}**{core}**{trail}" if core else lead
    if tag in ("em", "i"):
        lead, core, trail = _edge_ws(_inline(node.children))
        return f"{lead}*{core}*{trail}" if core else lead
    if tag == "code":
        inner = _WS_RUN.sub(" ", _plain_text(node)).strip()
        if not inner:
            return ""
        return f"`` {inner} ``" if "`" in inner else f"`{inner}`"
    if tag == "a":
        lead, core, trail = _edge_ws(_inline(node.children))
        href = node.attrs.get("href", "").strip()
        if not href or href.startswith(("#", "javascript:")) or core == href:
            return lead + core + trail
        return f"{lead}[{core}]({href}){trail}" if core else lead + href + trail
    if tag == "img":
        src = node.attrs.get("src", "").strip()
        return f"![{node.attrs.get('alt', '')}]({src})" if src else ""
    if tag == "br":
        return "\n"
    return _inline(node.children)


def _fenced(node: _Node) -> str:
    language = ""
    code = node
    for child in node.children:
        if isinstance(child, _Node) and child.tag == "code":
            code = child
            match = _LANGUAGE.search(child.attrs.get("class", ""))
            language = match.group(1) if match else ""
            break
    body = _plain_text(code).translate(_ZERO_WIDTH).rstrip("\n")
    # The fence must outrun any backtick run inside the body, or a code block
    # that itself contains a fenced block would terminate the outer fence.
    longest = max((len(run) for run in re.findall(r"`+", body)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{body}\n{fence}"


_RENDERER_BULLET = re.compile("^[-" + chr(0x2022) + "*]" + chr(0x200B) + r"\s*")


def _strip_renderer_bullet(node: _Node) -> bool:
    """Remove a renderer bullet glyph from the first text node below ``node``.

    The page's list rendering can leave a literal bullet + zero-width-space
    text node inside an <li>; converted naively it would duplicate the marker
    we generate ("- -item"). Only the exact artifact shape — a bullet char
    immediately followed by U+200B — is stripped, so a legitimate leading
    dash survives. Returns True once a text node has been processed.
    """
    for i, child in enumerate(node.children):
        if isinstance(child, str):
            if child:
                node.children[i] = _RENDERER_BULLET.sub("", child, count=1)
                return True
            continue
        if _is_block(child):
            return False
        if _strip_renderer_bullet(child):
            return True
    return False
