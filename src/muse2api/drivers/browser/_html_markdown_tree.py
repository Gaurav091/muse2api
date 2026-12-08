"""Element tree and shared constants for the bubble HTML→markdown converter."""

from __future__ import annotations

import re
from html.parser import HTMLParser

_ZERO_WIDTH: dict[int, str | None] = dict.fromkeys((0x200B, 0x200C, 0x200D, 0xFEFF), None)
_WS_RUN = re.compile(r"\s+")
_AROUND_NL = re.compile(r" *\n *")
_LANGUAGE = re.compile(r"language-([\w+-]+)")
_VOID = {"br", "hr", "img", "input", "meta", "link", "wbr", "source"}
_DROPPED = {"script", "style", "svg", "button"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_CONTAINERS = {"div", "section", "article", "main", "figure", "figcaption",
                     "details", "summary", "header", "footer"}


class _Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: dict[str, str]) -> None:
        self.tag = tag
        self.attrs = attrs
        self.children: list[_Node | str] = []


class _TreeBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("#root", {})
        self._stack = [self.root]
        self._dropped = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._dropped or tag in _DROPPED:
            # Void tags never get an end tag, so counting them would keep the
            # dropped subtree open forever and swallow the rest of the reply.
            if tag not in _VOID:
                self._dropped += 1
            return
        node = _Node(tag, {k: v or "" for k, v in attrs})
        self._stack[-1].children.append(node)
        if tag not in _VOID:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._dropped and tag not in _DROPPED:
            self._stack[-1].children.append(_Node(tag, {k: v or "" for k, v in attrs}))

    def handle_endtag(self, tag: str) -> None:
        if self._dropped:
            if tag not in _VOID:
                self._dropped -= 1
            return
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == tag:
                del self._stack[i:]
                return

    def handle_data(self, data: str) -> None:
        if not self._dropped:
            self._stack[-1].children.append(data)


def _plain_text(node: _Node) -> str:
    parts: list[str] = []
    for child in node.children:
        parts.append(child if isinstance(child, str) else _plain_text(child))
    return "".join(parts)


def _is_block(node: _Node) -> bool:
    return node.tag in _HEADINGS or node.tag in _BLOCK_CONTAINERS or node.tag in (
        "p", "pre", "ul", "ol", "table", "blockquote", "hr", "li")
