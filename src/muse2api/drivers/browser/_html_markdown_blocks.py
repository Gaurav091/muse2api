"""Block-level rendering for the bubble HTML→markdown converter."""

from __future__ import annotations

from ._html_markdown_inline import (
    _fenced,
    _inline,
    _strip_renderer_bullet,
)
from ._html_markdown_tree import _HEADINGS, _is_block, _Node


def _list_item_lines(item: _Node, marker: str, depth: int) -> list[str]:
    _strip_renderer_bullet(item)
    indent = "  " * depth
    content_indent = indent + " " * len(marker)
    # Segments: ("text", [line]) for inline runs and paragraphs, ("list",
    # lines) for a nested list, ("block", lines) for any other block child.
    # Each block child keeps its own rendering instead of being flattened
    # into the item's inline text.
    segments: list[tuple[str, list[str]]] = []
    run: list[_Node | str] = []

    def flush_run() -> None:
        text = _inline(run).strip()
        run.clear()
        if text:
            segments.append(("text", [text]))

    for part in item.children:
        if isinstance(part, _Node) and part.tag in ("ul", "ol"):
            flush_run()
            segments.append(("list", _list_lines(part, depth + 1)))
        elif isinstance(part, _Node) and part.tag == "p":
            flush_run()
            text = _inline(part.children).strip()
            if text:
                segments.append(("text", [text]))
        elif isinstance(part, _Node) and _is_block(part):
            flush_run()
            rendered = _block(part)
            if rendered:
                segments.append(("block", rendered.split("\n")))
        else:
            run.append(part)
    flush_run()

    if not segments:
        return [indent + marker.rstrip()]

    def indented(seg_lines: list[str]) -> list[str]:
        return [content_indent + line if line else line for line in seg_lines]

    kind, seg_lines = segments[0]
    if kind == "text":
        lines = [indent + marker + seg_lines[0]]
    elif kind == "list":
        lines = [indent + marker.rstrip(), *seg_lines]
    else:
        lines = [indent + marker.rstrip(), *indented(seg_lines)]
    for i, (kind, seg_lines) in enumerate(segments[1:], start=1):
        if kind == "list":
            # Nested-list lines already carry the depth + 1 indent, which is
            # exactly this item's content column.
            lines.extend(seg_lines)
        elif kind == "text":
            if segments[i - 1][0] in ("text", "block"):
                lines.append("")
            lines.append(content_indent + seg_lines[0])
        else:
            lines.extend(indented(seg_lines))
    return lines


def _list_lines(node: _Node, depth: int) -> list[str]:
    ordered = node.tag == "ol"
    try:
        index = int(node.attrs.get("start", "1")) if ordered else 0
    except ValueError:
        index = 1
    lines: list[str] = []
    for child in node.children:
        if not (isinstance(child, _Node) and child.tag == "li"):
            continue
        marker = f"{index}. " if ordered else "- "
        index += 1
        lines.extend(_list_item_lines(child, marker, depth))
    return lines


def _table(node: _Node) -> str:
    rows: list[list[str]] = []

    def collect(parent: _Node) -> None:
        for child in parent.children:
            if not isinstance(child, _Node):
                continue
            if child.tag == "tr":
                rows.append([_inline(cell.children).strip().replace("|", "\\|")
                             for cell in child.children
                             if isinstance(cell, _Node) and cell.tag in ("th", "td")])
            elif child.tag in ("thead", "tbody", "tfoot"):
                collect(child)

    collect(node)
    rows = [row for row in rows if row]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    lines = ["| " + " | ".join(rows[0] + [""] * (width - len(rows[0]))) + " |",
             "| " + " | ".join(["---"] * width) + " |"]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row + [""] * (width - len(row))) + " |")
    return "\n".join(lines)


def _block(node: _Node) -> str:
    tag = node.tag
    if tag in _HEADINGS:
        return ("#" * int(tag[1]) + " " + _inline(node.children).strip()).rstrip()
    if tag == "p":
        return _inline(node.children).strip()
    if tag == "pre":
        return _fenced(node)
    if tag in ("ul", "ol"):
        return "\n".join(_list_lines(node, 0))
    if tag == "table":
        return _table(node)
    if tag == "blockquote":
        inner = "\n\n".join(_blocks(node.children))
        return "\n".join("> " + line if line else ">" for line in inner.split("\n"))
    if tag == "hr":
        return "---"
    return "\n\n".join(_blocks(node.children))


def _blocks(children: list[_Node | str]) -> list[str]:
    blocks: list[str] = []
    inline_run: list[_Node | str] = []

    def flush() -> None:
        text = _inline(inline_run).strip()
        inline_run.clear()
        if text:
            blocks.append(text)

    for child in children:
        if isinstance(child, _Node) and _is_block(child):
            flush()
            rendered = _block(child)
            if rendered:
                blocks.append(rendered)
        else:
            inline_run.append(child)
    flush()
    return blocks
