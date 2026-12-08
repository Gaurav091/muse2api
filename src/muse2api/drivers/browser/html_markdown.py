"""Convert a muse.ai agent bubble's innerHTML to markdown.

The page renders the assistant's markdown to HTML, so reading the bubble's
``innerText`` (the old behaviour) returns the *rendered* text: headings lose
their ``#`` markers, list items lose their ``-``/``1.`` markers, code fences
and tables flatten, and zero-width characters the renderer inserts leak into
the reply. The raw markdown is not exposed anywhere else the driver can reach
without a live protocol discovery (no network interception or copy-action
plumbing exists), so the bubble HTML is converted back to markdown here.

The converter is deterministic and stdlib-only: it builds a small element
tree with ``html.parser`` (``_html_markdown_tree``) and renders it with fixed
rules for inline spans (``_html_markdown_inline``) and block structure
(``_html_markdown_blocks``). Zero-width characters
(U+200B/U+200C/U+200D/U+FEFF) are stripped everywhere.
"""

from __future__ import annotations

from ._html_markdown_blocks import _blocks
from ._html_markdown_tree import _ZERO_WIDTH, _TreeBuilder


def html_to_markdown(html: str) -> str:
    """Render a muse.ai agent bubble's innerHTML as markdown (see module docstring)."""
    if not html:
        return ""
    builder = _TreeBuilder()
    builder.feed(html)
    builder.close()
    text = "\n\n".join(_blocks(builder.root.children))
    return text.translate(_ZERO_WIDTH).strip()
