"""mdcast — a small Markdown-to-HTML renderer.

The public entry point is :func:`mdcast.render`, which takes a UTF-8
markdown string and returns a UTF-8 HTML string. The command-line
driver lives in :mod:`mdcast.cli`.
"""

from mdcast.blocks import parse_document
from mdcast.renderer import render_document


def render(text: str) -> str:
    """Render Markdown text to HTML."""
    doc = parse_document(text)
    return render_document(doc)


__all__ = ["render"]
__version__ = "1.0.3"
