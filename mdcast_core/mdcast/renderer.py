"""HTML renderer.

The renderer uses :func:`functools.singledispatch` (re-exported via
:mod:`mdcast._dispatch`) to dispatch on the runtime type of the AST
node. Each AST type registers its own ``render_<type>`` callable at
import time. The dispatch object is shared via :data:`render_node` so
that :class:`RenderContext` callers don't have to re-implement the
walk for nested containers (blockquotes, list items).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List as _List

from mdcast._dispatch import render_for, render_node
from mdcast.ast import (
    BlockQuote,
    CodeBlock,
    Document,
    Heading,
    HTMLBlock,
    List,
    ListItem,
    Paragraph,
    ThematicBreak,
)
from mdcast.escape import escape_attr, escape_html
from mdcast.inlines import render_inline
from mdcast.references import ReferenceTable


@dataclass
class RenderContext:
    """Shared state for one render pass.

    The ``out`` buffer is a flat list of strings that gets joined at
    the very end of :func:`render_document`. ``tight`` is a stack-style
    boolean that the list-item renderer toggles when it descends into a
    tight list — it controls whether the inner paragraph wraps in
    ``<p>``.
    """

    out: _List[str] = field(default_factory=list)
    refs: ReferenceTable = field(default_factory=ReferenceTable)
    tight: bool = False

    def emit(self, text: str) -> None:
        self.out.append(text)


def render_document(doc: Document) -> str:
    """Public entry: walk a parsed document and return the full HTML."""
    refs = getattr(doc, "_refs", None) or ReferenceTable()
    ctx = RenderContext(refs=refs, tight=False)
    for child in doc.children:
        render_node(child, ctx)
    if ctx.out and not ctx.out[-1].endswith("\n"):
        ctx.emit("\n")
    return "".join(ctx.out)


# ---------------------------------------------------------------------------
# Per-node renderers, registered into the singledispatch surface
# ---------------------------------------------------------------------------


@render_for(Paragraph)
def _render_paragraph(node: Paragraph, ctx: RenderContext) -> None:
    text = render_inline(node.inline, ctx.refs)
    if ctx.tight:
        ctx.emit(text)
    else:
        ctx.emit(f"<p>{text}</p>\n")


@render_for(Heading)
def _render_heading(node: Heading, ctx: RenderContext) -> None:
    text = render_inline(node.inline, ctx.refs)
    ctx.emit(f"<h{node.level}>{text}</h{node.level}>\n")


@render_for(ThematicBreak)
def _render_thematic_break(_node: ThematicBreak, ctx: RenderContext) -> None:
    ctx.emit("<hr />\n")


@render_for(CodeBlock)
def _render_code_block(node: CodeBlock, ctx: RenderContext) -> None:
    info = node.info.strip()
    cls = ""
    if info:
        # Only the first whitespace-separated token is used for the
        # ``language-XXX`` class. Anything after the first space is
        # discarded.
        first = info.split(None, 1)[0]
        if first:
            cls = f' class="language-{escape_attr(first)}"'
    body = escape_html(node.text)
    ctx.emit(f"<pre><code{cls}>{body}</code></pre>\n")


@render_for(BlockQuote)
def _render_blockquote(node: BlockQuote, ctx: RenderContext) -> None:
    ctx.emit("<blockquote>\n")
    saved = ctx.tight
    ctx.tight = False
    try:
        for ch in node.children:
            render_node(ch, ctx)
    finally:
        ctx.tight = saved
    ctx.emit("</blockquote>\n")


@render_for(List)
def _render_list(node: List, ctx: RenderContext) -> None:
    if node.ordered:
        attr = "" if node.start == 1 else f' start="{node.start}"'
        ctx.emit(f"<ol{attr}>\n")
    else:
        ctx.emit("<ul>\n")
    saved = ctx.tight
    ctx.tight = node.tight
    try:
        for item in node.items:
            _render_list_item(item, ctx)
    finally:
        ctx.tight = saved
    ctx.emit("</ol>\n" if node.ordered else "</ul>\n")


def _render_list_item(item: ListItem, ctx: RenderContext) -> None:
    if not item.children:
        ctx.emit("<li></li>\n")
        return
    ctx.emit("<li>")
    multi = len(item.children) > 1
    for idx, ch in enumerate(item.children):
        if ctx.tight and isinstance(ch, Paragraph):
            if idx > 0:
                ctx.emit("\n")
            ctx.emit(render_inline(ch.inline, ctx.refs))
        else:
            if idx == 0:
                ctx.emit("\n")
            saved = ctx.tight
            ctx.tight = False
            try:
                render_node(ch, ctx)
            finally:
                ctx.tight = saved
    if ctx.tight and not multi and isinstance(item.children[0], Paragraph):
        ctx.emit("</li>\n")
    else:
        ctx.emit("</li>\n")


@render_for(HTMLBlock)
def _render_html_block(node: HTMLBlock, ctx: RenderContext) -> None:
    ctx.emit(node.raw)
    if not node.raw.endswith("\n"):
        ctx.emit("\n")
