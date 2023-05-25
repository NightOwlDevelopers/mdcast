"""Block-level Markdown parser.

The parser is built on top of the dispatch registry exposed by
:mod:`mdcast._dispatch`. Each block-type matcher lives as a free
function decorated with :func:`block_handler`; the dispatcher in
:meth:`_BlockParser.run` iterates the registered handlers in priority
order at every cursor position. The first handler that returns
``True`` consumes the matched lines and the loop moves on.

The line cursor itself is exposed as a coroutine-style generator via
:func:`scan_lines`. The parser's helpers mostly read directly from
``self.lines`` for backwards compatibility, but the public
:func:`parse_document` entrypoint kicks off the generator first so
clients (debug tools, e.g.) can hook into the line stream.
"""

from __future__ import annotations

import re
from typing import Generator, Optional

from mdcast._dispatch import BLOCK_HANDLERS, block_handler
from mdcast.ast import (
    BlockQuote,
    CodeBlock,
    Document,
    Heading,
    HTMLBlock,
    List,
    ListItem,
    Node,
    Paragraph,
    ThematicBreak,
)
from mdcast.references import ReferenceTable, normalize_label


_THEMATIC_RE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_ATX_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*(?:#+[ \t]*)?$")
_SETEXT_EQ_RE = re.compile(r"^ {0,3}=+[ \t]*$")
_SETEXT_DASH_RE = re.compile(r"^ {0,3}-+[ \t]*$")
_FENCE_OPEN_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})[ \t]*([^`\n]*?)[ \t]*$")
_BULLET_RE = re.compile(r"^( {0,3})([-+*])([ \t]+(.*))?$")
_ORDERED_RE = re.compile(r"^( {0,3})(\d{1,9})([.)])([ \t]+(.*))?$")
_BLOCKQUOTE_RE = re.compile(r"^ {0,3}>[ \t]?")
_REF_LABEL_RE = re.compile(r"^ {0,3}\[((?:\\.|[^\]\\])+)\]:[ \t]*(.*)$")

_HTML_BLOCK_TYPE1_OPEN = re.compile(
    r"^ {0,3}<(script|pre|style|textarea)(?:[ \t>]|$)", re.IGNORECASE
)
_HTML_BLOCK_TYPE1_CLOSE = re.compile(
    r"</(script|pre|style|textarea)>", re.IGNORECASE
)
_HTML_BLOCK_COMMENT_OPEN = re.compile(r"^ {0,3}<!--")
_HTML_BLOCK_COMMENT_CLOSE = re.compile(r"-->")
_HTML_BLOCK_TAG6_OPEN = re.compile(
    r"^ {0,3}</?"
    r"(address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup"
    r"|dd|details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame"
    r"|frameset|h1|h2|h3|h4|h5|h6|head|header|hr|html|iframe|legend|li|link|main|menu"
    r"|menuitem|nav|noframes|ol|optgroup|option|p|param|section|source|summary|table"
    r"|tbody|td|tfoot|th|thead|title|tr|track|ul)"
    r"(?:[ \t/>]|$)",
    re.IGNORECASE,
)


_PUNCTUATION = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def parse_document(text: str) -> Document:
    refs = ReferenceTable()
    lines = list(scan_lines(text))
    children = _parse_blocks(lines, refs)
    doc = Document(children=children)
    doc._refs = refs  # type: ignore[attr-defined]
    return doc


def scan_lines(text: str) -> Generator[str, Optional[str], None]:
    """A coroutine-style line scanner.

    The generator yields each line of ``text`` in order. Callers may
    use ``send('peek')`` to receive the *next* line without advancing
    the cursor, or ``send(None)`` (or plain ``next()``) to advance.
    Internal cursor state is captured in the generator frame.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        cmd = yield lines[i]
        if cmd == "peek":
            # Peek: don't advance, but yield the next line if one exists.
            yield lines[i + 1] if i + 1 < len(lines) else ""
            continue
        i += 1


def _parse_blocks(lines: list[str], refs: ReferenceTable) -> list[Node]:
    parser = _BlockParser(lines, refs)
    return parser.run()


# ---------------------------------------------------------------------------
# Parser state
# ---------------------------------------------------------------------------


class _BlockParser:
    __slots__ = ("lines", "refs", "pos", "out")

    def __init__(self, lines: list[str], refs: ReferenceTable) -> None:
        self.lines = lines
        self.refs = refs
        self.pos = 0
        self.out: list[Node] = []

    def run(self) -> list[Node]:
        while self.pos < len(self.lines):
            self._step()
        return self.out

    def _step(self) -> None:
        line = self.lines[self.pos]
        if _is_blank(line):
            self.pos += 1
            return
        # Iterate block handlers in priority order. The first one that
        # claims the current line wins.
        for _priority, _name, handler in BLOCK_HANDLERS:
            if handler(self):
                return
        # Fallback: paragraph (always succeeds, consumes at least one line).
        _consume_paragraph(self)

    # ----- helpers used by handlers ----------------------------------------

    def _prev_is_blank_or_start(self) -> bool:
        if self.pos == 0:
            return True
        prev = self.lines[self.pos - 1]
        return _is_blank(prev) or not self.out or isinstance(
            self.out[-1],
            (ThematicBreak, Heading, CodeBlock, HTMLBlock, List, BlockQuote),
        )

    def _is_valid_atx(self, line: str, m: "re.Match[str]") -> bool:
        hashes_end = m.end(1)
        if hashes_end < len(line):
            ch = line[hashes_end]
            if ch not in (" ", "\t"):
                return False
        return True

    def _line_is_blank_or_eof(self, idx: int) -> bool:
        return idx >= len(self.lines) or _is_blank(self.lines[idx])

    def _absorb_ref_definitions(self, text: str) -> str:
        lines = text.split("\n")
        i = 0
        remaining: list[str] = []
        while i < len(lines):
            m = _REF_LABEL_RE.match(lines[i])
            if not m:
                remaining.append(lines[i])
                i += 1
                continue
            label = m.group(1)
            rest_first = m.group(2) or ""
            consumed_extra = 0
            stripped = _skip_ws(rest_first)
            if not stripped and i + 1 < len(lines):
                stripped = _skip_ws(lines[i + 1])
                consumed_extra = 1
            after_dest_text, parsed_dest = _parse_link_destination(stripped)
            if parsed_dest is None:
                remaining.append(lines[i])
                i += 1
                continue
            after_dest = after_dest_text.lstrip(" \t")
            title = ""
            title_consumed_extra = 0
            if after_dest:
                t, after = _try_parse_title(after_dest)
                if t is not None and after.strip() == "":
                    title = t
                elif after_dest.strip() != "":
                    remaining.append(lines[i])
                    i += 1
                    continue
            elif i + 1 + consumed_extra < len(lines):
                nxt = lines[i + 1 + consumed_extra].lstrip(" \t")
                t, after = _try_parse_title(nxt)
                if t is not None and after.strip() == "":
                    title = t
                    title_consumed_extra = 1
            self.refs.add(label, parsed_dest, title)
            i += 1 + consumed_extra + title_consumed_extra
        return "\n".join(remaining).strip()


# ---------------------------------------------------------------------------
# Block handlers (registered into BLOCK_HANDLERS via decorator)
#
# Each handler takes a `_BlockParser` and returns ``True`` if it consumed
# at least one line. The dispatcher in `_BlockParser._step` iterates the
# registry in descending priority order.
# ---------------------------------------------------------------------------


@block_handler(priority=200, name="thematic_break")
def _try_thematic_break(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    if _THEMATIC_RE.match(line):
        parser.out.append(ThematicBreak())
        parser.pos += 1
        return True
    return False


@block_handler(priority=190, name="atx_heading")
def _try_atx_heading(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    m = _ATX_RE.match(line)
    if not m or not parser._is_valid_atx(line, m):
        return False
    level = len(m.group(1))
    text = (m.group(2) or "").strip()
    parser.out.append(Heading(level=level, inline=text))
    parser.pos += 1
    return True


@block_handler(priority=180, name="fenced_code")
def _try_fenced_code(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    m = _FENCE_OPEN_RE.match(line)
    if not m:
        return False
    indent_str = m.group(1)
    fence = m.group(2)
    info = (m.group(3) or "").strip()
    if fence[0] == "`" and "`" in info:
        return False
    indent_n = len(indent_str)
    fence_char = fence[0]
    fence_len = len(fence)
    parser.pos += 1
    text_lines: list[str] = []
    close_re = re.compile(
        r"^ {0,3}(" + re.escape(fence_char) + r"{" + str(fence_len) + r",})[ \t]*$"
    )
    while parser.pos < len(parser.lines):
        next_line = parser.lines[parser.pos]
        if close_re.match(next_line):
            parser.pos += 1
            break
        stripped = _strip_leading_spaces(next_line, indent_n)
        text_lines.append(stripped)
        parser.pos += 1
    text = "\n".join(text_lines)
    if text_lines:
        text += "\n"
    parser.out.append(CodeBlock(info=info, text=text, fenced=True))
    return True


@block_handler(priority=170, name="indented_code")
def _try_indented_code(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    if _indent_count(line) < 4:
        return False
    if not parser._prev_is_blank_or_start():
        return False
    collected: list[str] = []
    trailing_blanks: list[str] = []
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        if _is_blank(line):
            trailing_blanks.append("")
            parser.pos += 1
            continue
        if _indent_count(line) >= 4:
            if trailing_blanks:
                collected.extend(trailing_blanks)
                trailing_blanks = []
            collected.append(_strip_leading_spaces(line, 4))
            parser.pos += 1
            continue
        break
    text = "\n".join(collected) + "\n" if collected else ""
    parser.out.append(CodeBlock(info="", text=text, fenced=False))
    return True


@block_handler(priority=165, name="html_block_type1")
def _try_html_block_type1(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    if not _HTML_BLOCK_TYPE1_OPEN.match(line):
        return False
    collected: list[str] = []
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        collected.append(line)
        parser.pos += 1
        if _HTML_BLOCK_TYPE1_CLOSE.search(line):
            break
    parser.out.append(HTMLBlock(raw="\n".join(collected)))
    return True


@block_handler(priority=164, name="html_block_comment")
def _try_html_block_comment(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    if not _HTML_BLOCK_COMMENT_OPEN.match(line):
        return False
    collected: list[str] = []
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        collected.append(line)
        parser.pos += 1
        if _HTML_BLOCK_COMMENT_CLOSE.search(line):
            break
    parser.out.append(HTMLBlock(raw="\n".join(collected)))
    return True


@block_handler(priority=163, name="html_block_type6")
def _try_html_block_type6(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    if not _HTML_BLOCK_TAG6_OPEN.match(line):
        return False
    collected: list[str] = []
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        if _is_blank(line):
            break
        collected.append(line)
        parser.pos += 1
    parser.out.append(HTMLBlock(raw="\n".join(collected)))
    return True


@block_handler(priority=160, name="blockquote")
def _try_blockquote(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    if not _BLOCKQUOTE_RE.match(line):
        return False
    inner_lines: list[str] = []
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        m = _BLOCKQUOTE_RE.match(line)
        if m:
            inner_lines.append(line[m.end():])
            parser.pos += 1
            continue
        if _is_blank(line):
            break
        if _is_lazy_continuation_for_quote(line):
            inner_lines.append(line)
            parser.pos += 1
            continue
        break
    children = _parse_blocks(inner_lines, parser.refs)
    parser.out.append(BlockQuote(children=children))
    return True


@block_handler(priority=150, name="list")
def _try_list(parser: _BlockParser) -> bool:
    info = _classify_list_marker(parser.lines[parser.pos])
    if not info:
        return False
    return _consume_list(parser, info)


@block_handler(priority=140, name="reference_definition")
def _try_reference_definition(parser: _BlockParser) -> bool:
    line = parser.lines[parser.pos]
    m = _REF_LABEL_RE.match(line)
    if not m:
        return False
    label = m.group(1)
    rest = m.group(2) or ""
    rest, dest = _parse_link_destination(rest)
    if dest is None:
        return False
    rest = rest.lstrip(" \t")
    title = ""
    if rest:
        t, after = _try_parse_title(rest)
        if t is not None and after.strip() == "":
            title = t
        elif rest.strip() != "":
            if parser._line_is_blank_or_eof(parser.pos + 1):
                pass
            else:
                return False
    elif parser.pos + 1 < len(parser.lines):
        nxt = parser.lines[parser.pos + 1]
        t, after = _try_parse_title(nxt.lstrip(" \t"))
        if t is not None and after.strip() == "":
            title = t
            parser.pos += 1
    parser.refs.add(label, dest, title)
    parser.pos += 1
    return True


# ---------------------------------------------------------------------------
# Paragraph fallback (NOT in the registry — invoked by `_step` directly
# when no other handler matches).
# ---------------------------------------------------------------------------


def _consume_paragraph(parser: _BlockParser) -> None:
    text_lines: list[str] = [parser.lines[parser.pos]]
    parser.pos += 1
    setext_level: int | None = None
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        if _is_blank(line):
            break
        if len(text_lines) >= 1:
            if _SETEXT_EQ_RE.match(line) and text_lines[0].strip():
                setext_level = 1
                parser.pos += 1
                break
            if _SETEXT_DASH_RE.match(line) and text_lines[0].strip():
                if _THEMATIC_RE.match(line):
                    if line.lstrip().startswith("-"):
                        setext_level = 2
                        parser.pos += 1
                        break
                else:
                    setext_level = 2
                    parser.pos += 1
                    break
        if _THEMATIC_RE.match(line):
            break
        if _ATX_RE.match(line) and parser._is_valid_atx(line, _ATX_RE.match(line)):
            break
        if _FENCE_OPEN_RE.match(line):
            break
        if _BLOCKQUOTE_RE.match(line):
            break
        if _HTML_BLOCK_TYPE1_OPEN.match(line) or _HTML_BLOCK_TAG6_OPEN.match(line):
            break
        text_lines.append(line)
        parser.pos += 1

    text = "\n".join(s.lstrip() for s in text_lines).strip()
    if setext_level is not None:
        ref_text = parser._absorb_ref_definitions(text)
        if ref_text:
            parser.out.append(Heading(level=setext_level, inline=ref_text))
        return

    text = parser._absorb_ref_definitions(text)
    if text:
        parser.out.append(Paragraph(inline=text))


# ---------------------------------------------------------------------------
# List consumption helpers
# ---------------------------------------------------------------------------


def _consume_list(parser: _BlockParser, first_info: dict) -> bool:
    ordered = first_info["ordered"]
    start = first_info["start"]
    marker_char = first_info["marker_char"]
    items: list[ListItem] = []
    tight = True
    ended_with_blank = False

    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        info = _classify_list_marker(line)
        if not info:
            if _is_blank(line):
                ended_with_blank = True
                parser.pos += 1
                continue
            break
        if info["ordered"] != ordered or info["marker_char"] != marker_char:
            break
        if ended_with_blank:
            tight = False
        item_lines, had_internal_blank = _collect_list_item(parser, info)
        if had_internal_blank:
            tight = False
        children = _parse_blocks(item_lines, parser.refs) if item_lines else []
        items.append(ListItem(children=children))
        ended_with_blank = False

    parser.out.append(List(ordered=ordered, start=start, tight=tight, items=items))
    return True


def _collect_list_item(
    parser: _BlockParser, info: dict
) -> tuple[list[str], bool]:
    body_indent = info["body_indent"]
    first_content = info["content"]
    first_line: list[str] = []
    if first_content:
        first_line.append(first_content)
    parser.pos += 1

    collected: list[str] = list(first_line)
    saw_blank = False
    while parser.pos < len(parser.lines):
        line = parser.lines[parser.pos]
        if _is_blank(line):
            if parser.pos + 1 < len(parser.lines):
                nxt = parser.lines[parser.pos + 1]
                if _is_blank(nxt):
                    break
                nxt_info = _classify_list_marker(nxt)
                if nxt_info and (
                    nxt_info["ordered"] != info["ordered"]
                    or nxt_info["marker_char"] != info["marker_char"]
                ):
                    break
                if _indent_count(nxt) >= body_indent or nxt_info:
                    collected.append("")
                    saw_blank = True
                    parser.pos += 1
                    continue
            break
        nxt_info = _classify_list_marker(line)
        if nxt_info and _indent_count(line) < body_indent:
            break
        if _indent_count(line) >= body_indent:
            collected.append(_strip_leading_spaces(line, body_indent))
            parser.pos += 1
            continue
        if _is_lazy_paragraph_continuation(line):
            collected.append(line.lstrip())
            parser.pos += 1
            continue
        break
    return collected, saw_blank


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def _indent_count(line: str) -> int:
    n = 0
    for ch in line:
        if ch == " ":
            n += 1
        elif ch == "\t":
            n += 4 - (n % 4)
        else:
            break
    return n


def _strip_leading_spaces(line: str, count: int) -> str:
    n = 0
    i = 0
    while i < len(line) and n < count:
        ch = line[i]
        if ch == " ":
            n += 1
            i += 1
        elif ch == "\t":
            step = 4 - (n % 4)
            if n + step > count:
                rem = count - n
                return " " * (step - rem) + line[i + 1 :]
            n += step
            i += 1
        else:
            break
    return line[i:]


def _classify_list_marker(line: str) -> dict | None:
    m = _BULLET_RE.match(line)
    if m:
        indent = len(m.group(1))
        marker = m.group(2)
        content_part = m.group(4) or ""
        after_marker = m.group(3) or ""
        if not after_marker and content_part == "":
            body_indent = indent + 2
        else:
            spaces_after = len(after_marker) - len(after_marker.lstrip(" \t"))
            body_indent = indent + 1 + max(1, min(spaces_after, 4))
        return {
            "ordered": False,
            "start": 1,
            "marker_char": marker,
            "body_indent": body_indent,
            "content": content_part,
            "indent": indent,
        }
    m = _ORDERED_RE.match(line)
    if m:
        indent = len(m.group(1))
        digits = m.group(2)
        marker_char = m.group(3)
        content_part = m.group(5) or ""
        after_marker = m.group(4) or ""
        if not after_marker and content_part == "":
            body_indent = indent + len(digits) + 1 + 1
        else:
            spaces_after = len(after_marker) - len(after_marker.lstrip(" \t"))
            body_indent = indent + len(digits) + 1 + max(1, min(spaces_after, 4))
        return {
            "ordered": True,
            "start": int(digits),
            "marker_char": marker_char,
            "body_indent": body_indent,
            "content": content_part,
            "indent": indent,
        }
    return None


def _is_lazy_paragraph_continuation(line: str) -> bool:
    if _is_blank(line):
        return False
    if _THEMATIC_RE.match(line):
        return False
    if _ATX_RE.match(line):
        return False
    if _FENCE_OPEN_RE.match(line):
        return False
    if _BULLET_RE.match(line) or _ORDERED_RE.match(line):
        return False
    if _BLOCKQUOTE_RE.match(line):
        return False
    return True


def _is_lazy_continuation_for_quote(line: str) -> bool:
    if _is_blank(line):
        return False
    if _THEMATIC_RE.match(line) or _ATX_RE.match(line):
        return False
    if _FENCE_OPEN_RE.match(line):
        return False
    if _BULLET_RE.match(line) or _ORDERED_RE.match(line):
        return False
    return True


def _skip_ws(s: str) -> str:
    return s.lstrip(" \t")


def _parse_link_destination(text: str) -> tuple[str, str | None]:
    if not text:
        return text, None
    if text[0] == "<":
        i = 1
        out: list[str] = []
        while i < len(text):
            ch = text[i]
            if ch == ">":
                return text[i + 1 :], "".join(out)
            if ch == "<" or ch == "\n":
                return text, None
            if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
                out.append(text[i + 1])
                i += 2
                continue
            out.append(ch)
            i += 1
        return text, None
    i = 0
    depth = 0
    out_chars: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
            out_chars.append(text[i + 1])
            i += 2
            continue
        if ch == "(":
            depth += 1
            out_chars.append(ch)
            i += 1
            continue
        if ch == ")":
            if depth == 0:
                break
            depth -= 1
            out_chars.append(ch)
            i += 1
            continue
        if ch == " " or ch == "\t":
            break
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            break
        out_chars.append(ch)
        i += 1
    if not out_chars:
        return text, None
    return text[i:], "".join(out_chars)


def _try_parse_title(text: str) -> tuple[str | None, str]:
    if not text:
        return None, text
    delim = text[0]
    if delim == '"' or delim == "'":
        return _parse_quoted_title(text, delim)
    if delim == "(":
        return _parse_paren_title(text)
    return None, text


def _parse_quoted_title(text: str, delim: str) -> tuple[str | None, str]:
    i = 1
    out: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == delim:
            return "".join(out), text[i + 1 :]
        out.append(ch)
        i += 1
    return None, text


def _parse_paren_title(text: str) -> tuple[str | None, str]:
    i = 1
    out: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == "(":
            return None, text
        if ch == ")":
            return "".join(out), text[i + 1 :]
        out.append(ch)
        i += 1
    return None, text
