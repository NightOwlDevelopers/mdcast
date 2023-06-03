"""Inline-content parser and HTML renderer.

The top-level tokenizer walks the input one position at a time and
delegates to a per-character handler bucket. Handlers are registered
via :func:`mdcast._dispatch.inline_token_handler` at import time —
each handler returns either an integer (number of source characters
consumed) or zero (handler declined; fall through to the literal
text path).

Two data structures are central to the parse:

* :class:`_TokenState` — the mutable parsing cursor. Handlers mutate
  ``state.nodes`` and read ``state.text`` / ``state.i``. Methods on
  the state object expose convenience operations (``emit_text``,
  ``advance``).
* :class:`_Delim` — entries on the emphasis-and-bracket delimiter
  stack. ``can_open`` and ``can_close`` are descriptor-backed
  attributes that compute their value lazily from the surrounding
  context characters that were captured at construction time. The
  delimiter stack is consumed by :func:`_process_emphasis` after
  tokenisation to fold ``*``/``_`` runs into ``<em>`` and ``<strong>``
  tags.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from mdcast._dispatch import INLINE_HANDLERS, inline_token_handler
from mdcast.entities import decode_named_entity, decode_numeric_entity
from mdcast.escape import escape_attr, escape_html, normalize_uri
from mdcast.references import ReferenceTable


_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_ASCII_LETTER_DIGIT = re.compile(r"[A-Za-z0-9]")
_AUTOLINK_URI_RE = re.compile(
    r"^<([A-Za-z][A-Za-z0-9+.\-]{1,31}:[^<>\x00-\x20]*)>"
)
_AUTOLINK_EMAIL_RE = re.compile(
    r"^<([A-Za-z0-9.!#$%&'*+/=?^_`{|}~\-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*)>"
)
_HTML_TAG_RE = re.compile(
    r"^<(?:"
    r"[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z_:][A-Za-z0-9_.:\-]*"
    r"(?:\s*=\s*(?:[^\s\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*\s*/?"
    r"|/[A-Za-z][A-Za-z0-9\-]*\s*"
    r"|!--(?:[^-]|-[^-])*-->"
    r"|\?[^?]*\?"
    r"|![A-Z][^>]*"
    r"|!\[CDATA\[[\s\S]*?\]\]"
    r")>"
)
_ENTITY_NAMED_RE = re.compile(r"^&([A-Za-z][A-Za-z0-9]{1,31});")
_ENTITY_DEC_RE = re.compile(r"^&#([0-9]{1,7});")
_ENTITY_HEX_RE = re.compile(r"^&#[xX]([0-9A-Fa-f]{1,6});")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def render_inline(text: str, refs: ReferenceTable) -> str:
    if not text:
        return ""
    state = _TokenState(text, refs)
    state.run()
    _process_emphasis(state.nodes)
    return _stringify(state.nodes)


# ---------------------------------------------------------------------------
# _Delim with descriptor-backed flank flags
# ---------------------------------------------------------------------------


class _FlankDescriptor:
    """Descriptor: lazily compute a boolean flank classification.

    ``which`` is either ``"open"`` or ``"close"``. The descriptor
    consults the owner's stored ``char``, ``prev_char``, and
    ``next_char`` to return the answer. Because the flag depends on
    ``char``, a single delimiter instance can flip its classification
    if its character is mutated — a property the parser relies on
    when it reclassifies a bracket delimiter as inactive.
    """

    __slots__ = ("which",)

    def __init__(self, which: str) -> None:
        self.which = which

    def __get__(self, instance, owner):  # type: ignore[no-untyped-def]
        if instance is None:
            return self
        prev_char = instance.prev_char
        next_char = instance.next_char
        ch = instance.char
        if ch == "[" or ch == "!":
            # Bracket delimiters only ever open; close handling is
            # bespoke (see ``_try_close_bracket``).
            return self.which == "open"
        left_flank = (
            next_char not in (" ", "\t", "\n", "")
            and (
                not _is_unicode_punct(next_char)
                or prev_char in (" ", "\t", "\n", "")
                or _is_unicode_punct(prev_char)
            )
        )
        right_flank = (
            prev_char not in (" ", "\t", "\n", "")
            and (
                not _is_unicode_punct(prev_char)
                or next_char in (" ", "\t", "\n", "")
                or _is_unicode_punct(next_char)
            )
        )
        if ch == "_":
            if self.which == "open":
                return left_flank and (
                    not right_flank or _is_unicode_punct(prev_char)
                )
            return right_flank and (
                not left_flank or _is_unicode_punct(next_char)
            )
        # ``*`` and the other emphasis markers
        return left_flank if self.which == "open" else right_flank


class _Delim:
    __slots__ = (
        "char",
        "count",
        "prev_char",
        "next_char",
        "active",
        "index",
    )

    can_open = _FlankDescriptor("open")
    can_close = _FlankDescriptor("close")

    def __init__(
        self,
        char: str,
        count: int,
        prev_char: str,
        next_char: str,
        index: int,
    ) -> None:
        self.char = char
        self.count = count
        self.prev_char = prev_char
        self.next_char = next_char
        self.active = True
        self.index = index


def _is_unicode_punct(ch: str) -> bool:
    return bool(ch) and ch in _PUNCTUATION


# ---------------------------------------------------------------------------
# Token state — the cursor handlers mutate
# ---------------------------------------------------------------------------


class _TokenState:
    __slots__ = ("text", "i", "n", "nodes", "delims", "refs")

    def __init__(self, text: str, refs: ReferenceTable) -> None:
        self.text = text
        self.i = 0
        self.n = len(text)
        self.nodes: list = []
        self.delims: list[_Delim] = []
        self.refs = refs

    # Cursor helpers -------------------------------------------------------

    def emit_text(self, s: str) -> None:
        if s == "":
            return
        nodes = self.nodes
        if nodes and isinstance(nodes[-1], dict) and nodes[-1].get("type") == "text":
            nodes[-1]["value"] += s
            return
        nodes.append({"type": "text", "value": s})

    def char_at(self, offset: int = 0) -> str:
        pos = self.i + offset
        return self.text[pos] if 0 <= pos < self.n else ""

    # Main loop ------------------------------------------------------------

    def run(self) -> None:
        """Drive the tokenizer.

        For each cursor position we look up the bucket of registered
        handlers for the current character and try them in priority
        order. The first handler that returns a non-zero consumption
        count wins; the rest fall through to the literal-text path.
        """
        while self.i < self.n:
            ch = self.text[self.i]
            handlers = INLINE_HANDLERS.get(ch)
            consumed = 0
            if handlers is not None:
                for _priority, _name, fn in handlers:
                    consumed = fn(self)
                    if consumed > 0:
                        break
            if consumed > 0:
                self.i += consumed
                continue
            self.emit_text(ch)
            self.i += 1


# ---------------------------------------------------------------------------
# Handler functions (registered via decorator at import time)
# ---------------------------------------------------------------------------


@inline_token_handler("\\", priority=100, name="backslash")
def _handle_backslash(state: _TokenState) -> int:
    if state.i + 1 < state.n:
        nxt = state.text[state.i + 1]
        if nxt == "\n":
            state.nodes.append({"type": "hardbreak"})
            return 2
        if nxt in _PUNCTUATION:
            state.emit_text(nxt)
            return 2
    state.emit_text("\\")
    return 1


@inline_token_handler("\n", priority=100, name="newline")
def _handle_newline(state: _TokenState) -> int:
    spaces = 0
    j = len(state.nodes) - 1
    if j >= 0 and isinstance(state.nodes[j], dict) and state.nodes[j].get("type") == "text":
        txt = state.nodes[j]["value"]
        k = len(txt)
        while k > 0 and txt[k - 1] == " ":
            k -= 1
            spaces += 1
        if spaces >= 2:
            state.nodes[j]["value"] = txt[:k]
            state.nodes.append({"type": "hardbreak"})
            return 1
        if spaces > 0:
            state.nodes[j]["value"] = txt[:k]
    state.nodes.append({"type": "softbreak"})
    return 1


@inline_token_handler("`", priority=100, name="codespan")
def _handle_backtick(state: _TokenState) -> int:
    consumed, code = _try_code_span(state.text, state.i)
    if consumed > 0:
        state.nodes.append({"type": "code", "value": code})
        return consumed
    return 0


@inline_token_handler("<", priority=100, name="autolink_or_html")
def _handle_angle_open(state: _TokenState) -> int:
    rest = state.text[state.i :]
    m = _AUTOLINK_URI_RE.match(rest)
    if m:
        state.nodes.append({"type": "autolink", "kind": "uri", "value": m.group(1)})
        return m.end()
    m = _AUTOLINK_EMAIL_RE.match(rest)
    if m:
        state.nodes.append({"type": "autolink", "kind": "email", "value": m.group(1)})
        return m.end()
    m = _HTML_TAG_RE.match(rest)
    if m:
        state.nodes.append({"type": "rawhtml", "value": m.group(0)})
        return m.end()
    return 0


@inline_token_handler("&", priority=100, name="entity")
def _handle_ampersand(state: _TokenState) -> int:
    consumed, decoded = _try_entity(state.text, state.i)
    if consumed > 0:
        state.emit_text(decoded)
        return consumed
    return 0


@inline_token_handler("!", priority=90, name="image_open")
def _handle_image_open(state: _TokenState) -> int:
    if state.i + 1 < state.n and state.text[state.i + 1] == "[":
        prev = state.char_at(-1) or " "
        nxt = state.char_at(2) or " "
        d = _Delim("!", 1, prev, nxt, len(state.nodes))
        state.delims.append(d)
        state.nodes.append({"type": "openbracket", "image": True, "delim": d})
        return 2
    return 0


@inline_token_handler("[", priority=90, name="link_open")
def _handle_link_open(state: _TokenState) -> int:
    prev = state.char_at(-1) or " "
    nxt = state.char_at(1) or " "
    d = _Delim("[", 1, prev, nxt, len(state.nodes))
    state.delims.append(d)
    state.nodes.append({"type": "openbracket", "image": False, "delim": d})
    return 1


@inline_token_handler("]", priority=90, name="link_close")
def _handle_close_bracket(state: _TokenState) -> int:
    consumed = _try_close_bracket(
        state.text, state.i, state.nodes, state.delims, state.refs
    )
    if consumed > 0:
        return consumed
    state.emit_text("]")
    return 1


@inline_token_handler("*_", priority=80, name="emphasis")
def _handle_emphasis(state: _TokenState) -> int:
    text = state.text
    i = state.i
    n = state.n
    ch = text[i]
    j = i
    while j < n and text[j] == ch:
        j += 1
    count = j - i
    prev_char = text[i - 1] if i > 0 else " "
    next_char = text[j] if j < n else " "
    d = _Delim(ch, count, prev_char, next_char, len(state.nodes))
    state.delims.append(d)
    state.nodes.append({"type": "emphasis_delim", "delim": d})
    return j - i


# ---------------------------------------------------------------------------
# Code span / entity / link helpers (unchanged behaviour from previous rev)
# ---------------------------------------------------------------------------


def _try_code_span(text: str, i: int) -> tuple[int, str]:
    n = len(text)
    start = i
    while i < n and text[i] == "`":
        i += 1
    fence_len = i - start
    open_end = i
    while i < n:
        if text[i] == "`":
            run = i
            while i < n and text[i] == "`":
                i += 1
            if i - run == fence_len:
                inner = text[open_end:run]
                inner = inner.replace("\n", " ")
                if (
                    len(inner) >= 2
                    and inner.startswith(" ")
                    and inner.endswith(" ")
                    and inner.strip()
                ):
                    inner = inner[1:-1]
                return i - start, inner
        else:
            i += 1
    return 0, ""


def _try_entity(text: str, i: int) -> tuple[int, str]:
    rest = text[i:]
    m = _ENTITY_HEX_RE.match(rest)
    if m:
        return m.end(), decode_numeric_entity(m.group(1), hex_mode=True)
    m = _ENTITY_DEC_RE.match(rest)
    if m:
        return m.end(), decode_numeric_entity(m.group(1), hex_mode=False)
    m = _ENTITY_NAMED_RE.match(rest)
    if m:
        decoded = decode_named_entity(m.group(1))
        if decoded is not None:
            return m.end(), decoded
    return 0, ""


def _try_close_bracket(
    text: str,
    i: int,
    nodes: list,
    delims: list[_Delim],
    refs: ReferenceTable,
) -> int:
    open_d: Optional[_Delim] = None
    for d in reversed(delims):
        if d.char == "[" or d.char == "!":
            open_d = d
            break
    if open_d is None:
        return 0
    if not open_d.active:
        delims.remove(open_d)
        nodes[open_d.index] = {
            "type": "text",
            "value": "![" if open_d.char == "!" else "[",
        }
        return 0

    rest = text[i + 1 :]
    consumed_after_bracket = 0
    href = None
    title = ""

    if rest.startswith("("):
        parsed = _parse_inline_link_tail(rest)
        if parsed is not None:
            href, title, consumed_after_bracket = parsed

    if href is None and rest.startswith("["):
        end = rest.find("]")
        if end != -1:
            label_text = rest[1:end]
            if label_text.strip() == "":
                ref_label = _slice_inline_text(nodes, open_d.index + 1)
            else:
                ref_label = label_text
            ref_entry = refs.get(ref_label)
            if ref_entry is not None:
                href, title = ref_entry
                consumed_after_bracket = end + 1

    if href is None:
        inner_text = _slice_inline_text(nodes, open_d.index + 1)
        ref_entry = refs.get(inner_text)
        if ref_entry is not None:
            href, title = ref_entry
            consumed_after_bracket = 0

    if href is None:
        delims.remove(open_d)
        nodes[open_d.index] = {
            "type": "text",
            "value": "![" if open_d.char == "!" else "[",
        }
        nodes.append({"type": "text", "value": "]"})
        return 1

    is_image = open_d.char == "!"
    inner = nodes[open_d.index + 1 :]
    del nodes[open_d.index :]
    for d in list(delims):
        if d.index > open_d.index:
            delims.remove(d)
    if not is_image:
        for d in delims:
            if d.char == "[" or d.char == "!":
                d.active = False

    inner_nodes = list(inner)
    _process_emphasis(inner_nodes)
    if is_image:
        alt = _plain_text_of(inner_nodes)
        nodes.append(
            {"type": "image", "alt": alt, "href": href, "title": title}
        )
    else:
        nodes.append(
            {"type": "link_open", "href": href, "title": title}
        )
        nodes.extend(inner_nodes)
        nodes.append({"type": "link_close"})

    return 1 + consumed_after_bracket


def _slice_inline_text(nodes: list, start: int) -> str:
    pieces: list[str] = []
    for node in nodes[start:]:
        if isinstance(node, dict):
            if node.get("type") == "text":
                pieces.append(node["value"])
            elif node.get("type") == "emphasis_delim":
                d = node["delim"]
                pieces.append(d.char * d.count)
    return "".join(pieces)


def _plain_text_of(nodes: list) -> str:
    pieces: list[str] = []
    for node in nodes:
        t = node.get("type") if isinstance(node, dict) else ""
        if t == "text":
            pieces.append(node["value"])
        elif t == "code":
            pieces.append(node["value"])
        elif t == "softbreak" or t == "hardbreak":
            pieces.append("\n")
        elif t == "image":
            pieces.append(node.get("alt", ""))
        elif t in ("link_open", "link_close"):
            continue
        elif t == "autolink":
            pieces.append(node["value"])
        elif t == "rawhtml":
            pieces.append(node["value"])
    return "".join(pieces)


def _parse_inline_link_tail(rest: str) -> tuple[str, str, int] | None:
    if not rest.startswith("("):
        return None
    i = 1
    while i < len(rest) and rest[i] in " \t\n":
        i += 1
    if i >= len(rest):
        return None
    if rest[i] == ")":
        return "", "", i + 1
    after_dest, dest = _parse_dest(rest, i)
    if dest is None:
        return None
    i = after_dest
    while i < len(rest) and rest[i] in " \t\n":
        i += 1
    title = ""
    if i < len(rest) and rest[i] in "\"'(":
        parsed = _parse_title(rest, i)
        if parsed is None:
            return None
        i, title = parsed
        while i < len(rest) and rest[i] in " \t\n":
            i += 1
    if i >= len(rest) or rest[i] != ")":
        return None
    return dest, title, i + 1


def _parse_dest(text: str, start: int) -> tuple[int, str | None]:
    if start >= len(text):
        return start, None
    if text[start] == "<":
        i = start + 1
        out: list[str] = []
        while i < len(text):
            ch = text[i]
            if ch == ">":
                return i + 1, "".join(out)
            if ch == "<" or ch == "\n":
                return start, None
            if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
                out.append(text[i + 1])
                i += 2
                continue
            out.append(ch)
            i += 1
        return start, None
    i = start
    out: list[str] = []
    depth = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == "(":
            depth += 1
            out.append(ch)
            i += 1
            continue
        if ch == ")":
            if depth == 0:
                break
            depth -= 1
            out.append(ch)
            i += 1
            continue
        if ch in " \t\n":
            break
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            break
        out.append(ch)
        i += 1
    if not out:
        return start, None
    return i, "".join(out)


def _parse_title(text: str, start: int) -> tuple[int, str] | None:
    delim = text[start]
    closer = ")" if delim == "(" else delim
    i = start + 1
    out: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in _PUNCTUATION:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == closer:
            return i + 1, "".join(out)
        if delim == "(" and ch == "(":
            return None
        out.append(ch)
        i += 1
    return None


# ---------------------------------------------------------------------------
# Emphasis processing (CommonMark delimiter-run algorithm)
# ---------------------------------------------------------------------------


def _process_emphasis(nodes: list) -> None:
    delim_indices = [
        idx
        for idx, n in enumerate(nodes)
        if isinstance(n, dict) and n.get("type") == "emphasis_delim"
    ]
    delims = [(idx, nodes[idx]["delim"]) for idx in delim_indices]

    i = 0
    while i < len(delims):
        idx_c, closer = delims[i]
        if not closer.can_close or closer.count == 0:
            i += 1
            continue
        j = i - 1
        found = False
        while j >= 0:
            idx_o, opener = delims[j]
            if (
                opener.can_open
                and opener.char == closer.char
                and opener.count > 0
                and not _rule_of_three_blocks(opener, closer)
            ):
                use = 2 if opener.count >= 2 and closer.count >= 2 else 1
                tag = "strong" if use == 2 else "em"
                opener.count -= use
                closer.count -= use
                between_start = idx_o + 1
                between_end = idx_c
                between = nodes[between_start:between_end]
                replacement = [
                    {"type": "html_raw", "value": f"<{tag}>"},
                    *between,
                    {"type": "html_raw", "value": f"</{tag}>"},
                ]
                nodes[between_start:between_end] = replacement
                shift_outer = len(replacement) - (between_end - between_start)
                shift_inner = 1
                delims = [
                    (
                        d_idx
                        + (
                            shift_outer
                            if d_idx >= between_end
                            else (shift_inner if d_idx >= between_start else 0)
                        ),
                        d_obj,
                    )
                    for d_idx, d_obj in delims
                ]
                if opener.count == 0:
                    _remove_node_index(nodes, idx_o, delims)
                if closer.count == 0:
                    closer_idx_new = next(
                        (d_idx for d_idx, d in delims if d is closer), None
                    )
                    if closer_idx_new is not None:
                        _remove_node_index(nodes, closer_idx_new, delims)
                delims = [(d_idx, d) for d_idx, d in delims if d.count > 0]
                found = True
                break
            j -= 1
        if not found:
            i += 1

    for idx, d in delims:
        if d.count > 0:
            nodes[idx] = {"type": "text", "value": d.char * d.count}
        else:
            nodes[idx] = {"type": "text", "value": ""}


def _rule_of_three_blocks(opener: _Delim, closer: _Delim) -> bool:
    if opener.can_open and opener.can_close:
        if (opener.count + closer.count) % 3 == 0 and (
            opener.count % 3 != 0 or closer.count % 3 != 0
        ):
            return True
    if closer.can_open and closer.can_close:
        if (opener.count + closer.count) % 3 == 0 and (
            opener.count % 3 != 0 or closer.count % 3 != 0
        ):
            return True
    return False


def _remove_node_index(nodes: list, idx: int, delims: list) -> None:
    del nodes[idx]
    for k in range(len(delims)):
        d_idx, d = delims[k]
        if d_idx > idx:
            delims[k] = (d_idx - 1, d)
        elif d_idx == idx:
            delims[k] = (-1, d)


# ---------------------------------------------------------------------------
# Stringify the post-processed node stream into HTML
# ---------------------------------------------------------------------------


def _stringify(nodes: list) -> str:
    out: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        t = node.get("type")
        if t == "text":
            out.append(escape_html(node["value"]))
        elif t == "html_raw":
            out.append(node["value"])
        elif t == "code":
            out.append(f"<code>{escape_html(node['value'])}</code>")
        elif t == "softbreak":
            out.append("\n")
        elif t == "hardbreak":
            out.append("<br />\n")
        elif t == "rawhtml":
            out.append(node["value"])
        elif t == "autolink":
            value = node["value"]
            if node["kind"] == "uri":
                href = normalize_uri(value)
            else:
                href = "mailto:" + value
            out.append(f'<a href="{escape_attr(href)}">{escape_html(value)}</a>')
        elif t == "image":
            alt = node.get("alt", "")
            href = normalize_uri(node["href"])
            title = node.get("title", "")
            if title:
                out.append(
                    f'<img src="{escape_attr(href)}" alt="{escape_html(alt)}" title="{escape_attr(title)}" />'
                )
            else:
                out.append(
                    f'<img src="{escape_attr(href)}" alt="{escape_html(alt)}" />'
                )
        elif t == "link_open":
            href = normalize_uri(node["href"])
            title = node.get("title", "")
            if title:
                out.append(
                    f'<a href="{escape_attr(href)}" title="{escape_attr(title)}">'
                )
            else:
                out.append(f'<a href="{escape_attr(href)}">')
        elif t == "link_close":
            out.append("</a>")
        elif t == "emphasis_delim":
            d = node["delim"]
            if d.count > 0:
                out.append(escape_html(d.char * d.count))
        elif t == "openbracket":
            out.append("![" if node.get("image") else "[")
    return "".join(out)
