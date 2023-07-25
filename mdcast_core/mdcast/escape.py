"""HTML escaping and URI normalisation helpers.

The HTML-escape path is built on top of :func:`str.maketrans` and
:meth:`str.translate`; the lookup table is computed once at import time
and then re-used for every escape call. This is faster than the naive
character-by-character branch tower for any non-trivial input.

URI normalisation walks the input character by character because the
percent-encoding rules look at three-character windows and need to
distinguish already-encoded sequences from literal '%' bytes — both
``str.translate`` and a regex-driven pass have edge cases that don't
match the CommonMark normalisation contract.
"""

from __future__ import annotations


# Translation table built at import time. ``str.maketrans`` accepts the
# multi-character substitutions when given a dict mapping ord(ch) -> str.
_HTML_ESCAPE_TABLE = str.maketrans(
    {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
    }
)


def escape_html(text: str) -> str:
    """Escape ``&``, ``<``, ``>``, and ``"``.

    ``'`` (apostrophe) is *not* escaped because the CommonMark reference
    output never uses it inside attribute values; we always emit
    double-quoted attributes.
    """
    return text.translate(_HTML_ESCAPE_TABLE)


def escape_attr(text: str) -> str:
    """Attribute escaping uses the same table as text escaping."""
    return text.translate(_HTML_ESCAPE_TABLE)


# URI-safe characters per the CommonMark normalisation spec.
_URI_PASSTHROUGH = frozenset(
    "-_.~!*'();:@/?#[]+$,="
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
)


def _is_hex_digit(ch: str) -> bool:
    return ("0" <= ch <= "9") or ("a" <= ch <= "f") or ("A" <= ch <= "F")


def normalize_uri(uri: str) -> str:
    """Percent-encode any byte that isn't already in the safe set.

    Already-encoded triplets (``%XX``) are upper-cased and passed
    through unchanged. A literal ``%`` that isn't followed by two hex
    digits is encoded as ``%25``. ``&`` is rewritten to ``&amp;`` so
    the output can drop straight into an HTML attribute.
    """

    out: list[str] = []
    i = 0
    n = len(uri)
    while i < n:
        ch = uri[i]
        if ch == "%":
            if i + 2 < n and _is_hex_digit(uri[i + 1]) and _is_hex_digit(uri[i + 2]):
                out.append(uri[i : i + 3].upper())
                i += 3
                continue
            out.append("%25")
            i += 1
            continue
        if ch == "&":
            out.append("&amp;")
            i += 1
            continue
        if ch in _URI_PASSTHROUGH:
            out.append(ch)
            i += 1
            continue
        for byte in ch.encode("utf-8"):
            out.append("%%%02X" % byte)
        i += 1
    return "".join(out)
