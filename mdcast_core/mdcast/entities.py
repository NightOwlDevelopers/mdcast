"""Subset of HTML5 named character references.

Only the entries listed below are recognized. Unknown entity names are
left as literal text in the output.
"""

from __future__ import annotations


NAMED_ENTITIES: dict[str, str] = {
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
    "nbsp": "\u00a0",
    "copy": "\u00a9",
    "reg": "\u00ae",
    "trade": "\u2122",
    "hellip": "\u2026",
    "mdash": "\u2014",
    "ndash": "\u2013",
    "lsquo": "\u2018",
    "rsquo": "\u2019",
    "ldquo": "\u201c",
    "rdquo": "\u201d",
    "laquo": "\u00ab",
    "raquo": "\u00bb",
    "deg": "\u00b0",
    "plusmn": "\u00b1",
    "times": "\u00d7",
    "divide": "\u00f7",
    "para": "\u00b6",
    "sect": "\u00a7",
    "middot": "\u00b7",
    "bull": "\u2022",
    "dagger": "\u2020",
    "Dagger": "\u2021",
    "frac12": "\u00bd",
    "frac14": "\u00bc",
    "frac34": "\u00be",
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "Alpha": "\u0391",
    "Beta": "\u0392",
    "pi": "\u03c0",
    "Pi": "\u03a0",
    "sigma": "\u03c3",
    "Sigma": "\u03a3",
    "infin": "\u221e",
    "ne": "\u2260",
    "le": "\u2264",
    "ge": "\u2265",
    "larr": "\u2190",
    "rarr": "\u2192",
    "uarr": "\u2191",
    "darr": "\u2193",
    "harr": "\u2194",
    "check": "\u2713",
    "cross": "\u2717",
    "euro": "\u20ac",
    "pound": "\u00a3",
    "yen": "\u00a5",
    "cent": "\u00a2",
}


def decode_numeric_entity(digits: str, hex_mode: bool) -> str:
    if not digits:
        return ""
    try:
        code = int(digits, 16 if hex_mode else 10)
    except ValueError:
        return ""
    if code == 0 or code > 0x10FFFF:
        return "\ufffd"
    if 0xD800 <= code <= 0xDFFF:
        return "\ufffd"
    return chr(code)


def decode_named_entity(name: str) -> str | None:
    return NAMED_ENTITIES.get(name)
