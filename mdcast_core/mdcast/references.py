"""Reference-link definition table.

The table is a :class:`collections.abc.MutableMapping` so that callers
can use the standard Python mapping protocol — ``label in refs``,
``refs[label]``, iteration, ``len(refs)`` — without having to know that
labels are normalised under the hood.

Normalisation:

* Strip leading and trailing ASCII whitespace.
* Collapse internal whitespace runs to a single ASCII space.
* Apply Unicode case-fold (which is what CommonMark prescribes — *not*
  ``str.lower``).

Behaviour: the *first* definition wins. A second ``add`` call for the
same normalised key is silently dropped. This matches the CommonMark
reference renderer used by reference implementations.
"""

from __future__ import annotations

import re
from collections.abc import MutableMapping
from typing import Iterator, Tuple


_WS_RUN = re.compile(r"\s+")


def normalize_label(label: str) -> str:
    return _WS_RUN.sub(" ", label.strip()).casefold()


class ReferenceTable(MutableMapping):
    """Case-insensitive, whitespace-folded reference dictionary."""

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: dict[str, Tuple[str, str]] = {}

    # MutableMapping protocol -----------------------------------------------

    def __getitem__(self, label: str) -> Tuple[str, str]:
        return self._entries[normalize_label(label)]

    def __setitem__(self, label: str, value: Tuple[str, str]) -> None:
        key = normalize_label(label)
        if not key:
            return
        # First-write-wins. Subsequent assignments to the same key are
        # silently dropped; the parser relies on this to implement the
        # "first definition wins" rule without an explicit branch.
        if key in self._entries:
            return
        self._entries[key] = value

    def __delitem__(self, label: str) -> None:
        del self._entries[normalize_label(label)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    # Compatibility helpers used by the parser ------------------------------

    def add(self, label: str, destination: str, title: str) -> None:
        """Convenience wrapper that mirrors the historical ``add`` API."""
        self[label] = (destination, title)

    def get(self, label: str, default=None):  # type: ignore[override]
        return self._entries.get(normalize_label(label), default)
