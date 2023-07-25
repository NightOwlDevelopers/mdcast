"""AST node definitions.

Every concrete node subclass is auto-registered in
``mdcast._dispatch.NODE_REGISTRY`` via :class:`AutoRegisterMeta`. The
registry is consulted by debug helpers and (indirectly) by the renderer
because :func:`functools.singledispatch` resolves on the runtime class.

Most fields are plain dataclass attributes, but the container nodes
(``Document``, ``BlockQuote``, ``ListItem``) use ``__post_init__`` to
make sure their ``children`` lists are independent (Python's
``default_factory=list`` is fine, but a defensive copy makes the
relationship between parent and child explicit for downstream tooling).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List as _List

from mdcast._dispatch import AutoRegisterMeta


# Combine ``dataclass`` decoration with the auto-register metaclass. Each
# subclass therefore both gets the dataclass-generated __init__ and is
# entered into ``NODE_REGISTRY`` at class-creation time.


class Node(metaclass=AutoRegisterMeta):
    """Abstract base for every AST node.

    The metaclass excludes ``Node`` itself from the registry; only
    concrete subclasses below are recorded.
    """

    __slots__ = ()


@dataclass
class Document(Node):
    children: _List[Node] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Defensive: callers occasionally pass a tuple here, normalise.
        if not isinstance(self.children, list):
            self.children = list(self.children)


@dataclass
class Paragraph(Node):
    inline: str = ""


@dataclass
class Heading(Node):
    level: int = 1
    inline: str = ""

    def __post_init__(self) -> None:
        # Heading levels are clamped to the [1, 6] range. Out-of-range
        # values are silently coerced rather than rejected; the block
        # parser already filters invalid levels but we double-belt here.
        if self.level < 1:
            self.level = 1
        elif self.level > 6:
            self.level = 6


@dataclass
class ThematicBreak(Node):
    pass


@dataclass
class CodeBlock(Node):
    info: str = ""
    text: str = ""
    fenced: bool = False


@dataclass
class BlockQuote(Node):
    children: _List[Node] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.children, list):
            self.children = list(self.children)


@dataclass
class ListItem(Node):
    children: _List[Node] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.children, list):
            self.children = list(self.children)


@dataclass
class List(Node):
    ordered: bool = False
    start: int = 1
    tight: bool = True
    items: _List[ListItem] = field(default_factory=list)


@dataclass
class HTMLBlock(Node):
    raw: str = ""
