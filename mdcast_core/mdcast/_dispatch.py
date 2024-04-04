"""Internal plug-in registry used by the block parser, inline parser, and
renderer.

The module exposes three orthogonal pieces of glue:

* ``block_handler`` — a decorator that registers a block-level handler
  with a numeric priority. ``BLOCK_HANDLERS`` is the priority-ordered
  view used by the dispatcher in :mod:`mdcast.blocks`.
* ``inline_token_handler`` — a decorator keyed on the *first byte* of
  the inline token. The inline parser indexes into ``INLINE_HANDLERS``
  by character to find the candidate handler; misses fall through to
  the literal-text path.
* ``render_for`` — a thin wrapper around :func:`functools.singledispatch`
  that exposes a single dispatch surface (``render_node``) plus a
  registration decorator. Each AST node type registers its renderer at
  module-import time.

In addition, ``AutoRegisterMeta`` is the metaclass used by
:mod:`mdcast.ast` to populate ``NODE_REGISTRY`` from class-definition
order. Anything that subclasses ``Node`` lands in the registry without
explicit bookkeeping at the call site.

These pieces only matter for *internal* dispatch — public callers go
through :func:`mdcast.render`.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Tuple


# ---------------------------------------------------------------------------
# Priority-ordered registry shared by block + inline handlers
# ---------------------------------------------------------------------------


class _Registry:
    """A priority-sorted registry that the dispatchers iterate in order.

    Insertion is O(N log N) because we re-sort on every registration; that
    cost only happens at module import. Lookup iteration is O(N) per call,
    which is fine for the small handler counts we deal with here.
    """

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: List[Tuple[int, str, Callable]] = []

    def register(self, priority: int, name: str, fn: Callable) -> Callable:
        self._entries.append((priority, name, fn))
        # Re-sort by descending priority so the dispatcher just iterates.
        self._entries.sort(key=lambda triple: -triple[0])
        return fn

    def __iter__(self) -> Iterable[Tuple[int, str, Callable]]:
        return iter(self._entries)

    def by_name(self, name: str) -> Callable:
        for _, n, fn in self._entries:
            if n == name:
                return fn
        raise KeyError(name)


BLOCK_HANDLERS: _Registry = _Registry()


def block_handler(priority: int, name: str) -> Callable[[Callable], Callable]:
    """Register a block-level handler with the global block dispatcher.

    The decorated callable receives a single ``BlockState`` argument and
    must return either an AST node (match) or ``None`` (no match — let
    the next handler in priority order try). Matching handlers are
    expected to advance the state so the dispatcher does not double-dip.
    """

    def deco(fn: Callable) -> Callable:
        BLOCK_HANDLERS.register(priority, name, fn)
        return fn

    return deco


# ---------------------------------------------------------------------------
# Inline-token registry (keyed by first character)
# ---------------------------------------------------------------------------


INLINE_HANDLERS: Dict[str, List[Tuple[int, str, Callable]]] = {}


def inline_token_handler(
    chars: str, priority: int = 0, name: str = ""
) -> Callable[[Callable], Callable]:
    """Register an inline-token handler keyed on the first byte.

    ``chars`` is a string whose individual characters each get the
    handler appended to their bucket. The inline tokenizer looks the
    current character up directly in ``INLINE_HANDLERS`` and tries each
    bucket entry in priority order.
    """

    def deco(fn: Callable) -> Callable:
        for ch in chars:
            bucket = INLINE_HANDLERS.setdefault(ch, [])
            bucket.append((priority, name or fn.__name__, fn))
            bucket.sort(key=lambda triple: -triple[0])
        return fn

    return deco


# ---------------------------------------------------------------------------
# Renderer: thin wrapper around functools.singledispatch
# ---------------------------------------------------------------------------


@functools.singledispatch
def render_node(node: Any, ctx: Any) -> None:
    """Default renderer — fires only for unknown node types.

    Concrete node types register their own implementation via
    :func:`render_for`. The fallback raises so that bugs surface
    immediately rather than silently dropping output.
    """
    raise TypeError(f"no renderer registered for {type(node).__name__}")


def render_for(node_type: type) -> Callable[[Callable], Callable]:
    """Decorator that wires a renderer function into ``render_node``."""

    def deco(fn: Callable) -> Callable:
        render_node.register(node_type, fn)
        return fn

    return deco


# ---------------------------------------------------------------------------
# Auto-registering metaclass for AST nodes
# ---------------------------------------------------------------------------


NODE_REGISTRY: "OrderedDict[str, type]" = OrderedDict()


class AutoRegisterMeta(type):
    """Metaclass that records every concrete subclass in ``NODE_REGISTRY``.

    The base class itself (``Node``) is excluded — only subclasses are
    interesting. The registry preserves definition order which is used by
    debug introspection helpers.
    """

    def __new__(mcs, name, bases, namespace):  # type: ignore[no-untyped-def]
        cls = super().__new__(mcs, name, bases, namespace)
        if bases and any(isinstance(b, AutoRegisterMeta) for b in bases):
            NODE_REGISTRY[name] = cls
        return cls
