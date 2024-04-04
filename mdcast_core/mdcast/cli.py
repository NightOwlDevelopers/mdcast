"""Command-line entry point for mdcast.

The CLI uses a custom :class:`_CliExit` exception to model exit codes —
each control-flow path raises ``_CliExit(code)`` and the outer
:func:`main` catches once and translates that to a process return code.
This avoids early ``return`` paths and makes the deeper helpers
composable: an input-loader can raise from arbitrarily deep without
having to thread an exit code back up the stack.

Input streams are wrapped in a :func:`contextlib.contextmanager` so
that file-handle cleanup (and the stdin special-case) live in one
place.
"""

from __future__ import annotations

import contextlib
import sys
from typing import IO, Iterator, Sequence


class _CliExit(Exception):
    """Carry an integer exit code out of the CLI helpers."""

    __slots__ = ("code",)

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


@contextlib.contextmanager
def _open_input(argv: Sequence[str]) -> Iterator[IO[str]]:
    """Yield the input stream the CLI should read from.

    The single-argument forms ``mdcast`` (no args) and ``mdcast -``
    both read from stdin. ``mdcast PATH`` opens the file, with the
    usual "missing / directory / not utf-8" error paths raising
    :class:`_CliExit`.
    """

    if len(argv) == 0 or (len(argv) == 1 and argv[0] == "-"):
        yield sys.stdin
        return

    if len(argv) > 1:
        sys.stderr.write("mdcast: error: too many arguments\n")
        _print_help(stream=sys.stderr)
        raise _CliExit(2)

    path = argv[0]
    try:
        f = open(path, "r", encoding="utf-8")
    except FileNotFoundError:
        sys.stderr.write(f"mdcast: error: no such file: {path}\n")
        raise _CliExit(1) from None
    except IsADirectoryError:
        sys.stderr.write(f"mdcast: error: is a directory: {path}\n")
        raise _CliExit(1) from None
    except PermissionError:
        sys.stderr.write(f"mdcast: error: permission denied: {path}\n")
        raise _CliExit(1) from None

    try:
        yield f
    except UnicodeDecodeError:
        sys.stderr.write(f"mdcast: error: not valid UTF-8: {path}\n")
        raise _CliExit(1) from None
    finally:
        f.close()


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if argv and argv[0] in ("--version", "-V"):
        from mdcast import __version__

        sys.stdout.write(f"mdcast {__version__}\n")
        return 0

    if argv and argv[0] in ("--help", "-h"):
        _print_help()
        return 0

    from mdcast import render

    try:
        with _open_input(argv) as stream:
            try:
                source_text = stream.read()
            except UnicodeDecodeError:
                # Triggered when a path argument decodes lazily on read.
                # Re-raise so the context manager can produce the right
                # error message.
                raise
    except _CliExit as exc:
        return exc.code

    sys.stdout.write(render(source_text))
    return 0


def _print_help(stream: IO[str] | None = None) -> None:
    if stream is None:
        stream = sys.stdout
    stream.write(
        "Usage: mdcast [FILE]\n"
        "       mdcast -          read from stdin\n"
        "       mdcast --version  print version\n"
        "       mdcast --help     this help\n"
        "\n"
        "Render Markdown from FILE (or stdin) to HTML on stdout.\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
