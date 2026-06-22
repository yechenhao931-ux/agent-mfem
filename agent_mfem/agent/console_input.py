"""UTF-8 aware terminal line input.

Plain `input()` on macOS edits the line byte-by-byte: pressing Backspace over a
3-byte Chinese character erases a single byte, leaving a corrupted half-char.
(libedit/readline is no better for CJK.) This module reads the line in raw mode
and edits by *character*, so multibyte input deletes correctly.

Falls back to `input()` when stdin is not a TTY (pipes, tests) or on platforms
without termios (Windows).
"""

from __future__ import annotations

import sys
import unicodedata


def _display_cols(c: str) -> int:
    """Terminal columns a character occupies (CJK / fullwidth = 2)."""
    return 2 if unicodedata.east_asian_width(c) in ("W", "F") else 1


def _utf8_len(first_byte: int) -> int:
    """Total byte length of a UTF-8 sequence from its leading byte."""
    if first_byte < 0x80:
        return 1
    if first_byte >> 5 == 0b110:
        return 2
    if first_byte >> 4 == 0b1110:
        return 3
    if first_byte >> 3 == 0b11110:
        return 4
    return 1  # invalid lead byte; treat as 1 so we don't hang


def read_line(prompt: str = "") -> str:
    """Read one line from the terminal with character-wise (CJK-safe) editing."""
    if not sys.stdin.isatty():
        return input(prompt)  # non-interactive: let Python handle it
    try:
        import os
        import select
        import termios
        import tty
    except ImportError:
        return input(prompt)  # no termios (e.g. Windows)

    sys.stdout.write(prompt)
    sys.stdout.flush()

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    chars: list[str] = []
    try:
        tty.setraw(fd)
        while True:
            b = os.read(fd, 1)[0]
            if b in (0x0D, 0x0A):  # Enter
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                break
            if b == 0x03:  # Ctrl-C
                raise KeyboardInterrupt
            if b == 0x04:  # Ctrl-D
                if not chars:
                    raise EOFError
                continue
            if b in (0x7F, 0x08):  # Backspace / Delete — erase one character
                if chars:
                    w = _display_cols(chars.pop())
                    sys.stdout.write("\b" * w + " " * w + "\b" * w)
                    sys.stdout.flush()
                continue
            if b == 0x1B:  # ESC: drain and ignore arrow/function key sequences
                while select.select([fd], [], [], 0.001)[0]:
                    os.read(fd, 1)
                continue
            if b < 0x20:  # other control chars: ignore
                continue
            # printable: assemble the full (possibly multibyte) UTF-8 character
            raw = bytes([b]) + (os.read(fd, _utf8_len(b) - 1) if _utf8_len(b) > 1 else b"")
            try:
                c = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            chars.append(c)
            sys.stdout.write(c)
            sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

    return "".join(chars)
