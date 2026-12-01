"""Minimal FITS header reading and writing (no external dependency).

Only what the PSRFITS search-mode reader and writer need: 80-character cards in 2880-byte blocks,
string / logical / integer / float values, ``COMMENT`` cards and the ``END`` card.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any, Union

__all__ = ["BLOCK", "format_card", "header_bytes", "parse_value", "read_header"]

BLOCK = 2880
Value = Union[str, bool, int, float, None]


def _fmt_value(v: Value) -> str:
    if isinstance(v, bool):
        return f"{'T' if v else 'F':>20}"
    if isinstance(v, int):
        return f"{v:>20d}"
    if isinstance(v, float):
        s = repr(float(v)).upper()
        if "." not in s and "E" not in s and "N" not in s:
            s += "."
        if len(s) > 20:
            s = f"{v:.13E}"
        return f"{s:>20}"
    if v is None:
        return " " * 20
    s = str(v).replace("'", "''")
    return f"'{s:<8}'"


def format_card(key: str, value: Value = None, comment: str = "") -> bytes:
    """One 80-byte card. ``key="COMMENT"`` writes free text (``value``) without ``=``."""
    key = key.upper()
    if len(key) > 8:
        raise ValueError(f"FITS keyword too long: {key}")
    if key in ("COMMENT", "HISTORY", ""):
        card = f"{key:<8}  {value or ''}"
    else:
        card = f"{key:<8}= {_fmt_value(value)}"
        if comment:
            card += f" / {comment}"
    if len(card) > 80:
        if key in ("COMMENT", "HISTORY", ""):
            card = card[:80]
        else:
            raise ValueError(f"FITS card for {key} longer than 80 characters")
    if not card.isascii():
        raise ValueError("FITS cards must be ASCII")
    return f"{card:<80}".encode("ascii")


def header_bytes(cards: Iterable[tuple[str, Value, str]]) -> bytes:
    """Header from ``(key, value, comment)`` tuples, terminated by ``END`` and padded to 2880 bytes."""
    b = b"".join(format_card(k, v, c) for k, v, c in cards) + f"{'END':<80}".encode()
    return b + b" " * ((-len(b)) % BLOCK)


def parse_value(s: str) -> Value:
    """Parse the value field of a card (columns 11-80), comment stripped."""
    s = s.strip()
    if s.startswith("'"):
        out, i = [], 1
        while i < len(s):
            if s[i] == "'":
                if i + 1 < len(s) and s[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(s[i])
            i += 1
        return "".join(out).rstrip()
    s = s.split("/", 1)[0].strip()
    if s == "T":
        return True
    if s == "F":
        return False
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s.replace("D", "E"))
    except ValueError:
        return s


def read_header(fd: int, offset: int = 0, max_blocks: int = 1000) -> tuple[dict[str, Any], int]:
    """Read one header starting at byte ``offset`` of the open file ``fd``.

    Returns
    -------
    (dict, int)
        Keyword -> value (``COMMENT``/``HISTORY`` dropped) and the byte offset just after the header.
    """
    hdr: dict[str, Any] = {}
    pos = offset
    for _ in range(max_blocks):
        blk = os.pread(fd, BLOCK, pos)
        if len(blk) < BLOCK:
            raise ValueError("truncated FITS header")
        pos += BLOCK
        for i in range(0, BLOCK, 80):
            card = blk[i : i + 80].decode("ascii", errors="replace")
            key = card[:8].strip()
            if key == "END":
                return hdr, pos
            if key in ("", "COMMENT", "HISTORY") or card[8:10] != "= ":
                continue
            hdr[key] = parse_value(card[10:])
    raise ValueError("no END card found")
