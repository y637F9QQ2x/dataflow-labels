"""Bounds-checked reading of untrusted byte buffers."""

from __future__ import annotations

from .errors import ParseError

__all__ = ["ByteReader"]


def _check_count(count: object) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ParseError(f"invalid byte count {count!r}")
    return count


class ByteReader:
    """A cursor over an immutable copy of a byte buffer.

    Every read is bounds-checked and raises :class:`ParseError` (with the byte
    offset as its ``path``) instead of ``IndexError`` or ``struct.error``.
    """

    __slots__ = ("_data", "_pos")

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ParseError(f"expected bytes, not {type(data).__name__}")
        self._data = bytes(data)
        self._pos = 0

    @property
    def size(self) -> int:
        return len(self._data)

    @property
    def offset(self) -> int:
        return self._pos

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    def at_end(self) -> bool:
        return self._pos >= len(self._data)

    def startswith(self, prefix: bytes) -> bool:
        """True when the unread bytes start with ``prefix``."""
        if not isinstance(prefix, (bytes, bytearray)):
            raise ParseError(f"expected a bytes prefix, not {type(prefix).__name__}")
        return self._data.startswith(bytes(prefix), self._pos)

    def peek(self, count: int) -> bytes:
        """Up to ``count`` unread bytes, without consuming them (shorter at the end)."""
        count = _check_count(count)
        return self._data[self._pos : self._pos + count]

    def read(self, count: int) -> bytes:
        """Exactly ``count`` bytes; :class:`ParseError` if fewer remain."""
        count = _check_count(count)
        if count > self.remaining:
            raise ParseError(f"truncated input: {count} bytes needed, {self.remaining} left", f"@{self._pos}")
        start = self._pos
        self._pos += count
        return self._data[start : self._pos]

    def skip(self, count: int) -> None:
        self.read(count)

    def u8(self) -> int:
        return self.read(1)[0]

    def u16le(self) -> int:
        return int.from_bytes(self.read(2), "little")

    def u32le(self) -> int:
        return int.from_bytes(self.read(4), "little")

    def u64le(self) -> int:
        return int.from_bytes(self.read(8), "little")

    def rest(self) -> bytes:
        """Every unread byte (possibly none)."""
        start = self._pos
        self._pos = len(self._data)
        return self._data[start:]
