"""ByteReader: bounds-checked reads over bytes, bytearray and memoryview (core/bytereader.py)."""

from __future__ import annotations

import random

import pytest

from dataflow_labels.core.bytereader import ByteReader
from dataflow_labels.core.errors import ParseError


def test_byte_reader_reads_in_bounds():
    reader = ByteReader(bytearray(b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10"))
    assert reader.size == 16 and reader.offset == 0 and reader.remaining == 16 and not reader.at_end()
    assert reader.peek(2) == b"\x01\x02" and reader.offset == 0
    assert reader.startswith(b"\x01\x02") and not reader.startswith(b"\x02")
    assert reader.u8() == 1
    assert reader.u16le() == 0x0302
    assert reader.u32le() == 0x07060504
    assert reader.u64le() == 0x0F0E0D0C0B0A0908
    assert reader.remaining == 1 and reader.peek(10) == b"\x10"
    reader.skip(1)
    assert reader.at_end() and reader.rest() == b"" and reader.read(0) == b""
    assert ByteReader(memoryview(b"ab")).rest() == b"ab"


def test_byte_reader_reports_truncation_with_offsets():
    reader = ByteReader(b"\x01\x02\x03")
    reader.skip(2)
    with pytest.raises(ParseError) as info:
        reader.u16le()
    assert info.value.path == "@2" and "truncated" in str(info.value)
    assert reader.offset == 2  # a failed read consumes nothing
    for count in (-1, True, 1.0, "1", None):
        with pytest.raises(ParseError):
            reader.read(count)  # type: ignore[arg-type]
        with pytest.raises(ParseError):
            reader.peek(count)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        reader.startswith("\x01")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ByteReader("text")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        ByteReader(b"").u8()
    with pytest.raises(ParseError):
        ByteReader(b"\x00" * 7).u64le()


def test_byte_reader_fuzz():
    rng = random.Random(42)
    for _ in range(2000):
        reader = ByteReader(bytes(rng.randrange(256) for _ in range(rng.randrange(0, 12))))
        for _ in range(rng.randrange(1, 6)):
            operation = rng.choice(["u8", "u16le", "u32le", "u64le", "read", "skip", "peek", "rest"])
            try:
                if operation in ("read", "skip", "peek"):
                    getattr(reader, operation)(rng.randrange(-2, 10))
                else:
                    getattr(reader, operation)()
            except ParseError:
                pass
            assert 0 <= reader.offset <= reader.size
