"""ByteReader, strict JSON loading and the schema helpers."""

from __future__ import annotations

import json
import random
import time

import pytest

from dataflow_labels.core.bytereader import ByteReader
from dataflow_labels.core.errors import ParseError
from dataflow_labels.core.jsonutil import (
    MAX_ADDRESS,
    child,
    decode_text,
    dump_json,
    expect_address,
    expect_bool,
    expect_int,
    expect_list,
    expect_object,
    expect_optional_address,
    expect_str,
    format_address,
    load_json,
)

# ----------------------------------------------------------------- ByteReader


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


# ---------------------------------------------------------------- decode_text


def test_decode_text():
    assert decode_text("abc", max_bytes=3) == "abc"
    assert decode_text("\ufeffabc", max_bytes=10) == "abc"
    assert decode_text(b"\xef\xbb\xbfabc", max_bytes=10) == "abc"
    assert decode_text(bytearray("é".encode()), max_bytes=2) == "é"
    for data, size in (("abcd", 3), ("é" * 2, 3), (b"abcd", 3)):
        with pytest.raises(ParseError):
            decode_text(data, max_bytes=size)
    for data in (b"\xff\xfea\x00", b"\xfe\xff\x00a", b"\xff\xfe\x00\x00a\x00\x00\x00", b"\x00\x00\xfe\xffa", "\ud800", 5, None):
        with pytest.raises(ParseError):
            decode_text(data, max_bytes=100)
    with pytest.raises(ParseError) as info:
        decode_text(b"ab\xffcd", max_bytes=100)
    assert info.value.path == "@2"
    with pytest.raises(ParseError) as info:
        decode_text(b"\xef\xbb\xbfab\xff", max_bytes=100)
    assert info.value.path == "@5"


# ------------------------------------------------------------------ load_json


def test_load_json_accepts_strict_json():
    assert load_json('{"a": [1, -2, true, null, "x"]}', max_bytes=100) == {"a": [1, -2, True, None, "x"]}
    assert load_json(b' "\\u00e9" ', max_bytes=100) == "é"
    assert load_json("1" * 24, max_bytes=100) == int("1" * 24)
    assert load_json("-" + "9" * 24, max_bytes=100) == -int("9" * 24)
    assert load_json('["[[[[[[", "{{{{", "\\"[[[["]', max_bytes=100, max_depth=1) == ["[[[[[[", "{{{{", '"[[[[']


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "{",
        "[1,]",
        "{'a': 1}",
        '{"a": 1, "a": 2}',
        "1.5",
        "1e3",
        "NaN",
        "Infinity",
        "-Infinity",
        "1" * 25,
        "[" * 33 + "]" * 33,
        "{" + '"a":{' * 32 + "}" * 33,
        '"unterminated',
        "[1] [2]",
        "\x00",
    ],
)
def test_load_json_rejects(text):
    with pytest.raises(ParseError):
        load_json(text, max_bytes=10_000)


def test_load_json_error_details():
    with pytest.raises(ParseError) as info:
        load_json('{\n  "a": tru\n}', max_bytes=100, what="rules")
    assert info.value.path == "line 2 column 8" and str(info.value).startswith("line 2 column 8: rules is not valid JSON")
    with pytest.raises(ParseError) as info:
        load_json('{"x": {"k": 1, "k": 2}}', max_bytes=100, what="rules")
    assert "duplicate key 'k'" in str(info.value) and str(info.value).startswith("rules:")
    with pytest.raises(ParseError) as info:
        load_json("[" * 40 + "]" * 40, max_bytes=100, what="rules")
    assert "nested deeper than 32" in str(info.value)


def test_load_json_turns_recursion_into_parse_errors():
    deep = "[" * 100_000 + "]" * 100_000
    with pytest.raises(ParseError):
        load_json(deep, max_bytes=1_000_000, max_depth=1_000_000)


def test_depth_scrubbing_is_linear_on_hostile_input():
    """Escapes and unterminated strings that would make a naive string regex quadratic."""
    start = time.perf_counter()
    for text in ("[" * 40 + '"\\' * 200_000, '["' + "\\\"" * 200_000 + "]" * 40, "[" * 40 + '"' * 200_001, "[" * 40 + '"\\\\' * 100_000):
        with pytest.raises(ParseError):
            load_json(text, max_bytes=2_000_000)
    # Generous bound: catches quadratic regressions, not slow shared CI runners.
    assert time.perf_counter() - start < 30.0


def test_load_json_fuzz():
    rng = random.Random(42)
    alphabet = b'{}[]",:0123456789-+.eEtrufalsn \\u\x00\xff\xc3\xa9'
    for _ in range(3000):
        data = bytes(rng.choice(alphabet) for _ in range(rng.randrange(0, 40)))
        try:
            load_json(data, max_bytes=1000, max_depth=4)
        except ParseError:
            pass


def test_dump_json_is_canonical():
    text = dump_json({"b": 1, "a": ["é", None]})
    assert text == '{\n  "a": [\n    "\\u00e9",\n    null\n  ],\n  "b": 1\n}\n'
    assert json.loads(text) == {"a": ["é", None], "b": 1}
    with pytest.raises(ValueError):
        dump_json(float("nan"))


# ------------------------------------------------------------- schema helpers


def test_expect_object():
    assert expect_object({"a": 1}, "$", required=["a"], optional=["b"]) == {"a": 1}
    with pytest.raises(ParseError) as info:
        expect_object({"a": 1, "c": 2}, "$.x", required=["a"])
    assert info.value.path == "$.x" and "unknown key 'c'" in str(info.value)
    with pytest.raises(ParseError) as info:
        expect_object({}, "$", required=["a"])
    assert "missing key 'a'" in str(info.value)
    with pytest.raises(ParseError) as info:
        expect_object({"k" * 100: 1}, "$")
    assert "..." in str(info.value)
    for value, kind in ((None, "null"), (True, "a boolean"), (1, "an integer"), ("s", "a string"), ([], "an array"), (1.5, "float")):
        with pytest.raises(ParseError) as info:
            expect_object(value, "$")
        assert kind in str(info.value)


def test_expect_list_str_int_bool():
    assert expect_list([1, 2], "$", max_items=2) == [1, 2]
    for value, kwargs in (({}, {"max_items": 1}), ([1, 2], {"max_items": 1}), ([], {"max_items": 1, "min_items": 1})):
        with pytest.raises(ParseError):
            expect_list(value, "$", **kwargs)
    assert expect_str("ab", "$", max_length=2) == "ab"
    assert expect_str("", "$", max_length=2, allow_empty=True) == ""
    assert expect_str("a\nb\tc\r", "$", max_length=10, multiline=True) == "a\nb\tc\r"
    for value, kwargs in ((1, {}), ("", {}), ("abc", {}), ("a\nb", {}), ("a\x00", {"multiline": True}), ("\x1b[31m", {"multiline": True})):
        with pytest.raises(ParseError):
            expect_str(value, "$", max_length=2 if value == "abc" else 10, **kwargs)
    assert expect_int(5, "$", minimum=0, maximum=5) == 5
    for value in (True, 1.0, "1", 6, -1):
        with pytest.raises(ParseError):
            expect_int(value, "$", minimum=0, maximum=5)
    assert expect_bool(False, "$") is False
    for value in (0, "true", None):
        with pytest.raises(ParseError):
            expect_bool(value, "$")


def test_addresses():
    assert expect_address("0x401000", "$") == 0x401000
    assert expect_address("0XFFFFFFFFFFFFFFFF", "$") == MAX_ADDRESS
    assert expect_optional_address(None, "$") is None
    assert expect_optional_address("0x0", "$") == 0
    for value in ("401000", "0x", "0x" + "1" * 17, "0x-1", " 0x1", 4096, None, "0xg"):
        with pytest.raises(ParseError):
            expect_address(value, "$")
    assert format_address(0) == "0x0" and format_address(MAX_ADDRESS) == "0xffffffffffffffff"
    for value in (-1, MAX_ADDRESS + 1, True, "0x1"):
        with pytest.raises(ParseError):
            format_address(value)  # type: ignore[arg-type]
    rng = random.Random(42)
    for _ in range(2000):
        value = rng.randrange(MAX_ADDRESS + 1)
        assert expect_address(format_address(value), "$") == value


def test_child_paths():
    assert child("$", "a") == "$.a"
    assert child("$.a", 3) == "$.a[3]"


def test_unexpected_value_errors_become_parse_errors(monkeypatch):
    from dataflow_labels.core import jsonutil

    def failing_loads(*args, **kwargs):
        raise ValueError("Exceeds the limit for integer string conversion")

    monkeypatch.setattr(jsonutil.json, "loads", failing_loads)
    with pytest.raises(ParseError) as info:
        load_json("[]", max_bytes=10)
    assert "integer string conversion" in str(info.value)
