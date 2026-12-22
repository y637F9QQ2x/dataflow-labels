"""Strict JSON loading, the nesting check and the schema helpers (ByteReader: test_core_bytereader.py)."""

from __future__ import annotations

import json
import os
import random
import re
import time

import pytest

from dataflow_labels.core import jsonutil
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
    if os.environ.get("DATAFLOW_LABELS_PERF"):  # timing is opt-in: shared CI runners are too slow for fixed budgets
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


# ------------------------------------------------------------- nesting check

_OLD_ESCAPE = re.compile(r"\\.", re.DOTALL)
_OLD_STRING = re.compile(r'"[^"]*"')
_OLD_BRACKET = re.compile(r"[\[\]{}]")


def _old_check_depth(text: str, max_depth: int, what: str) -> None:
    """The nesting check of 1.0.0 (two regex passes over the whole text): the oracle for the windowed scan."""
    if text.count("[") + text.count("{") <= max_depth:
        return
    scrubbed = _OLD_STRING.sub("", _OLD_ESCAPE.sub("", text))
    depth = 0
    for match in _OLD_BRACKET.finditer(scrubbed):
        if match.group() in "[{":
            depth += 1
            if depth > max_depth:
                raise ParseError(f"{what} is nested deeper than {max_depth} levels")
        elif depth:
            depth -= 1


def _random_json(rng: random.Random, depth: int = 0):
    kind = rng.randrange(6) if depth < 8 else rng.randrange(3)
    if kind == 0:
        return rng.randrange(-5, 5)
    if kind == 1:
        return "".join(rng.choice('ab"\\[]{}\n/') for _ in range(rng.randrange(0, 6)))
    if kind == 2:
        return rng.choice([None, True, False])
    if kind in (3, 4):
        return [_random_json(rng, depth + 1) for _ in range(rng.randrange(0, 3))]
    return {"".join(rng.choice('k"\\[{') for _ in range(rng.randrange(0, 3))): _random_json(rng, depth + 1) for _ in range(rng.randrange(0, 3))}


def _outcome(check, text: str, limit: int) -> str:
    try:
        check(text, limit, "document")
    except ParseError:
        return "deep"
    return "ok"


@pytest.mark.parametrize("window", [None, 3, 4, 5, 6, 7])
def test_windowed_depth_check_agrees_with_the_old_scrubbing(window, monkeypatch):
    """On JSON text both checks give the same answer, also when escapes, quotes and brackets straddle windows."""
    if window is not None:
        monkeypatch.setattr(jsonutil, "_DEPTH_WINDOW", window)
    rng = random.Random(window or 1)
    for _ in range(4000):
        text = json.dumps(_random_json(rng), ensure_ascii=rng.random() < 0.5)
        limit = rng.randrange(0, 6)
        assert _outcome(jsonutil._check_depth, text, limit) == _outcome(_old_check_depth, text, limit), (text, limit)


@pytest.mark.parametrize("window", [3, 4, 5, 6, 7])
def test_window_boundaries_inside_strings_and_escapes(window, monkeypatch):
    monkeypatch.setattr(jsonutil, "_DEPTH_WINDOW", window)
    for prefix in range(window + 2):
        pad = " " * prefix
        # A backslash at the end of a window escapes the quote that starts the next one.
        assert load_json(pad + '["\\"[[[[", "\\\\", "]]]"]', max_bytes=1000, max_depth=1) == ['"[[[[', "\\", "]]]"]
        with pytest.raises(ParseError, match="nested deeper"):
            load_json(pad + '[["\\\\"], [[1]]]', max_bytes=1000, max_depth=2)
        assert load_json(pad + '[["\\\\"], [[1]]]', max_bytes=1000, max_depth=3) == [["\\"], [[1]]]


def test_load_json_outcomes_match_the_old_check_on_the_fuzz_corpus(monkeypatch):
    """The checks may differ only on text that is not JSON, which load_json rejects either way."""
    rng = random.Random(42)
    alphabet = b'{}[]",:0123456789-+.eEtrufalsn \\u\x00\xff\xc3\xa9'
    corpus = [bytes(rng.choice(alphabet) for _ in range(rng.randrange(0, 40))) for _ in range(3000)]

    def outcomes() -> list:
        result = []
        for data in corpus:
            try:
                result.append(("value", load_json(data, max_bytes=1000, max_depth=4)))
            except ParseError:
                result.append(("error", None))
        return result

    new = outcomes()
    monkeypatch.setattr(jsonutil, "_check_depth", _old_check_depth)
    assert new == outcomes()


def test_no_depth_search_scans_more_than_one_window(monkeypatch):
    """Every regex search of the nesting check is bounded by the window (here 64 characters)."""
    monkeypatch.setattr(jsonutil, "_DEPTH_WINDOW", 64)
    spans = []

    class Recording:
        def __init__(self, pattern):
            self.pattern = pattern

        def search(self, text, start, end):
            spans.append(end - start)
            return self.pattern.search(text, start, end)

    monkeypatch.setattr(jsonutil, "_OUTSIDE", Recording(jsonutil._OUTSIDE))
    monkeypatch.setattr(jsonutil, "_INSIDE", Recording(jsonutil._INSIDE))
    text = json.dumps([{"k": ["x" * 500, "\\" * 300, '"' * 200]}] * 20)
    assert load_json(text, max_bytes=1 << 20, max_depth=4) == json.loads(text)
    assert spans and max(spans) <= 64


@pytest.mark.skipif(os.environ.get("DATAFLOW_LABELS_PERF") != "1", reason="set DATAFLOW_LABELS_PERF=1 to run")
def test_depth_check_on_a_48_mib_snapshot_is_windowed(monkeypatch):
    """Opt-in: a snapshot-sized document is scanned with searches of at most one window each."""
    spans = []

    class Recording:
        def __init__(self, pattern):
            self.pattern = pattern

        def search(self, text, start, end):
            spans.append(end - start)
            return self.pattern.search(text, start, end)

    monkeypatch.setattr(jsonutil, "_OUTSIDE", Recording(jsonutil._OUTSIDE))
    monkeypatch.setattr(jsonutil, "_INSIDE", Recording(jsonutil._INSIDE))
    item = {"comment": "Dataflow Labels: critical sink system " + "x" * 200, "previous": [["a", 1]] * 10}
    text = json.dumps([[item] * 1000] * 200)
    assert len(text) >= 48 << 20
    start = time.perf_counter()
    jsonutil._check_depth(text, 32, "snapshot")
    elapsed = time.perf_counter() - start
    assert spans and max(spans) <= jsonutil._DEPTH_WINDOW
    print(f"depth check of {len(text)} characters: {elapsed:.2f} s in {len(spans)} searches")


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
