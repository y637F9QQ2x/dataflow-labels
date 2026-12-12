"""Strict, bounded JSON reading and canonical JSON writing.

``load_json`` accepts ``str`` or bytes, enforces a size cap and a nesting cap
*before* parsing, rejects duplicate keys, floating-point numbers, ``NaN`` and
``Infinity`` and oversized integers, and turns every failure into
:class:`~.errors.ParseError`.  The ``expect_*`` helpers validate the parsed
value against a schema one field at a time, naming the JSON path on error.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from .bytereader import ByteReader
from .errors import ParseError

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "MAX_ADDRESS",
    "child",
    "decode_text",
    "dump_json",
    "expect_address",
    "expect_bool",
    "expect_int",
    "expect_list",
    "expect_object",
    "expect_optional_address",
    "expect_str",
    "format_address",
    "load_json",
]

DEFAULT_MAX_DEPTH = 32
MAX_ADDRESS = (1 << 64) - 1
MAX_INT_DIGITS = 24

_UTF8_BOM = b"\xef\xbb\xbf"
_OTHER_BOMS = (
    (b"\xff\xfe\x00\x00", "UTF-32"),
    (b"\x00\x00\xfe\xff", "UTF-32"),
    (b"\xff\xfe", "UTF-16"),
    (b"\xfe\xff", "UTF-16"),
)
# The nesting check scans the text in windows of this many characters, so no
# single regex call holds the GIL over a whole large document.  Every token it
# looks for is one character long (the character after a backslash is skipped
# through the scan state), so the windows need no overlap.
_DEPTH_WINDOW = 1 << 20
_OUTSIDE = re.compile(r'["\[\]{}]')
_INSIDE = re.compile(r'["\\]')
_ADDRESS = re.compile(r"0[xX][0-9a-fA-F]{1,16}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_CONTROL_MULTILINE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


def child(path: str, key: str | int) -> str:
    """``$.a`` + ``b`` -> ``$.a.b``; ``$.a`` + ``3`` -> ``$.a[3]``."""
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}"


def decode_text(data: Any, *, max_bytes: int, what: str = "document") -> str:
    """Text of ``data`` (``str`` or UTF-8 bytes with an optional BOM), size-capped."""
    if isinstance(data, str):
        if len(data) > max_bytes:
            raise ParseError(f"{what} is larger than {max_bytes} bytes")
        try:
            size = len(data.encode("utf-8"))
        except UnicodeEncodeError:
            raise ParseError(f"{what} contains unpaired surrogate characters") from None
        if size > max_bytes:
            raise ParseError(f"{what} is larger than {max_bytes} bytes")
        text = data
    elif isinstance(data, (bytes, bytearray, memoryview)):
        reader = ByteReader(data)
        if reader.size > max_bytes:
            raise ParseError(f"{what} is larger than {max_bytes} bytes")
        if reader.startswith(_UTF8_BOM):
            reader.skip(len(_UTF8_BOM))
        else:
            for bom, encoding in _OTHER_BOMS:
                if reader.startswith(bom):
                    raise ParseError(f"{what} is {encoding}-encoded; save it as UTF-8")
        start = reader.offset
        body = reader.rest()
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ParseError(f"{what} is not valid UTF-8", f"@{start + exc.start}") from None
    else:
        raise ParseError(f"{what} must be text or bytes, not {type(data).__name__}")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def _check_depth(text: str, max_depth: int, what: str) -> None:
    """Reject ``text`` when its brackets (outside string literals) nest deeper than ``max_depth``.

    A state machine over one-character tokens: outside a string it looks for
    quotes and brackets, inside one for the closing quote and backslashes (the
    escaped character is skipped).  Every regex search covers at most
    :data:`_DEPTH_WINDOW` characters.
    """
    size = len(text)
    window = _DEPTH_WINDOW
    opening = 0
    for start in range(0, size, window):
        opening += text.count("[", start, start + window) + text.count("{", start, start + window)
        if opening > max_depth:
            break
    else:
        return
    position = 0
    depth = 0
    in_string = False
    while position < size:
        end = min(size, position + window)
        match = (_INSIDE if in_string else _OUTSIDE).search(text, position, end)
        if match is None:
            position = end
            continue
        token = match.group()
        position = match.end()
        if in_string:
            if token == "\\":
                position += 1  # the escaped character, whatever it is
            else:
                in_string = False
        elif token == '"':
            in_string = True
        elif token in "[{":
            depth += 1
            if depth > max_depth:
                raise ParseError(f"{what} is nested deeper than {max_depth} levels")
        elif depth:
            depth -= 1


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            shown = key if len(key) <= 40 else key[:37] + "..."
            raise ParseError(f"duplicate key {shown!r}")
        result[key] = value
    return result


def _parse_int(text: str) -> int:
    digits = text[1:] if text.startswith("-") else text
    if len(digits) > MAX_INT_DIGITS:
        raise ParseError(f"integer with more than {MAX_INT_DIGITS} digits")
    return int(text)


def _reject_float(text: str) -> float:
    raise ParseError("floating-point numbers are not allowed")


def _reject_constant(name: str) -> Any:
    raise ParseError(f"{name} is not allowed")


def load_json(data: Any, *, max_bytes: int, max_depth: int = DEFAULT_MAX_DEPTH, what: str = "document") -> Any:
    """Parse ``data`` as strict JSON; every failure is a :class:`ParseError`."""
    text = decode_text(data, max_bytes=max_bytes, what=what)
    _check_depth(text, max_depth, what)
    try:
        return json.loads(
            text,
            object_pairs_hook=_object_pairs,
            parse_int=_parse_int,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except ParseError as exc:
        raise ParseError(f"{what}: {exc.message}", exc.path) from None
    except RecursionError:
        raise ParseError(f"{what} is nested too deeply") from None
    except json.JSONDecodeError as exc:
        raise ParseError(f"{what} is not valid JSON: {exc.msg}", f"line {exc.lineno} column {exc.colno}") from None
    except ValueError as exc:
        raise ParseError(f"{what} is not valid JSON: {str(exc)[:120]}") from None


def dump_json(value: Any) -> str:
    """Canonical JSON text: sorted keys, two-space indent, ASCII only, trailing newline."""
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


# --------------------------------------------------------------------- schema


def expect_object(
    value: Any, path: str, *, required: Iterable[str] = (), optional: Iterable[str] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ParseError(f"expected an object, found {_kind(value)}", path)
    required = tuple(required)
    allowed = set(required) | set(optional)
    for key in value:
        if key not in allowed:
            shown = key if len(key) <= 40 else key[:37] + "..."
            raise ParseError(f"unknown key {shown!r}", path)
    for key in required:
        if key not in value:
            raise ParseError(f"missing key {key!r}", path)
    return value


def expect_list(value: Any, path: str, *, max_items: int, min_items: int = 0) -> list[Any]:
    if not isinstance(value, list):
        raise ParseError(f"expected an array, found {_kind(value)}", path)
    if len(value) > max_items:
        raise ParseError(f"more than {max_items} items", path)
    if len(value) < min_items:
        raise ParseError(f"fewer than {min_items} items", path)
    return value


def expect_str(
    value: Any, path: str, *, max_length: int, allow_empty: bool = False, multiline: bool = False
) -> str:
    if not isinstance(value, str):
        raise ParseError(f"expected a string, found {_kind(value)}", path)
    if not value and not allow_empty:
        raise ParseError("must not be empty", path)
    if len(value) > max_length:
        raise ParseError(f"longer than {max_length} characters", path)
    pattern = _CONTROL_MULTILINE if multiline else _CONTROL
    if pattern.search(value):
        raise ParseError("contains control characters", path)
    return value


def expect_int(value: Any, path: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParseError(f"expected an integer, found {_kind(value)}", path)
    if value < minimum or value > maximum:
        raise ParseError(f"{value} is outside {minimum}..{maximum}", path)
    return value


def expect_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ParseError(f"expected true or false, found {_kind(value)}", path)
    return value


def expect_address(value: Any, path: str) -> int:
    if not isinstance(value, str) or not _ADDRESS.fullmatch(value):
        raise ParseError("expected an address such as \"0x401000\"", path)
    return int(value, 16)


def expect_optional_address(value: Any, path: str) -> int | None:
    if value is None:
        return None
    return expect_address(value, path)


def format_address(value: int) -> str:
    """``0x401000`` (lower-case hex); the inverse of :func:`expect_address`."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_ADDRESS:
        raise ParseError(f"not an address: {value!r}")
    return f"{value:#x}"


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, int):
        return "an integer"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__
