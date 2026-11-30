"""Function-name patterns and symbol-name normalization.

A pattern is one or more ``|``-separated glob alternatives.  In a glob ``*``
matches any run of characters (including none), ``?`` matches exactly one
character and every other character matches itself, case-sensitively.  There
are no character classes and no escapes, so matching never needs a regular
expression: :func:`glob_match` runs in ``O(len(pattern) * len(name))`` time in
the worst case and cannot backtrack catastrophically.

Binary symbol names carry platform decorations (``__imp_recv``, ``recv@plt``,
``_recv``, ``recv@@GLIBC_2.2.5``, ``_Sleep@4``, ``j_recv``, ``KERNEL32!ReadFile``).
A pattern matches a name when it matches the raw name, the name without those
decorations (:func:`normalize_name`), or that name without leading underscores.
"""

from __future__ import annotations

import re

from .errors import ParseError

__all__ = [
    "MAX_ALTERNATIVES",
    "MAX_ALTERNATIVE_LENGTH",
    "MAX_PATTERN_LENGTH",
    "NamePattern",
    "compile_pattern",
    "consumes_va_list",
    "glob_match",
    "name_candidates",
    "normalize_name",
]

MAX_PATTERN_LENGTH = 4096
MAX_ALTERNATIVES = 128
MAX_ALTERNATIVE_LENGTH = 256
MAX_MATCH_NAME_LENGTH = 1024

_PREFIXES = ("__imp__", "__imp_", "_imp__", "_imp_", "j_", "__isoc99_", "__isoc23_")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")


def glob_match(pattern: str, name: str) -> bool:
    """``name`` matches the glob ``pattern`` (``*`` and ``?`` wildcards only)."""
    p = n = 0
    star = -1
    resume = 0
    plen, nlen = len(pattern), len(name)
    while n < nlen:
        if p < plen and (pattern[p] == "?" or pattern[p] == name[n]) and pattern[p] != "*":
            p += 1
            n += 1
        elif p < plen and pattern[p] == "*":
            star = p
            resume = n
            p += 1
        elif star >= 0:
            p = star + 1
            resume += 1
            n = resume
        else:
            return False
    while p < plen and pattern[p] == "*":
        p += 1
    return p == plen


def normalize_name(name: str) -> str:
    """``name`` without import, thunk, PLT, symbol-version and stdcall decorations."""
    if not isinstance(name, str):
        return ""
    text = name.strip()[:MAX_MATCH_NAME_LENGTH]
    if "!" in text:
        text = text.rsplit("!", 1)[1]
    if text.startswith("@"):
        text = text[1:]
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if text.startswith(prefix) and len(text) > len(prefix):
                text = text[len(prefix) :]
                changed = True
                break
    if not text.startswith("?"):  # leave MSVC-mangled C++ names alone
        at = text.find("@")
        if at > 0:
            text = text[:at]
    return text


def name_candidates(name: str) -> tuple[str, ...]:
    """The spellings of ``name`` a pattern is matched against (raw first)."""
    if not isinstance(name, str) or not name:
        return ()
    raw = name[:MAX_MATCH_NAME_LENGTH]
    result = [raw]
    base = normalize_name(raw)
    for candidate in (base, base.lstrip("_")):
        if candidate and candidate not in result:
            result.append(candidate)
    return tuple(result)


_VA_NAME = re.compile(
    r"v(?:f|s|sn|as|d|w|fw|sw|snw)?(?:printf|scanf)(?:_s|_l|_chk|_p)*|vsyslog|verrx?|vwarnx?|vsyslog_chk"
)


def consumes_va_list(name: str) -> bool:
    """``name`` looks like a function that takes a ``va_list`` as its last argument.

    That is the ``v`` variant of a printf/scanf/syslog/err/warn function
    (``vsnprintf``, ``__vsnprintf_chk``, ``vsyslog``, ``_vsnwprintf_s``,
    ``wvsprintfA``, ``StringCchVPrintfW``).  A variadic wrapper passes its
    variadic arguments to such a call.
    """
    lowered = normalize_name(name).lstrip("_").lower()
    if _VA_NAME.fullmatch(lowered):
        return True
    return "vprintf" in lowered or "vsprintf" in lowered


class NamePattern:
    """A compiled function-name pattern (see the module documentation)."""

    __slots__ = ("_text", "_alternatives")

    def __init__(self, text: str) -> None:
        if not isinstance(text, str):
            raise ParseError(f"a name pattern must be a string, not {type(text).__name__}")
        if len(text) > MAX_PATTERN_LENGTH:
            raise ParseError(f"name pattern is longer than {MAX_PATTERN_LENGTH} characters")
        if _CONTROL.search(text):
            raise ParseError("name pattern contains control characters")
        parts = text.split("|")
        if len(parts) > MAX_ALTERNATIVES:
            raise ParseError(f"name pattern has more than {MAX_ALTERNATIVES} alternatives")
        alternatives: list[str] = []
        for part in parts:
            part = part.strip()
            if not part:
                raise ParseError(f"empty alternative in name pattern {text[:60]!r}")
            if len(part) > MAX_ALTERNATIVE_LENGTH:
                raise ParseError(f"name pattern alternative is longer than {MAX_ALTERNATIVE_LENGTH} characters")
            while "**" in part:
                part = part.replace("**", "*")
            if part not in alternatives:
                alternatives.append(part)
        self._text = text
        self._alternatives = tuple(alternatives)

    @property
    def text(self) -> str:
        return self._text

    @property
    def alternatives(self) -> tuple[str, ...]:
        return self._alternatives

    def matches(self, name: str) -> bool:
        return self.matches_any(name_candidates(name))

    def matches_any(self, candidates: tuple[str, ...]) -> bool:
        """Match pre-computed :func:`name_candidates` (faster when testing many patterns)."""
        for candidate in candidates:
            for alternative in self._alternatives:
                if glob_match(alternative, candidate):
                    return True
        return False

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NamePattern) and other._text == self._text

    def __hash__(self) -> int:
        return hash(("NamePattern", self._text))

    def __repr__(self) -> str:
        return f"NamePattern({self._text!r})"


def compile_pattern(text: str) -> NamePattern:
    return NamePattern(text)
