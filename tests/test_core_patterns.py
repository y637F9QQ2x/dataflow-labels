"""Glob matching (checked against the standard library's fnmatch) and name normalization."""

from __future__ import annotations

import fnmatch
import os
import random
import time

import pytest

from dataflow_labels.core.errors import ParseError
from dataflow_labels.core.patterns import (
    MAX_ALTERNATIVE_LENGTH,
    MAX_ALTERNATIVES,
    MAX_PATTERN_LENGTH,
    NamePattern,
    compile_pattern,
    glob_match,
    name_candidates,
    normalize_name,
)


@pytest.mark.parametrize(
    ("pattern", "name", "expected"),
    [
        ("", "", True),
        ("", "a", False),
        ("*", "", True),
        ("*", "anything", True),
        ("?", "", False),
        ("?", "a", True),
        ("?", "ab", False),
        ("a*b", "ab", True),
        ("a*b", "acccb", True),
        ("a*b", "acbd", False),
        ("*a*", "banana", True),
        ("a?c", "abc", True),
        ("a?c", "ac", False),
        ("**", "x", True),
        ("*.dll", "kernel32.dll", True),
        ("CreateProcess?", "CreateProcessW", True),
        ("CreateProcess?", "CreateProcessAsUserW", False),
        ("str*cpy", "strncpy", True),
        ("operator new[]", "operator new[]", True),
        ("a*", "b", False),
        ("*z", "abc", False),
        ("?", "*", True),
        ("a*b*c", "abxbxc", True),
        ("a*b*c", "abxbx", False),
    ],
)
def test_glob_known_answers(pattern, name, expected):
    assert glob_match(pattern, name) is expected
    if "[" not in pattern:
        assert fnmatch.fnmatchcase(name, pattern) is expected


def test_glob_agrees_with_fnmatch_on_random_inputs():
    """fnmatch.fnmatchcase is the reference: same semantics for '*' and '?' without '['."""
    rng = random.Random(42)
    for _ in range(5000):
        pattern = "".join(rng.choice("ab*?") for _ in range(rng.randrange(0, 8)))
        name = "".join(rng.choice("ab*?") for _ in range(rng.randrange(0, 10)))
        assert glob_match(pattern, name) == fnmatch.fnmatchcase(name, pattern), (pattern, name)


def test_glob_has_no_catastrophic_backtracking():
    start = time.perf_counter()
    assert not glob_match("*a" * 40 + "b", "a" * 2000)
    assert glob_match("*a*a*a*a*a*a*a*a*", "a" * 2000)
    # Generous bound: catches catastrophic backtracking, not slow shared CI runners.
    if os.environ.get("DATAFLOW_LABELS_PERF"):  # timing is opt-in: shared CI runners are too slow for fixed budgets
        assert time.perf_counter() - start < 30.0


def _old_glob_match(pattern: str, name: str) -> bool:
    """glob_match of 1.0.0 (a character loop with one backtracking point): the oracle for the segment matcher."""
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


def test_segment_matching_agrees_with_the_old_matcher():
    rng = random.Random(7)
    for _ in range(20_000):
        pattern = "".join(rng.choice("ab*?") for _ in range(rng.randrange(0, 10)))
        name = "".join(rng.choice("ab*?.") for _ in range(rng.randrange(0, 12)))
        assert glob_match(pattern, name) == _old_glob_match(pattern, name), (pattern, name)
        compiled = NamePattern(pattern.replace("|", "") or "x")
        assert compiled.matches_any((name,)) == any(_old_glob_match(alt, name) for alt in compiled.alternatives)


def test_segment_matching_handles_regex_metacharacters_literally():
    assert glob_match("a.b*", "a.bc") and not glob_match("a.b*", "axbc")
    assert glob_match("operator()?*", "operator()(int)") and glob_match("(*)", "(x)")
    assert glob_match("a?c", "a\nc") and glob_match("?", "\n") and not glob_match("??", "\n")
    assert glob_match("x+*$", "x+abc$") and not glob_match("x+*$", "xx")


def test_hostile_alternatives_are_matched_in_linear_time():
    """A 256-character '*a*a*...*b' alternative against 1024 'a's (about 262k steps per name in 1.0.0)."""
    hostile = "*a" * 127 + "*b"
    assert len(hostile) == 256
    pattern = NamePattern("|".join([hostile[:-1] + "c", "*a" * 126 + "*?b", hostile]))
    names = ["a" * 1024, "a" * 1023 + "c", "ab" * 512]
    start = time.perf_counter()
    for _ in range(50):
        assert not pattern.matches(names[0])
        assert pattern.matches(names[1])
        assert pattern.matches(names[2])
    # Generous bound: catches algorithmic regressions, not slow shared CI runners.
    if os.environ.get("DATAFLOW_LABELS_PERF"):  # timing is opt-in: shared CI runners are too slow for fixed budgets
        assert time.perf_counter() - start < 30.0


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("recv", "recv"),
        ("  recv  ", "recv"),
        ("__imp_recv", "recv"),  # MSVC import thunk / IAT symbol
        ("__imp__recv@16", "recv"),  # 32-bit MSVC import of a stdcall function
        ("_imp__recv", "recv"),
        ("_imp_recv", "recv"),
        ("recv@plt", "recv"),  # ELF PLT stub
        ("recv@@GLIBC_2.2.5", "recv"),  # ELF default symbol version
        ("recv@GLIBC_2.2.5", "recv"),  # ELF non-default symbol version
        ("_Sleep@4", "_Sleep"),  # stdcall decoration (leading underscore kept here)
        ("@fastcall_fn@8", "fastcall_fn"),  # fastcall decoration
        ("j_recv", "recv"),  # Binary Ninja thunk name
        ("j___imp_recv", "recv"),
        ("KERNEL32!ReadFile", "ReadFile"),
        ("ws2_32.dll!recv", "recv"),
        ("ReadFile@IAT", "ReadFile"),
        ("__isoc99_scanf", "scanf"),  # glibc C99 scanf aliases
        ("__isoc23_sscanf", "sscanf"),
        ("?foo@@YAXXZ", "?foo@@YAXXZ"),  # MSVC-mangled C++ name left alone
        ("__imp_", "__imp_"),
        ("j_", "j_"),
        ("", ""),
        ("mod!", ""),
    ],
)
def test_normalize_known_decorations(raw, normalized):
    assert normalize_name(raw) == normalized


def test_normalize_handles_non_strings_and_long_names():
    assert normalize_name(None) == ""  # type: ignore[arg-type]
    assert normalize_name(5) == ""  # type: ignore[arg-type]
    assert len(normalize_name("x" * 5000)) == 1024


@pytest.mark.parametrize(
    ("raw", "candidates"),
    [
        ("recv", ("recv",)),
        ("_recv", ("_recv", "recv")),  # Mach-O C symbols carry a leading underscore
        ("__imp_recv", ("__imp_recv", "recv")),
        ("_Sleep@4", ("_Sleep@4", "_Sleep", "Sleep")),
        ("__", ("__",)),
        ("", ()),
        (None, ()),
    ],
)
def test_name_candidates(raw, candidates):
    assert name_candidates(raw) == candidates


def test_name_pattern_parsing():
    pattern = NamePattern(" recv | recvfrom|recv|str**cpy ")
    assert pattern.alternatives == ("recv", "recvfrom", "str*cpy")
    assert pattern.text == " recv | recvfrom|recv|str**cpy "
    assert pattern.matches("__imp_recv") and pattern.matches("recvfrom@plt") and pattern.matches("strncpy")
    assert not pattern.matches("recvmsg") and not pattern.matches("") and not pattern.matches(None)  # type: ignore[arg-type]
    assert pattern.matches_any(("x", "recv")) and not pattern.matches_any(())
    assert compile_pattern("a") == NamePattern("a") and hash(NamePattern("a")) == hash(compile_pattern("a"))
    assert NamePattern("a") != NamePattern("b") and NamePattern("a") != "a"
    assert repr(NamePattern("a|b")) == "NamePattern('a|b')"
    assert NamePattern("*").matches("anything") and not NamePattern("*").matches("")


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "a||b",
        "|a",
        "a|",
        "a\nb",
        "a\x00",
        "x" * (MAX_PATTERN_LENGTH + 1),
        "|".join(["a"] * (MAX_ALTERNATIVES + 1)),
        "y" * (MAX_ALTERNATIVE_LENGTH + 1),
        None,
        5,
        b"recv",
    ],
)
def test_name_pattern_rejects(text):
    with pytest.raises(ParseError):
        NamePattern(text)  # type: ignore[arg-type]


def test_name_pattern_construction_fuzz():
    rng = random.Random(42)
    alphabet = "ab*?| \t\n\x00\x7fé[]@_"
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 12)))
        try:
            pattern = NamePattern(text)
        except ParseError:
            continue
        name = "".join(rng.choice("ab_@") for _ in range(rng.randrange(0, 8)))
        expected = any(fnmatch.fnmatchcase(c, alt) for c in name_candidates(name) for alt in pattern.alternatives if "[" not in alt)
        if not any("[" in alt for alt in pattern.alternatives):
            assert pattern.matches(name) == expected
