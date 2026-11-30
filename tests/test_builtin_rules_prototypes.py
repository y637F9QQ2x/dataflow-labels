"""The built-in rules use the argument positions of the documented prototypes.

Each entry names a function, its documented prototype (so the table can be
checked by eye) and what the built-in rules must do with it.  The test fails
when a rule is missing or uses the wrong position, and when a rule matches a
function in an unexpected position.
"""

from __future__ import annotations

import pytest

from dataflow_labels.core.patterns import name_candidates
from dataflow_labels.core.rules import default_rules

RULES = default_rules()


def _sources(name: str, target: str) -> set[int] | bool:
    candidates = name_candidates(name)
    matched = [rule for rule in RULES.sources if rule.target == target and rule.pattern.matches_any(candidates)]
    if target == "return":
        return bool(matched)
    return {position for rule in matched for position in range(12) if rule.selects(position)}


def _propagation(name: str, count: int) -> tuple[set[int], set[int]]:
    candidates = name_candidates(name)
    sources, destinations = set(), set()
    for rule in RULES.propagators:
        if rule.pattern.matches_any(candidates):
            sources.update(position for position in range(count) if rule.selects_from(position))
            destinations.update(rule.destinations(count))
    return sources, destinations


def _sinks(name: str, count: int) -> dict[str, set[int]]:
    candidates = name_candidates(name)
    result: dict[str, set[int]] = {}
    for rule in RULES.sinks:
        if rule.kind == "call" and rule.pattern.matches_any(candidates):
            result.setdefault(rule.name, set()).update(position for position in range(count) if rule.selects(position))
    return result


# (function, prototype, written argument positions)
ARG_SOURCES = [
    ("recv", "recv(s, buf, len, flags)", {1}),
    ("recvfrom", "recvfrom(s, buf, len, flags, from, fromlen)", {1}),
    ("WSARecv", "WSARecv(s, lpBuffers, count, received, flags, overlapped, completion)", {1}),
    ("SSL_read", "SSL_read(ssl, buf, num)", {1}),
    ("InternetReadFile", "InternetReadFile(hFile, lpBuffer, dwToRead, lpdwRead)", {1}),
    ("read", "read(fd, buf, count)", {1}),
    ("pread64", "pread64(fd, buf, count, offset)", {1}),
    ("ReadFile", "ReadFile(hFile, lpBuffer, nToRead, lpRead, lpOverlapped)", {1}),
    ("NtReadFile", "NtReadFile(FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock, Buffer, Length, ByteOffset, Key)", {5}),
    ("fread", "fread(ptr, size, nmemb, stream)", {0}),
    ("fgets", "fgets(s, size, stream)", {0}),
    ("getline", "getline(&lineptr, &n, stream)", {0}),
    ("gets_s", "gets_s(str, n)", {0}),
    ("GetEnvironmentVariableA", "GetEnvironmentVariableA(lpName, lpBuffer, nSize)", {1}),
    ("getenv_s", "getenv_s(&len, buf, size, name)", {1}),
    ("_dupenv_s", "_dupenv_s(&buf, &len, name)", {0}),
    ("RegQueryValueExW", "RegQueryValueExW(hKey, lpValueName, lpReserved, lpType, lpData, lpcbData)", {4}),
    ("RegGetValueA", "RegGetValueA(hkey, lpSubKey, lpValue, dwFlags, pdwType, pvData, pcbData)", {5}),
    ("RegQueryValueA", "RegQueryValueA(hKey, lpSubKey, lpData, lpcbData)", {2}),
    ("RegEnumValueW", "RegEnumValueW(hKey, dwIndex, lpValueName, lpcchValueName, lpReserved, lpType, lpData, lpcbData)", {2, 6}),
    ("ReadConsoleW", "ReadConsoleW(hConsoleInput, lpBuffer, nToRead, lpRead, pInputControl)", {1}),
    ("GetDlgItemTextA", "GetDlgItemTextA(hDlg, nIDDlgItem, lpString, cchMax)", {2}),
    ("GetWindowTextW", "GetWindowTextW(hWnd, lpString, nMaxCount)", {1}),
    ("scanf", "scanf(format, ...)", set(range(1, 12))),
    ("__isoc99_fscanf", "fscanf(stream, format, ...)", set(range(2, 12))),
]

RETURN_SOURCES = ["recv", "getenv", "_wgetenv", "GetCommandLineW", "fgetc", "getchar", "readline", "getpass", "gets"]

# (function, prototype, argument count, from positions, to positions)
PROPAGATORS = [
    ("strcpy", "strcpy(dest, src)", 2, {1}, {0}),
    ("strncat", "strncat(dest, src, n)", 3, {1}, {0}),
    ("lstrcpynW", "lstrcpynW(lpString1, lpString2, iMaxLength)", 3, {1}, {0}),
    ("memcpy", "memcpy(dest, src, n)", 3, {1}, {0}),
    ("__memcpy_chk", "__memcpy_chk(dest, src, len, destlen)", 4, {1}, {0}),
    ("bcopy", "bcopy(src, dest, n)", 3, {0}, {1}),
    ("strcpy_s", "strcpy_s(dest, destsz, src)", 3, {2}, {0}),
    ("strncpy_s", "strncpy_s(dest, destsz, src, count)", 4, {2}, {0}),
    ("wcscat_s", "wcscat_s(dest, destsz, src)", 3, {2}, {0}),
    ("memcpy_s", "memcpy_s(dest, destsz, src, count)", 4, {2}, {0}),
    ("memmove_s", "memmove_s(dest, destsz, src, count)", 4, {2}, {0}),
    ("StringCchCopyA", "StringCchCopyA(pszDest, cchDest, pszSrc)", 3, {2}, {0}),
    ("StringCbCopyW", "StringCbCopyW(pszDest, cbDest, pszSrc)", 3, {2}, {0}),
    ("StringCchCopyNW", "StringCchCopyNW(pszDest, cchDest, pszSrc, cchToCopy)", 4, {2}, {0}),
    ("StringCchCatA", "StringCchCatA(pszDest, cchDest, pszSrc)", 3, {2}, {0}),
    ("sprintf", "sprintf(str, format, ...)", 6, {1, 2, 3, 4, 5}, {0}),
    ("snprintf", "snprintf(str, size, format, ...)", 6, {2, 3, 4, 5}, {0}),
    ("sprintf_s", "sprintf_s(buffer, sizeOfBuffer, format, ...)", 6, {2, 3, 4, 5}, {0}),
    ("swprintf_s", "swprintf_s(buffer, sizeOfBuffer, format, ...)", 5, {2, 3, 4}, {0}),
    ("_snprintf_s", "_snprintf_s(buffer, sizeOfBuffer, count, format, ...)", 6, {3, 4, 5}, {0}),
    ("StringCchPrintfW", "StringCchPrintfW(pszDest, cchDest, pszFormat, ...)", 5, {2, 3, 4}, {0}),
    ("StringCchPrintfExA", "StringCchPrintfExA(pszDest, cchDest, ppszDestEnd, pcchRemaining, dwFlags, pszFormat, ...)", 7, {5, 6}, {0}),
    ("__sprintf_chk", "__sprintf_chk(s, flag, slen, format, ...)", 6, {3, 4, 5}, {0}),
    ("__snprintf_chk", "__snprintf_chk(s, maxlen, flag, slen, format, ...)", 7, {4, 5, 6}, {0}),
    ("sscanf", "sscanf(str, format, ...)", 5, {0}, {2, 3, 4}),
    ("MultiByteToWideChar", "MultiByteToWideChar(CodePage, dwFlags, lpMultiByteStr, cbMultiByte, lpWideCharStr, cchWideChar)", 6, {2}, {4}),
    ("WideCharToMultiByte", "WideCharToMultiByte(CodePage, dwFlags, lpWideCharStr, cchWideChar, lpMultiByteStr, cbMultiByte, lpDefaultChar, lpUsedDefaultChar)", 8, {2}, {4}),
    ("mbstowcs", "mbstowcs(dest, src, n)", 3, {1}, {0}),
    ("wcstombs_s", "wcstombs_s(pReturnValue, mbstr, sizeInBytes, wcstr, count)", 5, {3}, {1}),
    ("ExpandEnvironmentStringsW", "ExpandEnvironmentStringsW(lpSrc, lpDst, nSize)", 3, {0}, {1}),
]

# (function, prototype, argument count, sink name, checked positions)
SINKS = [
    ("system", "system(command)", 1, "command execution", {0}),
    ("execl", "execl(path, arg, ...)", 5, "command execution", {0, 1, 2, 3, 4}),
    ("execve", "execve(pathname, argv, envp)", 3, "command execution", {0, 1}),
    ("CreateProcessW", "CreateProcessW(lpApplicationName, lpCommandLine, ...)", 10, "command execution", {0, 1}),
    ("CreateProcessAsUserA", "CreateProcessAsUserA(hToken, lpApplicationName, lpCommandLine, ...)", 11, "command execution", {1, 2}),
    ("CreateProcessWithTokenW", "CreateProcessWithTokenW(hToken, dwLogonFlags, lpApplicationName, lpCommandLine, ...)", 9, "command execution", {2, 3}),
    ("CreateProcessWithLogonW", "CreateProcessWithLogonW(lpUsername, lpDomain, lpPassword, dwLogonFlags, lpApplicationName, lpCommandLine, ...)", 11, "command execution", {4, 5}),
    ("ShellExecuteW", "ShellExecuteW(hwnd, lpOperation, lpFile, lpParameters, lpDirectory, nShowCmd)", 6, "command execution", {2, 3}),
    ("printf", "printf(format, ...)", 3, "format string", {0}),
    ("fprintf", "fprintf(stream, format, ...)", 3, "format string", {1}),
    ("syslog", "syslog(priority, format, ...)", 3, "format string", {1}),
    ("snprintf", "snprintf(str, size, format, ...)", 4, "format string", {2}),
    ("sprintf_s", "sprintf_s(buffer, sizeOfBuffer, format, ...)", 4, "format string", {2}),
    ("_snprintf_s", "_snprintf_s(buffer, sizeOfBuffer, count, format, ...)", 5, "format string", {3}),
    ("StringCchPrintfA", "StringCchPrintfA(pszDest, cchDest, pszFormat, ...)", 4, "format string", {2}),
    ("StringCchPrintfExW", "StringCchPrintfExW(pszDest, cchDest, ppszDestEnd, pcchRemaining, dwFlags, pszFormat, ...)", 7, "format string", {5}),
    ("__printf_chk", "__printf_chk(flag, format, ...)", 3, "format string", {1}),
    ("__fprintf_chk", "__fprintf_chk(stream, flag, format, ...)", 4, "format string", {2}),
    ("__sprintf_chk", "__sprintf_chk(s, flag, slen, format, ...)", 5, "format string", {3}),
    ("__snprintf_chk", "__snprintf_chk(s, maxlen, flag, slen, format, ...)", 6, "format string", {4}),
    ("memcpy", "memcpy(dest, src, n)", 3, "copy length", {2}),
    ("memcpy_s", "memcpy_s(dest, destsz, src, count)", 4, "copy length", {3}),
    ("strncpy_s", "strncpy_s(dest, destsz, src, count)", 4, "copy length", {3}),
    ("StringCchCopyNA", "StringCchCopyNA(pszDest, cchDest, pszSrc, cchToCopy)", 4, "copy length", {3}),
    ("strcpy", "strcpy(dest, src)", 2, "unbounded copy", {1}),
    ("sqlite3_exec", "sqlite3_exec(db, sql, callback, arg, errmsg)", 5, "SQL query", {1}),
    ("SQLExecDirectW", "SQLExecDirectW(StatementHandle, StatementText, TextLength)", 3, "SQL query", {1}),
    ("malloc", "malloc(size)", 1, "allocation size", {0}),
    ("HeapAlloc", "HeapAlloc(hHeap, dwFlags, dwBytes)", 3, "allocation size", {2}),
    ("fopen", "fopen(pathname, mode)", 2, "file path", {0}),
    ("openat", "openat(dirfd, pathname, flags)", 3, "file path", {1}),
    ("fopen_s", "fopen_s(pFile, filename, mode)", 3, "file path", {1}),
    ("rename", "rename(oldpath, newpath)", 2, "file path", {0, 1}),
    ("LoadLibraryW", "LoadLibraryW(lpLibFileName)", 1, "library load", {0}),
    ("GetProcAddress", "GetProcAddress(hModule, lpProcName)", 2, "symbol lookup", {1}),
]


@pytest.mark.parametrize(("name", "prototype", "positions"), ARG_SOURCES, ids=[item[0] for item in ARG_SOURCES])
def test_argument_sources(name, prototype, positions):
    assert _sources(name, "args") == positions, prototype


@pytest.mark.parametrize("name", RETURN_SOURCES)
def test_return_sources(name):
    assert _sources(name, "return") is True


@pytest.mark.parametrize(("name", "prototype", "count", "sources", "destinations"), PROPAGATORS, ids=[item[0] for item in PROPAGATORS])
def test_propagators(name, prototype, count, sources, destinations):
    assert _propagation(name, count) == (sources, destinations), prototype


@pytest.mark.parametrize(("name", "prototype", "count", "sink", "positions"), SINKS, ids=[f"{item[0]}-{item[3]}" for item in SINKS])
def test_sinks(name, prototype, count, sink, positions):
    assert _sinks(name, count).get(sink) == positions, prototype


def test_parameter_sources():
    def params(name):
        candidates = name_candidates(name)
        return {(rule.label, position) for rule in RULES.sources if rule.target == "params" and rule.pattern.matches_any(candidates) for position in rule.indices}

    assert params("main") == {("argv", 1), ("environment", 2)}  # main(argc, argv, envp)
    assert params("wWinMain") == {("argv", 2)}  # wWinMain(hInstance, hPrevInstance, lpCmdLine, nShowCmd)


def test_non_call_sinks():
    kinds = {rule.kind: rule.severity for rule in RULES.sinks if rule.kind != "call"}
    assert kinds == {"indirect-call": "high", "indirect-jump": "high", "store-address": "medium"}


def test_secure_variants_are_not_unbounded_copies():
    for name in ("strcpy_s", "StringCchCopyW", "memcpy_s"):
        assert "unbounded copy" not in _sinks(name, 4), name
