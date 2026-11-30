"""Test configuration: the fake ``binaryninja`` package must win over any real one."""

from __future__ import annotations

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
FAKE_DIR = os.path.join(TESTS_DIR, "fake_binaryninja")

# Order matters: this runs before any test module imports the plugin.
for _path in (REPO_ROOT, FAKE_DIR):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
for _name in [name for name in sys.modules if name == "binaryninja" or name.startswith("binaryninja.")]:
    del sys.modules[_name]

import binaryninja  # noqa: E402  (the fake, by construction)
import pytest  # noqa: E402

assert getattr(binaryninja, "FAKE", False), "the real binaryninja module was imported"


@pytest.fixture(autouse=True)
def _fresh_fake_api():
    """Every test starts with an empty fake API state."""
    binaryninja.reset()
    yield
    binaryninja.reset()


@pytest.fixture
def bn():
    return binaryninja


MAIN, HELPER = 0x401000, 0x401100
RECV, SYSTEM, PRINTF = 0x403000, 0x403008, 0x403010


def build_sample_view() -> "binaryninja.BinaryView":
    """main(): n = recv(fd, buf, 0x100, 0); system(buf); r = helper(n); printf(r); return r
    helper(arg1): y = arg1 * 2; return y."""
    il = binaryninja.mediumlevelil
    bv = binaryninja.BinaryView(b"\x00" * 0x4000, start=0x400000)
    bv.define_user_symbol(binaryninja.Symbol(binaryninja.SymbolType.ImportAddressSymbol, RECV, "recv", "__imp_recv"))
    bv.define_user_symbol(binaryninja.Symbol(binaryninja.SymbolType.ImportAddressSymbol, SYSTEM, "system", "__imp_system"))
    bv.define_user_symbol(binaryninja.Symbol(binaryninja.SymbolType.ImportAddressSymbol, PRINTF, "printf"))

    def read(var, version):
        return il.var_ssa(il.ssa(var, version))

    arg1, y = il.Variable("arg1"), il.Variable("y")
    bv.add_function(
        HELPER,
        "helper",
        parameter_vars=[arg1],
        instructions=[
            il.set_var(il.ssa(y, 1), il.binary("MLIL_MUL", read(arg1, 0), il.const(2)), address=0x401104),
            il.ret([read(y, 1)], address=0x401108),
        ],
    )
    fd, buf, n, res = il.Variable("fd"), il.Variable("buf"), il.Variable("n"), il.Variable("r")
    bv.add_function(
        MAIN,
        "main",
        instructions=[
            il.call([il.ssa(n, 1)], il.imported(RECV), [read(fd, 0), read(buf, 1), il.const(0x100), il.const(0)], address=0x401004),
            il.call([], il.imported(SYSTEM), [read(buf, 1)], address=0x401008),
            il.call([il.ssa(res, 1)], il.const_ptr(HELPER), [read(n, 1)], address=0x40100C),
            il.call([], il.imported(PRINTF), [read(res, 1)], address=0x401010),
            il.ret([read(res, 1)], address=0x401014),
        ],
    )
    return bv


@pytest.fixture
def sample_view():
    return build_sample_view()
