"""Validation and behaviour of the core data model."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import random

import pytest

from dataflow_labels.core.errors import DataflowError, ModelError
from dataflow_labels.core.models import (
    EMPTY,
    MAX_ADDRESS,
    MAX_ARGS,
    MAX_OPERANDS,
    MAX_VERSION,
    MEMORY_NAME,
    CallSite,
    Flow,
    FunctionInfo,
    Kind,
    Label,
    LabelSet,
    Program,
    SSADef,
    SSAVar,
    check_int,
    check_text,
    index_defs,
    index_functions,
    is_synthetic_name,
    memory_var,
    short_repr,
)

F = 0x401000
G = 0x402000
RED = Label("network", "red")
BLUE = Label("file", "blue")
GREEN = Label("argv", "green")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


# ------------------------------------------------------------------ errors


def test_error_hierarchy():
    assert issubclass(ModelError, DataflowError)
    assert issubclass(DataflowError, ValueError)
    with pytest.raises(ValueError):
        Label("")


# ------------------------------------------------------------------- Label


@pytest.mark.parametrize("name", ["network", "a", "A1", "user input", "x.y", "a:b/c+d-e_f", "9lives", "x" * 64])
def test_label_names_accepted(name):
    assert Label(name).name == name


@pytest.mark.parametrize(
    "name",
    ["", " a", "a ", "-a", "a" * 65, "a|b", "a<b", "a\nb", "a\x00", "a`b", "a*b", "ünïcode", 5, None, b"net"],
)
def test_label_names_rejected(name):
    with pytest.raises(ModelError):
        Label(name)


@pytest.mark.parametrize(
    ("color", "expected"),
    [("red", "red"), ("RED", "red"), (" Blue ", "blue"), ("#A0b0C0", "#a0b0c0"), ("black", "black")],
)
def test_label_colors_normalized(color, expected):
    assert Label("x", color).color == expected


@pytest.mark.parametrize("color", ["purple", "#12345", "#1234567", "#gggggg", "", 0xFF0000, None, "none"])
def test_label_colors_rejected(color):
    with pytest.raises(ModelError):
        Label("x", color)


def test_label_basics():
    assert str(RED) == "network"
    assert Label("network") == Label("network", "red")
    assert sorted([RED, BLUE, GREEN]) == [GREEN, BLUE, RED]
    assert len({RED, Label("network", "RED")}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        RED.name = "other"  # type: ignore[misc]


# ---------------------------------------------------------------- LabelSet


def test_labelset_construction_and_identity():
    labels = LabelSet([RED, BLUE, RED])
    assert len(labels) == 2
    assert LabelSet(labels) is labels
    assert LabelSet(label for label in [GREEN]) == {GREEN}
    assert LabelSet() == EMPTY == frozenset()
    assert LabelSet({RED}) == frozenset({RED})


@pytest.mark.parametrize("value", ["network", b"x", 5, None, [1], [RED, "x"], object()])
def test_labelset_rejects_non_labels(value):
    with pytest.raises(ModelError):
        LabelSet(value)


def test_labelset_join_meet_and_order():
    a = LabelSet([RED])
    b = LabelSet([BLUE, RED])
    assert a.join() is a
    assert a.join(b, [GREEN]) == {RED, BLUE, GREEN}
    assert isinstance(a.join(b), LabelSet)
    assert b.meet(a) == {RED}
    assert b.meet() is b
    assert a.leq(b) and not b.leq(a)
    assert a.leq([RED, GREEN])
    assert isinstance(a | b, LabelSet) and a | b == b
    assert isinstance(frozenset({GREEN}) | a, LabelSet)
    assert isinstance(b & a, LabelSet) and b & a == a
    assert isinstance(frozenset({RED}) & b, LabelSet)
    assert isinstance(b - a, LabelSet) and b - a == {BLUE}
    assert b.sorted() == (BLUE, RED)
    assert LabelSet([RED, Label("network", "blue"), BLUE]).names() == ("file", "network")
    assert repr(b) == "LabelSet([Label(name='file', color='blue'), Label(name='network', color='red')])"


def test_labelset_operators_reject_non_sets():
    with pytest.raises(TypeError):
        LabelSet([RED]) | [BLUE]  # noqa: B018
    with pytest.raises(TypeError):
        LabelSet([RED]) & 5  # noqa: B018
    with pytest.raises(TypeError):
        LabelSet([RED]) - "x"  # noqa: B018
    with pytest.raises(ModelError):
        LabelSet([RED]) | {"not a label"}  # noqa: B018


def test_labelset_pickle_copy_and_hash():
    labels = LabelSet([RED, BLUE])
    for clone in (pickle.loads(pickle.dumps(labels)), copy.copy(labels), copy.deepcopy(labels)):
        assert clone == labels and isinstance(clone, LabelSet)
    assert hash(labels) == hash(frozenset({RED, BLUE}))


# ------------------------------------------------------------------ SSAVar


def test_ssavar_basics():
    var = SSAVar(F, "rax_1", 3)
    assert str(var) == "rax_1#3"
    assert not var.is_memory
    assert memory_var(F, 2) == SSAVar(F, MEMORY_NAME, 2) and memory_var(F, 2).is_memory
    assert sorted([v("b", 1), v("a", 2), v("a", 1), SSAVar(0, "z", 0)]) == [SSAVar(0, "z", 0), v("a", 1), v("a", 2), v("b", 1)]
    assert SSAVar(MAX_ADDRESS, "x", MAX_VERSION).version == MAX_VERSION
    with pytest.raises(dataclasses.FrozenInstanceError):
        var.version = 4  # type: ignore[misc]


@pytest.mark.parametrize(
    "args",
    [
        (-1, "x", 0),
        (True, "x", 0),
        (MAX_ADDRESS + 1, "x", 0),
        ("0x10", "x", 0),
        (F, "", 0),
        (F, "a\tb", 0),
        (F, "\ud800", 0),
        (F, "x" * 1025, 0),
        (F, 7, 0),
        (F, "x", -1),
        (F, "x", False),
        (F, "x", MAX_VERSION + 1),
        (F, "x", 1.0),
    ],
)
def test_ssavar_rejects(args):
    with pytest.raises(ModelError):
        SSAVar(*args)


# ---------------------------------------------------------------------- Kind


def test_kind_coercion():
    assert Kind.coerce("phi") is Kind.PHI
    assert Kind.coerce(" CALL ") is Kind.CALL
    assert Kind.coerce(Kind.LOAD) is Kind.LOAD
    assert str(Kind.STORE) == "store"
    assert [kind.value for kind in Kind] == ["assign", "phi", "call", "load", "store", "param", "const"]
    for bad in ("move", "", 3, None):
        with pytest.raises(ModelError):
            Kind.coerce(bad)


# -------------------------------------------------------------------- SSADef


def test_ssadef_kinds_and_normalization():
    a, b, c = v("a"), v("b"), v("c")
    assign = SSADef(c, "assign", [a, b], address=0x401004)
    assert assign.kind is Kind.ASSIGN and assign.operands == (a, b) and assign.address == 0x401004
    assert SSADef(c, Kind.PHI, (x for x in [a, b, a])).operands == (a, b, a)
    assert SSADef(c, Kind.ASSIGN).operands == ()
    assert SSADef(a, Kind.CONST).operands == ()
    param = SSADef(v("p", 0), Kind.PARAM, index=2)
    assert param.index == 2 and param.args == ()
    call = SSADef(c, Kind.CALL, [a, b], callee=G, index=0)
    assert call.args == ((a,), (b,))
    from_args = SSADef(c, Kind.CALL, args=[[a, b], [], [a]])
    assert from_args.operands == (a, b) and from_args.args == ((a, b), (), (a,))
    both = SSADef(c, Kind.CALL, [b], args=[[a]])
    assert both.operands == (b,) and both.args == ((a,),)
    assert SSADef(c, Kind.CALL).args == ()
    assert SSADef(c, Kind.LOAD, [a]) == SSADef(c, "load", (a,))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"var": "x", "kind": Kind.ASSIGN},
        {"var": v("x"), "kind": "copy"},
        {"var": v("x"), "kind": Kind.PARAM},
        {"var": v("x"), "kind": Kind.PARAM, "index": 0, "operands": [v("a")]},
        {"var": v("x"), "kind": Kind.CONST, "operands": [v("a")]},
        {"var": v("x"), "kind": Kind.ASSIGN, "args": [[v("a")]]},
        {"var": v("x"), "kind": Kind.PHI, "callee": G},
        {"var": v("x"), "kind": Kind.LOAD, "index": 1},
        {"var": v("x"), "kind": Kind.ASSIGN, "operands": [v("a", func=G)]},
        {"var": v("x"), "kind": Kind.CALL, "args": [[v("a", func=G)]]},
        {"var": v("x"), "kind": Kind.ASSIGN, "operands": "ab"},
        {"var": v("x"), "kind": Kind.ASSIGN, "operands": 5},
        {"var": v("x"), "kind": Kind.ASSIGN, "operands": [None]},
        {"var": v("x"), "kind": Kind.ASSIGN, "address": -5},
        {"var": v("x"), "kind": Kind.CALL, "callee": "0x10"},
        {"var": v("x"), "kind": Kind.PARAM, "index": 1024},
        {"var": v("x"), "kind": Kind.CALL, "args": [[v("a")]] * (MAX_ARGS + 1)},
        {"var": v("x"), "kind": Kind.ASSIGN, "operands": [v("a")] * (MAX_OPERANDS + 1)},
        {"var": v("x"), "kind": Kind.CALL, "args": [5]},
    ],
)
def test_ssadef_rejects(kwargs):
    with pytest.raises(ModelError):
        SSADef(**kwargs)


# ------------------------------------------------------------------ CallSite


def test_callsite_basics():
    a, b, out = v("a"), v("b"), v("out")
    site = CallSite(F, 0x401010, G, "__imp_system", [[a], [a, b]], [out], memory_var(F, 3))
    assert site.args == ((a,), (a, b)) and site.outputs == (out,)
    assert site.arg(1) == (a, b) and site.arg(2) == () and site.arg(-1) == () and site.arg(True) == ()
    plain = CallSite(F, 0x401000)
    assert plain.callee is None and plain.callee_name == "" and plain.memory_out is None
    assert sorted([site, plain], key=CallSite.sort_key) == [plain, site]
    indirect = CallSite(F, 0x401010)
    assert indirect.sort_key() < site.sort_key()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"func": -1, "address": 0},
        {"func": F, "address": "0x1"},
        {"func": F, "address": 0, "callee": -2},
        {"func": F, "address": 0, "callee_name": "a\nb"},
        {"func": F, "address": 0, "callee_name": None},
        {"func": F, "address": 0, "args": [[v("a", func=G)]]},
        {"func": F, "address": 0, "outputs": [v("a", func=G)]},
        {"func": F, "address": 0, "outputs": [v("o")] * 65},
        {"func": F, "address": 0, "memory_out": "mem"},
        {"func": F, "address": 0, "memory_out": memory_var(G, 1)},
        {"func": F, "address": 0, "args": "abc"},
    ],
)
def test_callsite_rejects(kwargs):
    with pytest.raises(ModelError):
        CallSite(**kwargs)


# --------------------------------------------------------- FunctionInfo, Flow


def test_function_info_and_flow():
    info = FunctionInfo(G, "helper", [v("r", func=G)])
    assert info.returns == (v("r", func=G),)
    assert FunctionInfo(G).name == "" and FunctionInfo(G).returns == ()
    with pytest.raises(ModelError):
        FunctionInfo(G, "x", [v("r", func=F)])
    with pytest.raises(ModelError):
        FunctionInfo(G, "bad\x01name")
    with pytest.raises(ModelError):
        FunctionInfo(-1)
    flow = Flow(v("a"), v("b"))
    assert sorted([Flow(v("b"), v("a")), flow]) == [flow, Flow(v("b"), v("a"))]
    with pytest.raises(ModelError):
        Flow(v("a"), v("b", func=G))
    with pytest.raises(ModelError):
        Flow("a", v("b"))  # type: ignore[arg-type]


# ------------------------------------------------------------------- Program


def test_program_indexes_and_sorts():
    a, b = v("a"), v("b")
    defs = [SSADef(b, Kind.ASSIGN, [a], address=0x401004), SSADef(a, Kind.CONST, address=0x401000)]
    site_late = CallSite(F, 0x401020, None, "x")
    site_early = CallSite(F, 0x401010, None, "y")
    program = Program(defs, [FunctionInfo(G), FunctionInfo(F, "main")], [site_late, site_early, site_late])
    assert list(program.defs) == [a, b]
    assert list(program.functions) == [F, G]
    assert program.call_sites == (site_early, site_late)
    assert program.defs_at(0x401004) == (defs[0],)
    assert program.defs_at(0x999) == ()
    with pytest.raises(TypeError):
        program.defs[a] = defs[0]  # type: ignore[index]
    mapped = Program({a: defs[1]}, {F: FunctionInfo(F)})
    assert list(mapped.defs) == [a] and list(mapped.functions) == [F]
    empty = Program()
    assert not empty.defs and not empty.functions and empty.call_sites == ()


def test_program_rejects_inconsistent_input():
    a, b = v("a"), v("b")
    with pytest.raises(ModelError):
        index_defs([SSADef(a, Kind.CONST), SSADef(a, Kind.CONST)])
    with pytest.raises(ModelError):
        index_defs({b: SSADef(a, Kind.CONST)})
    with pytest.raises(ModelError):
        index_defs({"a": SSADef(a, Kind.CONST)})
    with pytest.raises(ModelError):
        index_defs({a: "const"})
    with pytest.raises(ModelError):
        index_defs(["const"])
    with pytest.raises(ModelError):
        index_defs(5)
    with pytest.raises(ModelError):
        index_functions({G: FunctionInfo(F)})
    with pytest.raises(ModelError):
        index_functions({True: FunctionInfo(1)})
    with pytest.raises(ModelError):
        index_functions([FunctionInfo(F), FunctionInfo(F)])
    with pytest.raises(ModelError):
        index_functions(["main"])
    with pytest.raises(ModelError):
        index_functions({F: "main"})
    with pytest.raises(ModelError):
        Program(call_sites=["call"])
    with pytest.raises(ModelError):
        Program(call_sites="call")


# ------------------------------------------------------------------- helpers


def test_helpers():
    assert check_int(5, "x") == 5
    assert check_text("", "x", allow_empty=True) == ""
    assert is_synthetic_name("<mem>") and not is_synthetic_name("mem") and not is_synthetic_name(None)  # type: ignore[arg-type]
    assert short_repr("x" * 500).endswith("...") and len(short_repr("x" * 500)) == 60
    assert short_repr(object()) == "<object>"
    assert short_repr(None) == "None"
    assert len(short_repr(10**5000)) <= 60
    with pytest.raises(ModelError):
        check_int(3, "x", minimum=4)


def test_constructors_only_raise_model_errors_on_random_input():
    rng = random.Random(42)
    junk = [None, True, -1, 0, 1, 2**64, 1.5, "", "x", "a\nb", b"x", [], [1], {}, object(), v("a"), RED, Kind.CALL]
    for _ in range(2000):
        choice = rng.randrange(5)
        args = [rng.choice(junk) for _ in range(rng.randrange(1, 4))]
        try:
            if choice == 0:
                SSAVar(*args)
            elif choice == 1:
                Label(*args[:2])
            elif choice == 2:
                SSADef(*args)
            elif choice == 3:
                CallSite(*args)
            else:
                LabelSet(args[0])
        except ModelError:
            pass
        except TypeError as exc:  # wrong argument *count* is a programming error, not bad data
            assert "argument" in str(exc)
