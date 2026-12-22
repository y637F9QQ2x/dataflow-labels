"""bn_adapter against the fake Binary Ninja API: extraction, annotations, metadata."""

from __future__ import annotations

import os
import time

import pytest

import binaryninja as bn
from binaryninja import mediumlevelil as il

from dataflow_labels import bn_adapter as adapter
from dataflow_labels.core.analysis import PlannedAnnotation, analyze, build_snapshot, labeled_variables, plan_annotations
from dataflow_labels.core.errors import DataflowError, ParseError
from dataflow_labels.core.models import MEMORY_NAME, CallSite, Kind, SSAVar, memory_var
from dataflow_labels.core.rules import (
    MAX_MANUAL_BYTES,
    MAX_MANUAL_SOURCES,
    ManualSink,
    ManualSource,
    default_rules,
    dump_manual_sinks,
    dump_manual_sources,
    parse_rules,
)
from dataflow_labels.core.snapshot import Annotation, HighlightSpec, Snapshot, annotation_size

MAIN, HELPER = 0x401000, 0x401100
RECV, SYSTEM, PRINTF = 0x403000, 0x403008, 0x403010


def s(var: il.Variable, version: int) -> il.SSAVariable:
    return il.ssa(var, version)


def r(var: il.Variable, version: int):
    return il.var_ssa(il.ssa(var, version))


def V(name: str, version: int = 1, func: int = MAIN) -> SSAVar:
    return SSAVar(func, name, version)


def M(name: str, func: int = MAIN) -> SSAVar:
    """A synthetic memory variable of the extractor, such as ``<*buf#1 after 0x401004>``."""
    return SSAVar(func, name, 0)


@pytest.fixture
def view(sample_view) -> bn.BinaryView:
    """The sample program of conftest.build_sample_view."""
    return sample_view


# --------------------------------------------------------------------- names


def test_variable_names():
    assert adapter.variable_name(il.Variable("rax")) == "rax"
    assert adapter.variable_name(il.Variable("", identifier=0x2A)) == "var_2a"
    assert adapter.variable_name(il.Variable(None, identifier="x")) == "var"
    assert adapter.variable_name(il.Variable("a\nb\x7f")) == "a?b?"
    assert adapter.variable_name(il.Variable("<mem>")) == "_<mem>"
    long_a = adapter.variable_name(il.Variable("x" * 300))
    long_b = adapter.variable_name(il.Variable("x" * 299 + "y"))
    assert len(long_a) == 200 and long_a != long_b and long_a == adapter.variable_name(il.Variable("x" * 300))

    class Broken:
        identifier = 7

        @property
        def name(self):
            raise RuntimeError("no name")

    assert adapter.variable_name(Broken()) == "var_7"


def test_function_and_symbol_names(view):
    helper = view.get_function_at(HELPER)
    assert adapter.function_name(helper) == "helper"
    assert adapter.symbol_name_at(view, RECV) == "recv"
    assert adapter.symbol_name_at(view, PRINTF) == "printf"
    assert adapter.symbol_name_at(view, 0x999) == ""
    view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403020, "", "", "__imp_x"))
    assert adapter.symbol_name_at(view, 0x403020) == "__imp_x"
    assert adapter.function_names(view, [MAIN, HELPER, MAIN, 0x999]) == {MAIN: "main", HELPER: "helper"}

    class NoSymbol:
        symbol = None
        name = "fallback\tname"

    assert adapter.function_name(NoSymbol()) == "fallback?name"

    class Raising:
        @property
        def symbol(self):
            raise RuntimeError()

        @property
        def name(self):
            raise RuntimeError()

    assert adapter.function_name(Raising()) == ""

    class SymbolOnlyView:
        def get_symbol_at(self, address):
            raise RuntimeError()

        def get_function_at(self, address):
            return NoSymbol() if address == 1 else None

    assert adapter.symbol_name_at(SymbolOnlyView(), 1) == "fallback?name"
    assert adapter.symbol_name_at(SymbolOnlyView(), 2) == ""


# ---------------------------------------------------------------- extraction


def test_extract_sample_program(view):
    program, stats = adapter.extract_program(view)
    assert stats.functions == 2 and stats.total_functions == 2 and stats.instructions == 7
    assert stats.without_il == stats.failed == stats.skipped_instructions == 0
    defs = program.defs
    assert defs[V("n")].kind is Kind.CALL and defs[V("n")].callee == RECV and defs[V("n")].address == 0x401004
    assert defs[V("n")].args == ((V("fd", 0),), (V("buf"),), (), ())
    assert defs[V("r")].callee == HELPER and defs[V("r")].index == 0
    assert defs[V("arg1", 0, HELPER)].kind is Kind.PARAM and defs[V("arg1", 0, HELPER)].index == 0
    assert defs[V("y", 1, HELPER)].kind is Kind.ASSIGN and defs[V("y", 1, HELPER)].operands == (V("arg1", 0, HELPER),)
    assert [(site.address, site.callee_name) for site in program.call_sites] == [
        (0x401004, "recv"),
        (0x401008, "system"),
        (0x40100C, "helper"),
        (0x401010, "printf"),
    ]
    assert program.functions[HELPER].returns == (V("y", 1, HELPER),)
    # main returns r and the memory r points to (printf could have written it).
    assert program.functions[MAIN].returns == (V("r"), M("<*r#1 before 0x401014>")) and program.functions[MAIN].name == "main"
    # recv writes the buffer; system reads what recv wrote (and only that).
    sites = {site.address: site for site in program.call_sites}
    after_recv, before_system = M("<*buf#1 after 0x401004>"), M("<*buf#1 before 0x401008>")
    assert sites[0x401004].writes[1] == (after_recv,) and defs[after_recv].address == 0x401004
    assert sites[0x401008].args == ((V("buf"), before_system),)
    assert defs[before_system].operands == (after_recv,) and defs[before_system].address is None
    assert before_system in program.contents and after_recv not in program.contents


def test_extract_expression_forms():
    bv = bn.BinaryView()
    a, b, c, d, e, hi, lo, f, g, h, k = (il.Variable(name) for name in "a b c d e hi lo f g h k".split())
    bv.add_function(
        MAIN,
        "f",
        instructions=[
            il.set_var(s(a, 1), il.const(5), address=0x10),
            il.set_var(s(b, 1), il.address_of(a), address=0x14),
            il.set_var(s(c, 1), il.float_const(1.5), address=0x18),
            il.set_var_field(s(d, 2), s(d, 1), 4, r(a, 1), address=0x1C),
            il.set_var_split(s(hi, 1), s(lo, 1), il.add(il.var_split(s(e, 1), s(e, 2)), il.var_field(s(f, 1), 2)), address=0x20),
            il.set_var_aliased(s(g, 2), s(g, 1), il.unary("MLIL_ZX", il.var_aliased(s(h, 1))), address=0x24),
            il.phi(s(k, 3), [s(k, 1), s(k, 2), s(k, 1)], address=0x28),
            il.phi(None, [s(k, 1)], address=0x2C),
            il.nop(0x30),
            il.goto(0, 0x34),
        ],
    )
    program, stats = adapter.extract_program(bv)
    defs = program.defs
    assert defs[V("a")].kind is Kind.CONST and defs[V("a")].address == 0x10
    assert defs[V("b")].kind is Kind.CONST  # &a reads no SSA variable
    assert defs[V("c")].kind is Kind.CONST
    assert defs[V("d", 2)].kind is Kind.ASSIGN and defs[V("d", 2)].operands == (V("a"), V("d", 1))
    for name in ("hi", "lo"):
        assert defs[V(name)].operands == (V("e", 1), V("e", 2), V("f"))
    assert defs[V("g", 2)].operands == (V("h"), V("g", 1))
    assert defs[V("k", 3)].kind is Kind.PHI and defs[V("k", 3)].operands == (V("k", 1), V("k", 2))
    assert stats.skipped_instructions == 0 and stats.instructions == 10


def test_extract_loads_and_memory():
    bv = bn.BinaryView()
    p, x, y, q = il.Variable("p"), il.Variable("x"), il.Variable("y"), il.Variable("q")
    instructions = [
        il.set_var(s(x, 1), il.load(il.add(r(p, 0), il.const(8)), 1), address=0x10),
        il.store(r(q, 0), r(x, 1), src_memory=1, dest_memory=2, address=0x14),
        il.mem_phi(3, [1, 2, True, -1], address=0x18),
        il.set_var(s(y, 1), il.load_struct(r(p, 0), 4, 3), address=0x1C),
        il.store_struct(r(q, 0), 8, il.const(0), src_memory=3, dest_memory=4, address=0x20),
        il.mem_phi(None, [1], address=0x24),
    ]
    bv.add_function(MAIN, "f", instructions=instructions)
    plain, _ = adapter.extract_program(bv)
    assert plain.defs[V("x")].kind is Kind.LOAD and plain.defs[V("x")].operands == (V("p", 0),)
    assert not any(var.name == MEMORY_NAME for var in plain.defs)
    tracked, _ = adapter.extract_program(bv, adapter.ExtractOptions(track_memory=True))
    defs = tracked.defs
    assert defs[V("x")].operands == (memory_var(MAIN, 1), V("p", 0))
    assert defs[memory_var(MAIN, 2)].kind is Kind.STORE
    assert defs[memory_var(MAIN, 2)].operands == (V("x"), V("q", 0), memory_var(MAIN, 1))
    assert defs[memory_var(MAIN, 3)].kind is Kind.PHI and defs[memory_var(MAIN, 3)].operands == (memory_var(MAIN, 1), memory_var(MAIN, 2))
    assert defs[V("y")].operands == (memory_var(MAIN, 3), V("p", 0))
    assert defs[memory_var(MAIN, 4)].operands == (V("q", 0), memory_var(MAIN, 3))
    no_address, _ = adapter.extract_program(bv, adapter.ExtractOptions(track_memory=True, address_taint=False))
    assert no_address.defs[V("x")].operands == (memory_var(MAIN, 1),)
    assert no_address.defs[memory_var(MAIN, 2)].operands == (V("x"), memory_var(MAIN, 1))
    neither, _ = adapter.extract_program(bv, adapter.ExtractOptions(address_taint=False))
    assert neither.defs[V("x")].kind is Kind.LOAD and neither.defs[V("x")].operands == ()


def test_extract_call_forms(bn):
    bv = bn.BinaryView()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ExternalSymbol, 0x9000, "ext_fn"))
    target = bv.add_function(0x500000, "callee")
    lo, hi, a, ptr, t1, out, i1 = (il.Variable(name) for name in "lo hi a ptr t1 out i1".split())
    bv.add_function(
        MAIN,
        "f",
        instructions=[
            il.call([s(lo, 1), s(hi, 1), "junk"], il.const_ptr(target.start), [r(a, 1), il.add(r(a, 1), r(ptr, 0))], address=0x10),
            il.call([], il.extern_ptr(0x9000), [], address=0x14),
            il.call([s(out, 1)], r(ptr, 0), [r(a, 1)], address=0x18),
            il.syscall([s(out, 2)], [il.const(60), r(a, 1)], address=0x1C),
            il.call_untyped([s(out, 3)], il.const(0x500000), [r(a, 1)], address=0x20),
            il.call([], il.const(1.5), [], address=0x24),
            il.call([], il.const(-1), [], address=0x28),
            il.intrinsic([s(i1, 1)], "__rdtsc", [r(a, 1)], address=0x2C),
            il.intrinsic([], "__memcpy_u8", [r(ptr, 0), r(a, 1)], address=0x30, dest_memory=5, src_memory=4),
            il.tailcall([], il.const_ptr(target.start), [r(a, 1)], address=0x34),
            il.tailcall([s(t1, 1)], il.const_ptr(target.start), [], address=0x38),
        ],
    )
    program, stats = adapter.extract_program(bv)
    defs = program.defs
    assert defs[V("lo")].index == 0 and defs[V("hi")].index == 1 and defs[V("lo")].callee == 0x500000
    assert defs[V("lo")].args == ((V("a"),), (V("a"), V("ptr", 0)))
    assert defs[V("out")].callee is None and defs[V("out", 2)].callee is None
    # The call at 0x10 may have written what a points to, so later uses of a read that memory too.
    assert defs[V("out", 3)].callee == 0x500000 and defs[V("out", 3)].args == ((V("a"), M("<*a#1 before 0x20>")),)
    assert defs[V("i1")].kind is Kind.ASSIGN and defs[V("i1")].operands == (V("a"), M("<*a#1 before 0x2c>"))
    sites = {site.address: site for site in program.call_sites if site.is_call}
    pseudo = {(site.kind, site.address): site for site in program.call_sites if not site.is_call}
    assert sites[0x10].callee_name == "callee" and sites[0x10].outputs == (V("lo"), V("hi"))
    assert sites[0x14].callee == 0x9000 and sites[0x14].callee_name == "ext_fn"
    assert sites[0x18].callee is None and sites[0x18].callee_name == ""
    assert pseudo[("indirect-call", 0x18)].args == ((V("ptr", 0),),)
    assert sites[0x1C].callee_name == "syscall" and sites[0x1C].args == ((), (V("a"), M("<*a#1 before 0x1c>")))
    assert sites[0x24].callee is None and sites[0x28].callee is None
    assert sites[0x2C].callee_name == "__rdtsc" and sites[0x30].callee_name == "__memcpy_u8"
    tail = SSAVar(MAIN, "<tailcall@0x34>", 0)
    assert defs[tail].kind is Kind.CALL and defs[tail].callee == 0x500000
    assert program.functions[MAIN].returns == (tail, V("t1"))
    assert not any(var.name == MEMORY_NAME for var in defs)
    tracked, _ = adapter.extract_program(bv, adapter.ExtractOptions(track_memory=True))
    assert tracked.defs[memory_var(MAIN, 5)].kind is Kind.STORE
    assert tracked.defs[memory_var(MAIN, 5)].operands == (
        V("ptr", 0),
        M("<*ptr#0 before 0x30>"),
        V("a"),
        M("<*a#1 before 0x30>"),
        memory_var(MAIN, 4),
    )
    assert stats.skipped_instructions == 0


def test_call_memory_versions():
    bv = bn.BinaryView()
    a, n = il.Variable("a"), il.Variable("n")
    bv.add_function(
        MAIN,
        "f",
        instructions=[
            il.call([s(n, 1)], il.const_ptr(0x9000), [r(a, 1)], address=0x10, src_memory=1, output_dest_memory=2),
            il.call([], il.const_ptr(0x9000), [], address=0x14, src_memory=None, output_dest_memory=3),
        ],
    )
    program, _ = adapter.extract_program(bv, adapter.ExtractOptions(track_memory=True))
    assert program.defs[memory_var(MAIN, 2)].kind is Kind.ASSIGN
    assert program.defs[memory_var(MAIN, 2)].operands == (memory_var(MAIN, 1),)
    assert program.defs[memory_var(MAIN, 3)].operands == ()
    site = next(site for site in program.call_sites if site.address == 0x10)
    assert site.memory_out == memory_var(MAIN, 2)


# ---------------------------------------------------------------- robustness


class Exploding:
    """An IL object whose every attribute access fails."""

    @property
    def operation(self):
        raise RuntimeError("operation")

    @property
    def operands(self):
        raise RuntimeError("operands")


def test_odd_instructions_are_skipped_not_fatal():
    bv = bn.BinaryView()
    a, b = il.Variable("a"), il.Variable("b")
    weird_version = il.SSAVariable(a, -1)
    bool_version = il.SSAVariable(a, True)
    no_name_op = il.MediumLevelILInstruction("MLIL_NOP", 0x40)
    no_name_op.operation = object()
    exploding_operand = il.MediumLevelILInstruction("MLIL_ADD", 0, left=Exploding(), right=r(b, 1))
    raising_operands = il.MediumLevelILInstruction("MLIL_SET_VAR_SSA", 0x50, dest=s(a, 5), src=Exploding())
    bv.add_function(
        MAIN,
        "f",
        instructions=[
            Exploding(),
            il.set_var(weird_version, il.const(1), address=0x10),
            il.set_var(bool_version, il.const(1), address=0x14),
            il.set_var(s(a, 1), il.const(1), address=0x18),
            il.set_var(s(a, 1), il.const(2), address=0x1C),
            no_name_op,
            il.set_var(s(a, 2), exploding_operand, address=0x20),
            raising_operands,
            il.MediumLevelILInstruction("MLIL_CALL_SSA", 0x24, output=[], dest=il.const_ptr(0x9000), params=7),
            il.MediumLevelILInstruction("MLIL_CALL_SSA", 0x28, output=[], dest=il.const_ptr(0x9000), params="text"),
            il.MediumLevelILInstruction("MLIL_CALL_SSA", 0x2C, output=5, dest=None, params=None),
            il.MediumLevelILInstruction("MLIL_CALL_SSA", None, output=[], dest=None, params=[]),
            il.ret([il.var_ssa(il.SSAVariable(b, 2**64))], address=0x30),
        ],
    )
    program, stats = adapter.extract_program(bv)
    assert stats.skipped_instructions == 1  # only the instruction that cannot even name its operation
    assert stats.duplicate_definitions == 1
    assert program.defs[V("a")].address == 0x18
    assert V("a", 2) in program.defs and program.defs[V("a", 2)].operands == (V("b"),)
    assert program.defs[V("a", 5)].kind is Kind.CONST
    sites = {site.address: site for site in program.call_sites}
    assert sites[0x24].args == () and sites[0x28].args == () and sites[0x2C].outputs == ()
    assert len(program.call_sites) == 3
    assert program.functions[MAIN].returns == ()


def test_functions_without_il_or_failing_are_skipped(bn):
    bv = bn.BinaryView()
    x = il.Variable("x")
    good = [il.set_var(s(x, 1), il.const(1), address=0x10)]
    bv.add_function(0x1000, "raises", mlil_error=RuntimeError("no IL"))
    bv.add_function(0x2000, "none", mlil_missing=True)
    bv.add_function(0x3000, "no_ssa", ssa_missing=True)
    bv.add_function(0x4000, "breaks", instructions=good * 3, fail_after=1)
    bv.add_function(0x5000, "blocks", instructions=good, expose_instructions=False)
    program, stats = adapter.extract_program(bv)
    assert stats.without_il == 3 and stats.failed == 1 and stats.functions == 1
    assert list(program.functions) == [0x5000]
    assert V("x", 1, 0x5000) in program.defs and not any(var.func == 0x4000 for var in program.defs)
    assert bn.logs("debug", "skipped function 0x4000")


def test_limits(bn):
    bv = bn.BinaryView()
    x = il.Variable("x")
    deep = il.const(1)
    for _ in range(50):
        deep = il.add(deep, r(x, 0))
    for index in range(3):
        bv.add_function(0x1000 * (index + 1), f"f{index}", instructions=[il.set_var(s(x, i + 1), deep, address=i) for i in range(5)])
    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(max_functions=2, max_instructions=3, max_expression_nodes=10))
    assert stats.total_functions == 3 and stats.over_limit == 1 and stats.functions == 2
    assert stats.truncated_functions == 2 and stats.instructions == 6
    assert stats.truncated_expressions == 6
    assert sorted({var.func for var in program.defs}) == [0x1000, 0x2000]
    assert stats.as_dict()["extract_over_limit"] == 1


def test_cancellation_and_progress(bn):
    bv = bn.BinaryView()
    x = il.Variable("x")
    for index in range(20):
        bv.add_function(0x1000 * (index + 1), f"f{index}", instructions=[il.set_var(s(x, 1), il.const(1), address=0)])
    messages = []
    program, stats = adapter.extract_program(bv, progress=messages.append, cancelled=lambda: False)
    assert stats.functions == 20 and messages == ["extracting SSA 0/20", "extracting SSA 16/20"]
    _, stopped = adapter.extract_program(bv, cancelled=lambda: True)
    assert stopped.cancelled and stopped.functions == 0
    big = bn.BinaryView()
    big.add_function(0x1000, "big", instructions=[il.set_var(s(x, i + 1), il.const(i), address=i) for i in range(5000)])
    calls = []

    def cancel_inside() -> bool:
        calls.append(1)
        return len(calls) > 1

    _, inside = adapter.extract_program(big, cancelled=cancel_inside)
    assert inside.cancelled and inside.functions == 0


def test_views_that_misbehave():
    class BrokenView:
        @property
        def functions(self):
            raise RuntimeError("no functions")

    program, stats = adapter.extract_program(BrokenView())
    assert stats.total_functions == 0 and not program.defs

    class Func:
        def __init__(self, start):
            self.start = start
            self.symbol = None
            self.name = f"f{start}"
            self.parameter_vars = 5  # not iterable
            x = il.Variable("x")
            self.mlil = il.MediumLevelILFunction(self, (), ssa_form=il.MediumLevelILFunction(self, [il.set_var(s(x, 1), il.const(1))], is_ssa=True))

    class ListView:
        functions = [Func(0x2000), Func(0x1000), Func(0x1000), Func("bad"), Func(-5), Func(True)]

        def get_symbol_at(self, address):
            return None

        def get_function_at(self, address):
            return None

    program, stats = adapter.extract_program(ListView())
    assert stats.total_functions == 3 and stats.functions == 2
    assert sorted(program.functions) == [0x1000, 0x2000]


# --------------------------------------------------------------- highlights


def test_highlight_conversion_round_trips(bn):
    specs = [
        HighlightSpec(),
        HighlightSpec("standard", "red"),
        HighlightSpec("standard", "black", alpha=10),
        HighlightSpec("mixed", "blue", "yellow", 77, alpha=200),
        HighlightSpec("custom", red=1, green=2, blue=3),
        HighlightSpec("custom", red=255, green=0, blue=128, alpha=0),
    ]
    for spec in specs:
        color = adapter.spec_to_highlight(spec)
        assert isinstance(color, bn.HighlightColor)
        assert adapter.highlight_to_spec(color) == spec
    assert adapter.highlight_to_spec(None) == HighlightSpec()
    assert adapter.highlight_to_spec(bn.HighlightStandardColor.OrangeHighlightColor) == HighlightSpec("standard", "orange")
    assert adapter.highlight_to_spec(bn.HighlightStandardColor.NoHighlightColor) == HighlightSpec()

    class Raising:
        @property
        def style(self):
            raise RuntimeError()

    assert adapter.highlight_to_spec(Raising()) == HighlightSpec()

    class Odd:
        style = bn.HighlightColorStyle.CustomHighlightColor
        red = 300
        green = "x"
        blue = True
        alpha = None

    assert adapter.highlight_to_spec(Odd()) == HighlightSpec("custom")

    class Unknown:
        style = bn.HighlightColorStyle.StandardHighlightColor
        color = "not an enum"
        alpha = 255

    assert adapter.highlight_to_spec(Unknown()) == HighlightSpec()

    class Purple:
        name = "PurpleHighlightColor"

    class Weird:
        style = bn.HighlightColorStyle.StandardHighlightColor
        color = Purple()

    assert adapter.highlight_to_spec(Weird()) == HighlightSpec()


# -------------------------------------------------------------- annotations


def test_apply_annotations_is_one_undo_step(view):
    main = view.get_function_at(MAIN)
    main.set_comment_at(0x401008, "user note")
    main.set_user_instr_highlight(0x401004, bn.HighlightStandardColor.GreenHighlightColor)
    undo_depth = len(view.file.undo_stack)
    planned = [
        PlannedAnnotation(0x401004, MAIN, None, HighlightSpec("standard", "red")),
        PlannedAnnotation(0x401008, MAIN, "Dataflow Labels: sink", HighlightSpec("custom", red=1, green=2, blue=3)),
        PlannedAnnotation(0x405000, 0x405000, "view-level note", HighlightSpec("standard", "blue")),
    ]
    applied = adapter.apply_annotations(view, planned)
    assert main.comments[0x401008] == "user note\nDataflow Labels: sink"
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x401004)) == HighlightSpec("standard", "red")
    assert view.comments[0x405000] == "view-level note"
    assert applied == (
        Annotation(0x401004, MAIN, None, "", HighlightSpec("standard", "red"), HighlightSpec("standard", "green")),
        Annotation(0x401008, MAIN, "user note\nDataflow Labels: sink", "user note", HighlightSpec("custom", red=1, green=2, blue=3), HighlightSpec()),
        Annotation(0x405000, None, "view-level note", "", None, None),
    )
    assert len(view.file.undo_stack) == undo_depth + 1
    assert [event for event, _ in view.file.events][-2:] == ["begin", "commit"]
    assert view.undo()
    assert main.comments[0x401008] == "user note" and 0x405000 not in view.comments
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x401004)) == HighlightSpec("standard", "green")
    assert 0x401008 not in main.highlights


def test_apply_skips_unsafe_comments_and_failures(view, monkeypatch):
    main = view.get_function_at(MAIN)
    main.set_comment_at(0x401004, "escape \x1b[31m")
    main.set_comment_at(0x401008, "x" * 65_534)
    planned = [
        PlannedAnnotation(0x401004, MAIN, "ours", None),
        PlannedAnnotation(0x401008, MAIN, "ours", HighlightSpec("standard", "red")),
    ]
    applied = adapter.apply_annotations(view, planned)
    assert main.comments[0x401004] == "escape \x1b[31m"
    assert applied == (Annotation(0x401008, MAIN, None, "", HighlightSpec("standard", "red"), HighlightSpec()),)

    def fail(*args, **kwargs):
        raise RuntimeError("read-only")

    monkeypatch.setattr(main, "set_comment_at", fail)
    monkeypatch.setattr(main, "set_user_instr_highlight", fail)
    assert adapter.apply_annotations(view, [PlannedAnnotation(0x40100C, MAIN, "c", HighlightSpec("standard", "red"))]) == ()
    assert bn.logs("debug", "could not comment") and bn.logs("debug", "could not highlight")


def test_clear_annotations_restores_only_untouched_state(view):
    main = view.get_function_at(MAIN)
    main.set_comment_at(0x401008, "user note")
    planned = [
        PlannedAnnotation(0x401004, MAIN, "a", HighlightSpec("standard", "red")),
        PlannedAnnotation(0x401008, MAIN, "b", HighlightSpec("standard", "red")),
        PlannedAnnotation(0x40100C, MAIN, "c", None),
        PlannedAnnotation(0x405000, 0x405000, "view", None),
    ]
    applied = adapter.apply_annotations(view, planned)
    main.set_comment_at(0x40100C, "edited by the user")
    main.set_user_instr_highlight(0x401004, bn.HighlightStandardColor.BlueHighlightColor)
    restored = adapter.clear_annotations(view, applied)
    assert restored == 3
    assert main.comments == {0x401008: "user note", 0x40100C: "edited by the user"}
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x401004)) == HighlightSpec("standard", "blue")
    assert 0x401008 not in main.highlights and 0x405000 not in view.comments
    assert adapter.clear_annotations(view, applied) == 0


def test_standard_highlights_read_back_as_ints_round_trip_and_are_cleared(view):
    """The real get_instr_highlight returns color/mix_color as plain ints (c_uint8 struct fields)."""
    main = view.get_function_at(MAIN)
    read = main.get_instr_highlight(0x401004)
    assert type(read.color) is int and type(read.mix_color) is int  # the fake mirrors the real core
    main.set_user_instr_highlight(0x40100C, bn.HighlightStandardColor.GreenHighlightColor)
    main.set_user_instr_highlight(
        0x401010,
        bn.HighlightColor(
            color=bn.HighlightStandardColor.BlueHighlightColor, mix_color=bn.HighlightStandardColor.YellowHighlightColor, mix=80
        ),
    )
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x40100C)) == HighlightSpec("standard", "green")
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x401010)) == HighlightSpec("mixed", "blue", "yellow", 80)
    planned = [
        PlannedAnnotation(0x401004, MAIN, None, HighlightSpec("standard", "red")),
        PlannedAnnotation(0x40100C, MAIN, None, HighlightSpec("standard", "orange")),
        PlannedAnnotation(0x401010, MAIN, None, HighlightSpec("standard", "magenta")),
    ]
    applied = adapter.apply_annotations(view, planned)
    assert [item.previous_highlight for item in applied] == [
        HighlightSpec(),
        HighlightSpec("standard", "green"),
        HighlightSpec("mixed", "blue", "yellow", 80),
    ]
    assert adapter.clear_annotations(view, applied) == 3
    assert 0x401004 not in main.highlights
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x40100C)) == HighlightSpec("standard", "green")
    assert adapter.highlight_to_spec(main.get_instr_highlight(0x401010)) == HighlightSpec("mixed", "blue", "yellow", 80)
    assert adapter.clear_annotations(view, applied) == 0
    for value, name in ((0, "none"), (4, "red"), (9, "black"), (10, "none"), (-1, "none"), (True, "none")):
        class Raw:
            style = bn.HighlightColorStyle.StandardHighlightColor
            color = value

        assert adapter.highlight_to_spec(Raw()) == HighlightSpec("standard", name), value
    view.remove_function(main)
    assert adapter.clear_annotations(view, applied) == 0


def test_clear_survives_failures(view, monkeypatch):
    main = view.get_function_at(MAIN)
    applied = adapter.apply_annotations(view, [PlannedAnnotation(0x401004, MAIN, "a", HighlightSpec("standard", "red"))])

    def fail(*args, **kwargs):
        raise RuntimeError("read-only")

    monkeypatch.setattr(main, "set_comment_at", fail)
    monkeypatch.setattr(main, "set_user_instr_highlight", fail)
    assert adapter.clear_annotations(view, applied) == 0
    assert bn.logs("debug", "could not restore the comment") and bn.logs("debug", "could not restore the highlight")


def test_annotations_without_undo_support():
    class Func:
        start = MAIN

        def __init__(self):
            self.comments = {}

        def get_comment_at(self, address):
            return self.comments.get(address, "")

        def set_comment_at(self, address, text):
            self.comments[address] = text

    class PlainView:
        def __init__(self):
            self.func = Func()

        def get_function_at(self, address):
            return self.func if address == MAIN else None

        def undoable_transaction(self):
            raise RuntimeError("not supported")

    plain = PlainView()
    applied = adapter.apply_annotations(plain, [PlannedAnnotation(0x10, MAIN, "c")])
    assert plain.func.comments == {0x10: "c"} and len(applied) == 1
    assert adapter.clear_annotations(plain, applied) == 1 and plain.func.comments == {0x10: ""}


# ------------------------------------------------------------------ metadata


def test_snapshot_metadata(view):
    assert adapter.load_snapshot(view) is None
    snapshot = Snapshot(stats=(("rules", "x"),))
    adapter.store_snapshot(view, snapshot)
    assert isinstance(view.metadata[adapter.SNAPSHOT_KEY], str)
    assert adapter.load_snapshot(view) == snapshot
    view.store_metadata(adapter.SNAPSHOT_KEY, "garbage")
    with pytest.raises(ParseError):
        adapter.load_snapshot(view)
    view.store_metadata(adapter.SNAPSHOT_KEY, 5)
    with pytest.raises(ParseError):
        adapter.load_snapshot(view)
    adapter.remove_metadata(view, adapter.SNAPSHOT_KEY)
    adapter.remove_metadata(view, adapter.SNAPSHOT_KEY)
    assert adapter.load_snapshot(view) is None

    class StrictView:
        def remove_metadata(self, key):
            raise KeyError(key)

    adapter.remove_metadata(StrictView(), "x")


def test_rules_and_manual_source_metadata(view):
    assert adapter.load_view_rules(view) is None
    adapter.store_view_rules(view, '{"version": 1}')
    assert adapter.load_view_rules(view) == '{"version": 1}'
    view.store_metadata(adapter.RULES_KEY, ["not", "text"])
    with pytest.raises(ParseError):
        adapter.load_view_rules(view)
    assert adapter.load_manual_sources(view) == ()
    adapter.store_manual_sources(view, [ManualSource(2, "network"), ManualSource(1, "file")])
    assert adapter.load_manual_sources(view) == (ManualSource(1, "file"), ManualSource(2, "network"))
    adapter.store_manual_sources(view, [])
    assert adapter.MANUAL_KEY not in view.metadata
    view.store_metadata(adapter.MANUAL_KEY, "{}")
    with pytest.raises(ParseError):
        adapter.load_manual_sources(view)


def test_logging_helpers(bn, monkeypatch):
    adapter.log_debug("d")
    adapter.log_info("i")
    adapter.log_warn("w")
    adapter.log_error("e")
    assert bn.log_messages == [
        ("debug", "[Dataflow Labels] d"),
        ("info", "[Dataflow Labels] i"),
        ("warn", "[Dataflow Labels] w"),
        ("error", "[Dataflow Labels] e"),
    ]

    def broken(text):
        raise RuntimeError("logging is down")

    monkeypatch.setattr(bn, "log_info", broken)
    adapter.log_info("ignored")
    monkeypatch.delattr(bn, "log_warn")
    adapter.log_warn("ignored")


# --------------------------------------------------------------- end to end


def test_extract_analyze_annotate(view):
    program, _ = adapter.extract_program(view)
    analysis = analyze(program, default_rules())
    assert [(alert.site.callee_name, alert.rule.severity) for alert in analysis.alerts] == [("system", "critical"), ("printf", "high")]
    variables, truncated = labeled_variables(analysis, limit=1000)
    planned, _ = plan_annotations(analysis, variables)
    applied = adapter.apply_annotations(view, planned)
    main, helper = view.get_function_at(MAIN), view.get_function_at(HELPER)
    assert main.comments[0x401008].startswith("Dataflow Labels: critical sink system (command execution): arg 0 <- network")
    assert main.comments[0x401010].startswith("Dataflow Labels: high sink printf (format string)")
    assert adapter.highlight_to_spec(helper.get_instr_highlight(0x401104)) == HighlightSpec("standard", "red")
    snapshot = build_snapshot(analysis, variables, truncated, applied)
    adapter.store_snapshot(view, snapshot)
    assert adapter.load_snapshot(view) == snapshot
    assert adapter.clear_annotations(view, snapshot.annotations) == len(applied)
    assert not main.comments and not main.highlights and not helper.highlights


def test_call_site_outputs_match_definitions(view):
    program, _ = adapter.extract_program(view)
    for site in program.call_sites:
        assert isinstance(site, CallSite)
        for output in site.outputs:
            definition = program.defs[output]
            assert definition.address == site.address
            if output.name.startswith("<*"):
                # The memory the result points to (read through it later): a leaf that sources label.
                assert definition.kind is Kind.CONST and output.name.endswith(f" at {site.address:#x}>")
            else:
                assert definition.kind is Kind.CALL


class RaisingCall(il.MediumLevelILInstruction):
    """A call whose output and params properties fail."""

    @property
    def output(self):
        raise RuntimeError("output")

    @property
    def params(self):
        raise RuntimeError("params")


class Hostile:
    """Every attribute that is not defined raises a non-AttributeError exception."""

    def __getattr__(self, name):
        raise RuntimeError(f"hostile {name}")


def test_hostile_objects_degrade_gracefully(bn):
    class HostileView:
        def get_symbol_at(self, address):
            return Hostile()

        def get_function_at(self, address):
            raise RuntimeError("no functions here")

        def get_comment_at(self, address):
            raise RuntimeError("no comments")

    hostile_view = HostileView()
    assert adapter.symbol_name_at(hostile_view, 0x10) == ""
    assert adapter.function_names(hostile_view, [0x10]) == {}
    assert adapter._function_at(hostile_view, None) is None
    assert adapter._get_comment(hostile_view, None, 0x10) == ""
    assert adapter._get_highlight(Hostile(), 0x10) == HighlightSpec()
    assert adapter._start(Hostile()) is None
    assert adapter._standard_name(type("Color", (), {"name": "red"})()) == "red"

    class HostileSSA:
        @property
        def ssa_form(self):
            raise RuntimeError("no SSA")

    class Func:
        start = MAIN
        symbol = None
        name = "f"
        parameter_vars = ()

        def __init__(self, instructions=(), mlil=None):
            ssa = il.MediumLevelILFunction(self, instructions, is_ssa=True)
            self.mlil = mlil if mlil is not None else il.MediumLevelILFunction(self, (), ssa_form=ssa)

    class ListView:
        def __init__(self, functions):
            self.functions = functions

        def get_symbol_at(self, address):
            return None

        def get_function_at(self, address):
            return None

    _, stats = adapter.extract_program(ListView([Func(mlil=HostileSSA())]))
    assert stats.without_il == 1

    a, b, m = il.Variable("a"), il.Variable("b"), il.Variable("m")
    hostile_load = il.MediumLevelILInstruction("MLIL_LOAD_SSA", 0, src=r(b, 1), src_memory=Hostile())
    nested = il.MediumLevelILInstruction("MLIL_ADD", 0, left=[[r(b, 1)], (r(b, 2),)], right=il.const(1))
    operandless = il.MediumLevelILInstruction("MLIL_ADD", 0)
    operandless.__class__ = type("NoOperands", (il.MediumLevelILInstruction,), {"operands": property(lambda self: (_ for _ in ()).throw(RuntimeError("x")))})
    instructions = [
        il.set_var(s(a, 1), hostile_load, address=0x10),
        il.set_var(s(a, 2), nested, address=0x14),
        il.set_var(s(a, 3), operandless, address=0x18),
        il.MediumLevelILInstruction("MLIL_SET_VAR_ALIASED", 0x1C, dest=s(a, 4), prev=None, src=il.const(0)),
        il.MediumLevelILInstruction("MLIL_STORE_SSA", 0x20, dest=r(b, 1), src=r(a, 1), dest_memory=None, src_memory=1),
        il.MediumLevelILInstruction("MLIL_STORE_SSA", 0x24, dest=r(b, 1), src=r(a, 1), dest_memory=2, src_memory=None),
        il.MediumLevelILInstruction("MLIL_CALL_SSA", 0x28, output=Hostile(), dest=il.const_ptr(5), params=Hostile()),
        il.MediumLevelILInstruction("MLIL_MEMORY_INTRINSIC_SSA", 0x2C, output=[s(m, 1)], intrinsic=Hostile(), params=[r(a, 1)], dest_memory=None, src_memory=None),
        il.MediumLevelILInstruction("MLIL_MEMORY_INTRINSIC_SSA", 0x30, output=[], intrinsic=il.ILIntrinsic("__memset"), params=[], dest_memory=7, src_memory=None),
        il.MediumLevelILInstruction("MLIL_CALL_SSA", 0x34, output=None, dest=None, params=(p for p in [r(a, 1)])),
        RaisingCall("MLIL_CALL_SSA", 0x38),
    ]
    program, stats = adapter.extract_program(ListView([Func(instructions)]), adapter.ExtractOptions(track_memory=True))
    defs = program.defs
    assert stats.skipped_instructions == 0
    assert defs[V("a")].kind is Kind.LOAD and defs[V("a")].operands == (V("b"),)
    assert defs[V("a", 2)].operands == (V("b"), V("b", 2))
    assert defs[V("a", 3)].kind is Kind.CONST
    assert defs[V("a", 4)].kind is Kind.CONST
    assert memory_var(MAIN, 2) in defs and defs[memory_var(MAIN, 2)].operands == (V("a"), V("b"))
    assert defs[V("m")].kind is Kind.ASSIGN and memory_var(MAIN, 7) in defs
    assert {site.address for site in program.call_sites if site.is_call} == {0x28, 0x30, 0x34, 0x38}
    assert {(site.kind, site.address) for site in program.call_sites if not site.is_call} == {("store-address", 0x20), ("store-address", 0x24)}
    sites = {site.address: site for site in program.call_sites if site.is_call}
    # The memory intrinsic at 0x2c writes what its first argument (a, loaded from [b#1]) points to; the call
    # at 0x34 reads it: the object of the pointer stored at *b#1.
    assert sites[0x34].args == ((V("a"), M("<*(*b#1) before 0x34>")),) and sites[0x38].args == () and sites[0x38].outputs == ()

    class NoUndoView:
        def get_function_at(self, address):
            return None

        def get_comment_at(self, address):
            return ""

        def set_comment_at(self, address, text):
            self.text = text

    no_undo = NoUndoView()
    assert len(adapter.apply_annotations(no_undo, [PlannedAnnotation(1, 1, "c")])) == 1 and no_undo.text == "c"


# ----------------------------------------------------------- annotation budget


def test_the_annotation_budget_stops_the_plan_and_the_results_load_back(view):
    program, _ = adapter.extract_program(view)
    analysis = analyze(program, default_rules())
    variables, variables_truncated = labeled_variables(analysis, limit=1000)
    planned, _ = plan_annotations(analysis, variables)
    full, cut = adapter.replace_annotations(view, (), planned)
    assert not cut and len(full) == len(planned) >= 3
    sizes = [annotation_size(item) for item in full]
    assert adapter.clear_annotations(view, full) == len(full)
    budget = sizes[0] + sizes[1] + sizes[2] - 1  # the third annotation does not fit
    stored: list[Snapshot] = []

    def store(annotations, truncated):
        extra = {"annotations_truncated": truncated}
        stored.append(adapter.store_snapshot(view, build_snapshot(analysis, variables, variables_truncated, annotations, extra)))

    events = len(view.file.events)
    applied, cut = adapter.replace_annotations(view, (), planned, max_bytes=budget, then=store)
    assert cut and applied == full[:2]
    assert [event for event, _ in view.file.events[events:]] == ["begin", "commit"]
    loaded = adapter.load_snapshot(view)
    assert loaded == stored[0] and loaded.annotations == applied and loaded.stat("annotations_truncated") is True
    planned_addresses = {plan.address for plan in planned[2:]}
    main, helper = view.get_function_at(MAIN), view.get_function_at(HELPER)
    touched = set(main.comments) | set(main.highlights) | set(helper.highlights)
    assert not touched & planned_addresses - {item.address for item in applied}
    assert adapter.apply_annotations(view, planned, max_bytes=0) == ()


def test_replace_annotations_reverts_everything_when_storing_fails(view):
    program, _ = adapter.extract_program(view)
    analysis = analyze(program, default_rules())
    variables, _ = labeled_variables(analysis, limit=1000)
    planned, _ = plan_annotations(analysis, variables, tags=True)
    first, _ = adapter.replace_annotations(view, (), planned)
    main = view.get_function_at(MAIN)
    before = (dict(main.comments), dict(main.highlights), {key: [tag.data for tag in tags] for key, tags in main.tags.items()})

    def fail(annotations, truncated):
        raise RuntimeError("cannot store")

    with pytest.raises(RuntimeError):
        adapter.replace_annotations(view, first, planned[:1], then=fail)
    after = (dict(main.comments), dict(main.highlights), {key: [tag.data for tag in tags] for key, tags in main.tags.items()})
    assert after == before and view.file.events[-1][0] == "revert"


# ----------------------------------------------------------- cancellation


def test_cancel_is_polled_in_every_pass_over_a_large_function(monkeypatch):
    bv = bn.BinaryView()
    x = il.Variable("x")
    bv.add_function(0x1000, "big", instructions=[il.set_var(s(x, i + 1), il.const(i), address=i) for i in range(20_000)])
    calls = []

    def cancelled() -> bool:
        calls.append(1)
        # The run's poll before the function and the collection loop's four (4096 .. 16384) say no.
        return len(calls) > 5

    counts = {"scan": 0, "instruction": 0}
    scan, instruction = adapter._FunctionExtractor._scan, adapter._FunctionExtractor._instruction

    def counting_scan(self, instr):
        counts["scan"] += 1
        return scan(self, instr)

    def counting_instruction(self, instr):
        counts["instruction"] += 1
        return instruction(self, instr)

    monkeypatch.setattr(adapter._FunctionExtractor, "_scan", counting_scan)
    monkeypatch.setattr(adapter._FunctionExtractor, "_instruction", counting_instruction)
    program, stats = adapter.extract_program(bv, cancelled=cancelled)
    assert stats.cancelled and stats.functions == 0 and not program.defs
    assert len(calls) == 6 and counts == {"scan": 4095, "instruction": 0}


def test_polls_inside_try_blocks_are_not_swallowed():
    """The per-instruction loops catch Exception; the poll sits outside that, so a cancel always ends the run."""
    bv = bn.BinaryView()
    x = il.Variable("x")
    bv.add_function(0x1000, "big", instructions=[il.set_var(s(x, i + 1), il.const(i), address=i) for i in range(9000)])
    for limit in range(1, 9):
        calls = []

        def cancelled() -> bool:
            calls.append(1)
            return len(calls) > limit

        _, stats = adapter.extract_program(bv, cancelled=cancelled)
        # 7 polls: before the function, then twice in each of the three passes over 9000 instructions
        # (the finishing pass has no memory reads here).
        assert stats.cancelled is (limit < 7) and len(calls) == min(limit + 1, 7), limit


def _many_functions(count: int) -> bn.BinaryView:
    bv = bn.BinaryView()
    for address, name in ((RECV, "recv"), (SYSTEM, "system"), (PRINTF, "printf")):
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, address, name))
    for index in range(count):
        target = (RECV, SYSTEM, PRINTF)[index % 3]
        bv.add_function(0x10000 + 0x100 * index, f"f{index}", instructions=[il.call([], il.const_ptr(target), [], address=0x10000 + 0x100 * index)])
    return bv


def test_ranking_matches_each_name_against_the_rules_once():
    bv = _many_functions(300)
    seen: dict[str, int] = {}

    def relevant(name: str) -> bool:
        seen[name] = seen.get(name, 0) + 1
        return name in ("recv", "system")

    messages: list[str] = []
    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(max_functions=250, relevant=relevant), progress=messages.append)
    assert seen and set(seen.values()) == {1}
    assert {"recv", "system", "printf"} <= set(seen) and "f0" in seen
    assert stats.over_limit == 50 and stats.functions == 250
    assert stats.relevant_skipped == ()  # the 200 callers of recv and system come first
    assert {f"f{index}" for index in range(300) if index % 3 != 2} <= {program.functions[start].name for start in program.functions}
    assert [text for text in messages if not text.startswith("extracting")] == [
        "resolving thunks 256/300",
        "reading the call graph 256/300",
        "ranking functions 256/300",
    ]


def test_ranking_can_be_cancelled_before_any_function_is_extracted(monkeypatch):
    bv = _many_functions(300)
    runs = []
    monkeypatch.setattr(adapter._FunctionExtractor, "run", lambda self: runs.append(self.address))
    calls = []

    def cancelled() -> bool:
        calls.append(1)
        return True

    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(max_functions=250, relevant=lambda name: False), cancelled=cancelled)
    assert stats.cancelled and runs == [] and len(calls) == 1
    assert not program.defs and not program.functions and not program.call_sites
    # Without a function limit the same view is extracted function by function.
    _, stats = adapter.extract_program(bv, adapter.ExtractOptions(relevant=lambda name: False), cancelled=lambda: False)
    assert not stats.cancelled and len(runs) == 300


# ------------------------------------------------------------------- context


@pytest.mark.parametrize(
    ("path", "name"),
    [
        ("D:\\cases\\x86\\sample.exe", "sample.exe"),
        ("/samples/linux/server", "server"),
        ("D:/mixed\\style/both.bin", "both.bin"),
        ("plain.bin", "plain.bin"),
    ],
)
def test_binary_names_are_the_last_path_segment_on_every_os(view, path, name):
    view.file.original_filename = path
    context = adapter.binary_context(view)
    assert context["name"] == name and context["path"] == path


# ------------------------------------------------------------------ metadata


def _same_size_sources(count: int) -> list[ManualSource]:
    return [ManualSource(0x10000000 + index, "network", "arg", 1) for index in range(count)]


def _same_size_sinks(count: int) -> list[ManualSink]:
    return [ManualSink(0x10000000 + index, (1,), "high", "") for index in range(count)]


@pytest.mark.parametrize(
    ("make", "store", "load", "key", "dump"),
    [
        (_same_size_sources, adapter.store_manual_sources, adapter.load_manual_sources, adapter.MANUAL_KEY, dump_manual_sources),
        (_same_size_sinks, adapter.store_manual_sinks, adapter.load_manual_sinks, adapter.MANUAL_SINKS_KEY, dump_manual_sinks),
    ],
)
def test_manual_entries_are_stored_only_when_they_can_be_read_back(view, make, store, load, key, dump):
    store(view, make(2))
    previous = view.metadata[key]
    with pytest.raises(DataflowError, match="remove some first"):
        store(view, make(MAX_MANUAL_SOURCES))
    assert view.metadata[key] == previous
    # Entries of one size: the document grows by the same number of bytes per entry.
    one, two = len(dump(make(1))), len(dump(make(2)))
    per_entry = two - one
    fitting = (MAX_MANUAL_BYTES - (one - per_entry)) // per_entry
    with pytest.raises(DataflowError):
        store(view, make(fitting + 1))  # one entry over the size the parser accepts
    assert view.metadata[key] == previous
    store(view, make(fitting))
    assert len(view.metadata[key]) <= MAX_MANUAL_BYTES and load(view) == tuple(sorted(make(fitting)))


def test_metadata_that_binary_ninja_cannot_read_is_a_parse_error(view, monkeypatch):
    original = view.query_metadata

    def query(key):
        if key == adapter.SNAPSHOT_KEY:
            raise RecursionError("nested too deeply")
        if key == adapter.RULES_ORIGIN_KEY:
            raise TypeError("unsupported metadata type")
        return original(key)

    monkeypatch.setattr(view, "query_metadata", query)
    with pytest.raises(ParseError, match="RecursionError"):
        adapter.load_snapshot(view)
    assert adapter.load_rules_origin(view) == ""  # informational only
    assert adapter.load_view_rules(view) is None


def test_rules_origin_is_cut_before_it_is_cleaned(view):
    view.store_metadata(adapter.RULES_ORIGIN_KEY, "a\x00b" + "x" * 50_000_000)
    start = time.perf_counter()
    origin = adapter.load_rules_origin(view)
    assert len(origin) == 4096 and origin.startswith("a?b")
    # Generous bound: catches a regex over the whole stored text again, not slow shared CI runners.
    if os.environ.get("DATAFLOW_LABELS_PERF"):  # timing is opt-in: shared CI runners are too slow for fixed budgets
        assert time.perf_counter() - start < 30.0


# --------------------------------------------------------------------- intrinsics


def test_rules_never_label_the_pointer_arguments_of_an_intrinsic():
    """A memory intrinsic writes through its pointer (modelled separately); rules see no written memory there."""
    bv = bn.BinaryView()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, RECV, "recv"))
    ptr, a = il.Variable("ptr"), il.Variable("a")
    bv.add_function(MAIN, "main", parameter_vars=[ptr], instructions=[
        il.call([s(a, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(16), il.const(0)], address=0x401004),
        il.intrinsic([], "__memcpy_u8", [r(ptr, 0), r(a, 1)], address=0x401008, dest_memory=2, src_memory=1),
    ])
    rules = parse_rules(
        '{"version": 1, "labels": [{"name": "network"}], "sources": [{"function": "recv", "label": "network"}],'
        ' "propagators": [{"function": "memcpy*", "from": [1], "to": [0]}]}'
    )
    program, _ = adapter.extract_program(bv, adapter.ExtractOptions(writes_args=rules.writer()))
    site = next(site for site in program.call_sites if site.address == 0x401008)
    assert site.callee_name == "__memcpy_u8" and site.writes == ((), ()) and site.written(0) == ()
    analysis = analyze(program, rules)
    assert not analysis.labels.get(V("ptr", 0))
    written = M("<*ptr#0 after 0x401008>")
    assert analysis.labels[written].names() == ("network",)  # the intrinsic's own write still carries a's labels


# --------------------------------------------------------------------- inspection


def test_inspection_examines_only_the_thunks_a_call_reaches(monkeypatch):
    """inspect_address resolves thunks on demand: the same answers as a run, without examining every function."""
    bv = bn.BinaryView()
    for address, name in ((RECV, "recv"), (SYSTEM, "system")):
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, address, name))
    bv.add_function(0x402000, "j_recv", instructions=[il.tailcall([], il.imported(RECV), [], address=0x402000)])
    bv.add_function(0x402100, "j_j_recv", instructions=[il.tailcall([], il.const_ptr(0x402000), [], address=0x402100)])
    bv.add_function(0x402200, "j_system", instructions=[il.tailcall([], il.imported(SYSTEM), [], address=0x402200)])
    for index in range(40):
        bv.add_function(0x410000 + 0x100 * index, f"unrelated{index}", instructions=[il.tailcall([], il.imported(SYSTEM), [], address=0x410000 + 0x100 * index)])
    a, b = il.Variable("a"), il.Variable("b")
    bv.user_call_targets[0x401008] = [0x402200]
    fp = il.Variable("fp")
    bv.add_function(MAIN, "main", parameter_vars=[fp], instructions=[
        il.call([], il.const_ptr(0x402100), [il.address_of(a), il.address_of(b), il.const(16), il.const(0)], address=0x401004),
        il.call([], r(fp, 0), [il.address_of(b)], address=0x401008),
    ])
    rules = default_rules()
    options = adapter.ExtractOptions(writes_args=rules.writer())
    program, stats = adapter.extract_program(bv, options)
    assert stats.thunks == 43
    examined = []
    target = adapter._thunk_target

    def counting(ctx, func):
        examined.append(adapter._start(func))
        return target(ctx, func)

    monkeypatch.setattr(adapter, "_thunk_target", counting)
    names = []
    for address in (0x401004, 0x401008):
        (info,) = adapter.inspect_address(bv, address, options)
        sites = [site for site in program.call_sites if site.address == address and site.is_call]
        assert info.callee_name == sites[0].callee_name and info.call_arguments == len(sites[0].args)
        assert set(info.defined) == {var for site in sites for group in site.writes for var in group}
        names.append(info.callee_name)
    assert names == ["recv", "system"]  # through the chain j_j_recv -> j_recv, and through a user call target
    assert set(examined) <= {0x402000, 0x402100, 0x402200} and len(examined) < 10
