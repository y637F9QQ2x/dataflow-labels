"""The memory model, call resolution and the other extractor features, end to end against the fake API.

Each test builds a small program the way Binary Ninja's MLIL SSA shows it,
extracts it, runs the analysis with rules and checks the alerts (or their
absence), so the behavior a user sees is what is tested.
"""

from __future__ import annotations

import pytest

import binaryninja as bn
from binaryninja import mediumlevelil as il

from dataflow_labels import bn_adapter as adapter
from dataflow_labels.core.analysis import analyze
from dataflow_labels.core.models import SSAVar
from dataflow_labels.core.rules import ManualSink, ManualSource, default_rules, parse_rules

MAIN, HELPER, OTHER = 0x401000, 0x401100, 0x401200
RECV, SYSTEM, MEMCPY, VSN, STRLEN = 0x403000, 0x403008, 0x403010, 0x403018, 0x403020


def s(var, version):
    return il.ssa(var, version)


def r(var, version):
    return il.var_ssa(il.ssa(var, version))


def view_with_imports() -> bn.BinaryView:
    bv = bn.BinaryView(b"\x00" * 0x8000, start=0x400000, segments=[
        bn.Segment(0x400000, 0x4000, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable),
        bn.Segment(0x404000, 0x1000, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable),
        bn.Segment(0x405000, 0x1000, bn.SegmentFlag.SegmentReadable),
    ])
    for address, name in ((RECV, "recv"), (SYSTEM, "system"), (MEMCPY, "memcpy"), (VSN, "vsnprintf"), (STRLEN, "strlen")):
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, address, name))
    return bv


def run(bv, rules=None, options=None, **kwargs):
    rules = rules or default_rules()
    program, stats = adapter.extract_program(bv, options or adapter.ExtractOptions(writes_args=rules.writer(kwargs.get("manual", ()))))
    analysis = analyze(program, rules, kwargs.pop("manual", ()), priority=stats.priority, **kwargs)
    return program, stats, analysis


def alerts(analysis, name="system"):
    return [alert for alert in analysis.alerts if alert.site.callee_name == name]


# ------------------------------------------------------------- address-taken locals


@pytest.mark.parametrize("track_memory", [False, True])
def test_recv_into_a_stack_buffer_reaches_system(track_memory):
    """recv(fd, &var_108, 0x100, 0); system(&var_108): the most common path in compiled code."""
    bv = view_with_imports()
    fd, buf, n = il.Variable("fd"), il.Variable("var_108"), il.Variable("n")
    bv.add_function(MAIN, "main", parameter_vars=[fd], instructions=[
        il.call([s(n, 1)], il.imported(RECV), [r(fd, 0), il.address_of(buf), il.const(0x100), il.const(0)], address=0x401004, src_memory=0, output_dest_memory=1),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401008, src_memory=1, output_dest_memory=2),
    ])
    rules = default_rules()
    program, _, analysis = run(bv, rules, adapter.ExtractOptions(track_memory=track_memory, writes_args=rules.writer()))
    (alert,) = alerts(analysis)
    assert alert.param_labels[0][1].names() == ("network",)
    written = SSAVar(MAIN, "<var_108 after 0x401004>", 0)
    assert analysis.labels[written].names() == ("network",)
    assert program.defs[written].address == 0x401004  # the recv call is what gets highlighted
    (trace,) = alert.traces
    assert trace.origin.text == "recv argument 1 (source rule)" and trace.origin.address == 0x401004
    assert trace.steps[-1].text == "system argument 0" and trace.steps[-1].address == 0x401008


def test_aliased_reads_and_writes_of_a_local():
    """scanf("%d", &x); y = x (an aliased read); system(y)."""
    bv = view_with_imports()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403028, "scanf"))
    x, y, z = il.Variable("x"), il.Variable("y"), il.Variable("z")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(0x403028), [il.const_ptr(0x405000), il.address_of(x)], address=0x401004),
        il.set_var(s(y, 1), il.var_aliased(s(x, 2)), address=0x401008),
        il.call([], il.imported(SYSTEM), [r(y, 1)], address=0x40100C),
        il.set_var_aliased(s(x, 3), s(x, 2), il.const(0), address=0x401010),
        il.set_var(s(z, 1), il.var_aliased(s(x, 3)), address=0x401014),
    ])
    _, _, analysis = run(bv)
    assert analysis.labels[SSAVar(MAIN, "y", 1)].names() == ("console",)
    assert alerts(analysis)
    # Writes never remove labels: after "x = 0" the earlier scanf write still reaches z (no strong updates).
    assert analysis.labels[SSAVar(MAIN, "z", 1)].names() == ("console",)


def test_store_through_an_address_taken_local_and_load_back():
    bv = view_with_imports()
    buf, n, c = il.Variable("buf"), il.Variable("n"), il.Variable("c")
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(4), il.const(0)], address=0x401004),
        il.store(il.add(il.address_of(buf), il.const(8)), r(n, 1), src_memory=0, dest_memory=1, address=0x401008),
        il.set_var(s(c, 1), il.load(il.address_of(buf), 1), address=0x40100C),
        il.call([], il.imported(SYSTEM), [r(c, 1)], address=0x401010),
    ])
    _, _, analysis = run(bv)
    assert analysis.labels[SSAVar(MAIN, "c", 1)].names() == ("network",) and alerts(analysis)


# ------------------------------------------------------------------ flow sensitivity


def test_use_before_the_source_call_is_not_reported():
    """system(p#1); recv(fd, p#1, ...): the buffer is filled after system ran."""
    bv = view_with_imports()
    p, fd = il.Variable("p"), il.Variable("fd")
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403030, "malloc"))
    bv.add_function(MAIN, "main", parameter_vars=[fd], instructions=[
        il.call([s(p, 1)], il.imported(0x403030), [il.const(0x100)], address=0x401000),
        il.call([], il.imported(SYSTEM), [r(p, 1)], address=0x401004),
        il.call([], il.imported(RECV), [r(fd, 0), r(p, 1), il.const(0x100), il.const(0)], address=0x401008),
    ])
    program, _, analysis = run(bv)
    assert alerts(analysis) == []
    assert not analysis.labels[SSAVar(MAIN, "p", 1)]  # the pointer itself is never labeled
    labeled = [var for var, labels in analysis.labels.items() if labels]
    assert labeled == [SSAVar(MAIN, "<*p#1 after 0x401008>", 0)] and program.defs[labeled[0]].address == 0x401008


def test_a_loop_brings_the_buffer_back_to_an_earlier_use():
    """loop: system(p); recv(fd, p); goto loop -- the second iteration's system sees the data."""
    bv = view_with_imports()
    p, fd = il.Variable("p"), il.Variable("fd")
    instructions = [
        il.call([], il.imported(SYSTEM), [r(p, 1)], address=0x401004),
        il.call([], il.imported(RECV), [r(fd, 0), r(p, 1), il.const(0x100), il.const(0)], address=0x401008),
        il.goto(0, address=0x40100C),
        il.ret([], address=0x401010),
    ]
    bv.add_function(MAIN, "main", parameter_vars=[fd], instructions=instructions, blocks=[(0, 3, [0, 1]), (3, 4, [])])
    _, _, analysis = run(bv)
    assert len(alerts(analysis)) == 1


def test_branches_only_see_writes_on_their_paths():
    """if (...) { recv(fd, p) } else { system(p) }: the else branch never sees the data."""
    bv = view_with_imports()
    p, fd = il.Variable("p"), il.Variable("fd")
    instructions = [
        il.if_(r(fd, 0), 1, 2, address=0x401000),
        il.call([], il.imported(RECV), [r(fd, 0), r(p, 1), il.const(1), il.const(0)], address=0x401004),
        il.call([], il.imported(SYSTEM), [r(p, 1)], address=0x401008),
        il.call([], il.imported(SYSTEM), [r(p, 1)], address=0x40100C),
    ]
    blocks = [(0, 1, [1, 2]), (1, 2, [3]), (2, 3, [3]), (3, 4, [])]
    bv.add_function(MAIN, "main", parameter_vars=[fd], instructions=instructions, blocks=blocks)
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == [0x40100C]


# ---------------------------------------------------------------- interprocedural


def test_callee_writes_through_its_parameter():
    """fill(out) { recv(fd, out) }  main { fill(&buf); system(&buf) }."""
    bv = view_with_imports()
    out, buf = il.Variable("out"), il.Variable("buf")
    bv.add_function(HELPER, "fill", parameter_vars=[out], instructions=[
        il.call([], il.imported(RECV), [il.const(3), r(out, 0), il.const(16), il.const(0)], address=0x401104),
        il.ret([], address=0x401108),
    ])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.const_ptr(HELPER), [il.address_of(buf)], address=0x401004),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401008),
    ])
    program, _, analysis = run(bv)
    (alert,) = alerts(analysis)
    assert program.functions[HELPER].param_writes == ((0, (SSAVar(HELPER, "<*out#0 after 0x401104>", 0),)),)
    vias = [step.text for step in alert.traces[0].steps]
    assert vias[0] == "recv argument 1 (source rule)"
    assert any(text.startswith("written by the callee: <buf after 0x401004>") for text in vias)


def test_callee_stores_through_a_derived_pointer():
    """set(out) { p = out + 8; *p = recv_result }: the caller's buffer gets the label."""
    bv = view_with_imports()
    out, p, n, buf = il.Variable("out"), il.Variable("p"), il.Variable("n"), il.Variable("buf")
    bv.add_function(HELPER, "set", parameter_vars=[out], instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(1), il.const(0)], address=0x401104),
        il.set_var(s(p, 1), il.add(r(out, 0), il.const(8)), address=0x401108),
        il.store(r(p, 1), r(n, 1), src_memory=0, dest_memory=1, address=0x40110C),
    ])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.const_ptr(HELPER), [il.address_of(buf)], address=0x401004),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401008),
    ])
    _, _, analysis = run(bv)
    assert len(alerts(analysis)) == 1


def test_value_and_memory_reach_a_callee_separately():
    """main fills buf and passes it to use(p), which stores to p[i] and calls system(p).

    The callee's parameter is the pointer (not labeled); the memory it points
    to is.  So system(p) alerts, but the store address p + 1 does not.
    """
    bv = view_with_imports()
    p, buf = il.Variable("p"), il.Variable("buf")
    bv.add_function(HELPER, "use", parameter_vars=[p], instructions=[
        il.store(il.add(r(p, 0), il.const(1)), il.const(0), src_memory=0, dest_memory=1, address=0x401104),
        il.call([], il.imported(SYSTEM), [r(p, 0)], address=0x401108),
    ])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        il.call([], il.const_ptr(HELPER), [il.address_of(buf)], address=0x401008),
    ])
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == [0x401108]
    assert not [alert for alert in analysis.alerts if alert.site.kind == "store-address"]
    assert not analysis.labels[SSAVar(HELPER, "p", 0)]
    assert analysis.labels[SSAVar(HELPER, "<*p#0 at entry>", 0)].names() == ("network",)


def test_loaded_index_reaches_a_store_address_sink():
    bv = view_with_imports()
    buf, i, table = il.Variable("buf"), il.Variable("i"), il.Variable("table")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        il.set_var(s(i, 1), il.load(il.address_of(buf), 1), address=0x401008),
        il.store(il.add(r(table, 0), r(i, 1)), il.const(0), src_memory=1, dest_memory=2, address=0x40100C),
    ])
    _, _, analysis = run(bv)
    (alert,) = [alert for alert in analysis.alerts if alert.site.kind == "store-address"]
    assert alert.site.address == 0x40100C and alert.rule.name == "write address"


# ------------------------------------------------------------------------- globals


def test_globals_join_functions():
    """reader() { recv(fd, &g_buf) }  runner() { system(&g_buf) }."""
    bv = view_with_imports()
    bv.data_vars[0x404000] = bn.DataVariable(0x404000, 0x100)
    bv.add_function(HELPER, "reader", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.const_ptr(0x404000), il.const(16), il.const(0)], address=0x401104),
    ])
    bv.add_function(OTHER, "runner", instructions=[
        il.call([], il.imported(SYSTEM), [il.add(il.const_ptr(0x404000), il.const(4))], address=0x401204),
    ])
    program, _, analysis = run(bv)
    (alert,) = alerts(analysis)
    assert alert.site.func == OTHER
    proxy = SSAVar(OTHER, "<global 0x404000>", 0)
    assert analysis.labels[proxy].names() == ("network",) and proxy in program.contents
    assert any(step.text.startswith("global ") for step in alert.traces[0].steps)


def test_read_only_data_and_code_are_not_objects():
    bv = view_with_imports()
    bv.add_function(HELPER, "f", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.const_ptr(0x405010), il.const(16), il.const(0)], address=0x401104),
        il.call([], il.imported(SYSTEM), [il.const_ptr(0x405010)], address=0x401108),
        il.call([], il.imported(SYSTEM), [il.const_ptr(HELPER)], address=0x40110C),
        il.call([], il.imported(SYSTEM), [il.const_ptr(0x9999999)], address=0x401110),
    ])
    program, _, analysis = run(bv)
    assert alerts(analysis) == [] and not any(var.name.startswith("<global") for var in program.defs)


# ------------------------------------------------------------------ aliasing memory


def test_track_memory_only_aliases_pointers_of_unknown_origin():
    """*q = data; x = *p.  Different roots alias only with trackMemory; a named local never does."""
    bv = view_with_imports()
    p, q, n, x, y, local = il.Variable("p"), il.Variable("q"), il.Variable("n"), il.Variable("x"), il.Variable("y"), il.Variable("local")
    bv.add_function(MAIN, "f", parameter_vars=[p, q], instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(1), il.const(0)], address=0x401004, src_memory=0, output_dest_memory=1),
        il.store(r(q, 0), r(n, 1), src_memory=1, dest_memory=2, address=0x401008),
        il.set_var(s(x, 1), il.load(r(p, 0), 2), address=0x40100C),
        il.set_var(s(y, 1), il.load(il.address_of(local), 2), address=0x401010),
    ])
    rules = default_rules()
    _, _, plain = run(bv, rules, adapter.ExtractOptions(writes_args=rules.writer()))
    assert not plain.labels[SSAVar(MAIN, "x", 1)]
    _, _, tracked = run(bv, rules, adapter.ExtractOptions(track_memory=True, writes_args=rules.writer()))
    assert tracked.labels[SSAVar(MAIN, "x", 1)].names() == ("network",)
    assert not tracked.labels[SSAVar(MAIN, "y", 1)]


# -------------------------------------------------------------------------- thunks


def test_calls_through_thunks_reach_the_import():
    """A PLT stub ``recv`` (jump [GOT]) and a j_ wrapper are resolved, not analyzed, and alert once."""
    bv = view_with_imports()
    got = 0x404800
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, got, "system"))
    bv.add_function(0x402000, "system", instructions=[il.MediumLevelILInstruction("MLIL_JUMP", 0x402000, dest=il.load(il.const_ptr(got), 0))])
    bv.add_function(0x402010, "j_system", instructions=[il.tailcall([], il.const_ptr(0x402000), [], address=0x402010)])
    p, n = il.Variable("p"), il.Variable("n")
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.address_of(p), il.const(16), il.const(0)], address=0x401004),
        il.call([], il.const_ptr(0x402010), [il.address_of(p)], address=0x401008),
    ])
    program, stats, analysis = run(bv)
    assert stats.thunks == 2 and sorted(program.functions) == [MAIN]
    site = next(site for site in program.call_sites if site.address == 0x401008 and site.is_call)
    assert site.callee is None and site.callee_name == "system"
    assert [alert.site.address for alert in alerts(analysis)] == [0x401008]


def test_thunk_to_an_analyzed_function_uses_its_summary():
    bv = view_with_imports()
    a, y, n, out = il.Variable("a"), il.Variable("y"), il.Variable("n"), il.Variable("out")
    bv.add_function(HELPER, "real", parameter_vars=[a], instructions=[il.set_var(s(y, 1), r(a, 0), address=0x401104), il.ret([r(y, 1)], address=0x401108)])
    bv.add_function(0x402000, "j_real", is_thunk=True, instructions=[il.tailcall([], il.const_ptr(HELPER), [], address=0x402000)])
    bv.add_function(0x402100, "not_a_thunk", is_thunk=False, instructions=[il.tailcall([], il.const_ptr(HELPER), [], address=0x402100)])
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(16), il.const(0)], address=0x401004),
        il.call([s(out, 1)], il.const_ptr(0x402000), [r(n, 1)], address=0x401008),
    ])
    program, stats, analysis = run(bv, unknown_calls="drop")
    assert stats.thunks == 1 and 0x402100 in program.functions
    assert program.defs[SSAVar(MAIN, "out", 1)].callee == HELPER
    assert analysis.labels[SSAVar(MAIN, "out", 1)].names() == ("network",)


# ----------------------------------------------------------------- indirect calls


def _indirect_call(dest, address, params, output=None):
    return il.call([] if output is None else [output], dest, params, address=address)


def test_indirect_calls_are_resolved_from_value_information():
    bv = view_with_imports()
    fp, buf, n, sel = il.Variable("fp"), il.Variable("buf"), il.Variable("n"), il.Variable("sel")
    known = r(fp, 1)
    known.value = bn.RegisterValue(bn.RegisterValueType.ImportedAddressValue, SYSTEM)
    choice = r(sel, 1)
    choice.possible_values = bn.PossibleValueSet(bn.RegisterValueType.InSetOfValues, values={SYSTEM, STRLEN})
    user = r(fp, 2)
    bv.user_call_targets[0x401010] = [SYSTEM]
    unknown = r(fp, 3)
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        _indirect_call(known, 0x401008, [il.address_of(buf)]),
        _indirect_call(choice, 0x40100C, [il.address_of(buf)], s(n, 2)),
        _indirect_call(user, 0x401010, [il.address_of(buf)]),
        _indirect_call(unknown, 0x401014, [il.address_of(buf)]),
    ])
    program, stats, analysis = run(bv)
    assert stats.resolved_indirect == 3 and stats.unresolved_indirect == 1
    assert sorted(alert.site.address for alert in alerts(analysis)) == [0x401008, 0x40100C, 0x401010]
    at_choice = [site for site in program.call_sites if site.address == 0x40100C and site.is_call]
    assert sorted(site.callee_name for site in at_choice) == ["strlen", "system"]
    # The result of a multi-target call joins the results of every target.
    assert program.defs[SSAVar(MAIN, "n", 2)].kind.value == "phi"
    pseudo = [site for site in program.call_sites if site.kind == "indirect-call"]
    assert [site.address for site in pseudo] == [0x401014]


def test_unresolved_call_target_sink():
    bv = view_with_imports()
    buf, fp = il.Variable("buf"), il.Variable("fp")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        il.set_var(s(fp, 1), il.load(il.address_of(buf), 0), address=0x401008),
        il.call([], r(fp, 1), [], address=0x40100C),
        il.MediumLevelILInstruction("MLIL_JUMP", 0x401010, dest=r(fp, 1)),
    ])
    _, _, analysis = run(bv)
    kinds = sorted((alert.site.kind, alert.rule.severity) for alert in analysis.alerts)
    assert kinds == [("indirect-call", "high"), ("indirect-jump", "high")]


def test_syscalls_are_named_by_the_platform():
    bv = view_with_imports()
    bv.system_calls[59] = "sys_execve"
    buf, path = il.Variable("buf"), il.Variable("path")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        il.syscall([], [il.const(59), il.address_of(buf), il.const(0), il.const(0)], address=0x401008),
        il.syscall([], [il.const(60), il.address_of(buf)], address=0x40100C),
        il.syscall([], [r(path, 1)], address=0x401010),
    ])
    program, stats, analysis = run(bv)
    names = {site.address: site.callee_name for site in program.call_sites if site.is_call}
    assert names[0x401008] == "execve" and names[0x40100C] == "syscall" and names[0x401010] == "syscall"
    assert stats.named_syscalls == 1
    execve = next(site for site in program.call_sites if site.address == 0x401008)
    assert len(execve.args) == 3  # the call number is not an argument of execve
    assert [alert.site.address for alert in alerts(analysis, "execve")] == [0x401008]


# ------------------------------------------------------------------------ varargs


def test_variadic_wrapper_passes_its_arguments_to_a_va_list_call():
    """log_cmd(fmt, ...) { vsnprintf(buf, 64, fmt, ap); system(buf) }  main: log_cmd("%s", recv'd)."""
    bv = view_with_imports()
    fmt, ap, buf, data = il.Variable("fmt"), il.Variable("ap"), il.Variable("buf"), il.Variable("data")
    bv.add_function(HELPER, "log_cmd", parameter_vars=[fmt], variadic=True, instructions=[
        il.call([], il.imported(VSN), [il.address_of(buf), il.const(64), r(fmt, 0), r(ap, 1)], address=0x401104),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401108),
    ])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.address_of(data), il.const(16), il.const(0)], address=0x401004),
        il.call([], il.const_ptr(HELPER), [il.const_ptr(0x405000), il.address_of(data)], address=0x401008),
    ])
    program, _, analysis = run(bv)
    assert program.functions[HELPER].varargs == 1
    vsn = next(site for site in program.call_sites if site.address == 0x401104)
    assert SSAVar(HELPER, "<varargs>", 0) in vsn.args[3]
    (alert,) = alerts(analysis)
    assert alert.site.func == HELPER
    assert any(step.text.startswith("parameter <varargs>") for step in alert.traces[0].steps)


# ------------------------------------------------------------------- identity


def test_two_variables_with_one_name_stay_apart():
    bv = view_with_imports()
    first, second, n = il.Variable("x"), il.Variable("x"), il.Variable("n")
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(1), il.const(0)], address=0x401004),
        il.set_var(s(first, 1), r(n, 1), address=0x401008),
        il.set_var(s(second, 1), il.const(0), address=0x40100C),
        il.call([], il.imported(SYSTEM), [r(second, 1)], address=0x401010),
    ])
    program, stats, analysis = run(bv)
    assert SSAVar(MAIN, "x", 1) in program.defs and SSAVar(MAIN, "x~2", 1) in program.defs
    assert stats.renamed_variables == 1 and alerts(analysis) == []
    assert analysis.labels[SSAVar(MAIN, "x", 1)].names() == ("network",)


# ----------------------------------------------------------- budgets and scope


def _call_chain_view():
    """start -> a -> reader (recv); unrelated functions at low addresses."""
    bv = view_with_imports()
    for index in range(4):
        bv.add_function(0x400100 + index * 0x10, f"crt_{index}", instructions=[il.ret([], address=0x400100 + index * 0x10)])
    bv.add_function(HELPER, "reader", instructions=[il.call([], il.imported(RECV), [il.const(3), il.const(0), il.const(1), il.const(0)], address=0x401104)])
    bv.add_function(OTHER, "a", instructions=[il.call([], il.const_ptr(HELPER), [], address=0x401204)])
    bv.add_function(MAIN, "start", instructions=[il.call([], il.const_ptr(OTHER), [], address=0x401004)])
    return bv


def test_function_budget_keeps_the_functions_near_sources_and_sinks():
    bv = _call_chain_view()
    rules = default_rules()
    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(max_functions=2, relevant=rules.mentions))
    assert sorted(program.functions) == [HELPER, OTHER]
    assert stats.over_limit == 5 and stats.priority[:2] == (HELPER, OTHER) and stats.relevant_skipped == ()
    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(max_functions=2))
    assert sorted(program.functions) == [0x400100, 0x400110]  # without rules: address order
    tight, stats = adapter.extract_program(bv, adapter.ExtractOptions(max_functions=1, relevant=lambda name: name in ("recv", "start")))
    assert list(tight.functions) == [MAIN] and stats.relevant_skipped == ("reader",)
    assert stats.as_dict()["extract_relevant_skipped_names"] == "reader"


def test_scope_limits_the_run_to_reachable_functions():
    bv = _call_chain_view()
    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(roots=(OTHER,)))
    assert sorted(program.functions) == [HELPER, OTHER] and stats.out_of_scope == 5


def test_only_writes_the_rules_can_label_are_modelled():
    bv = view_with_imports()
    buf = il.Variable("buf")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(STRLEN), [il.address_of(buf)], address=0x401004),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401008),
    ])
    rules = default_rules()
    precise, _ = adapter.extract_program(bv, adapter.ExtractOptions(writes_args=rules.writer()))
    assert not precise.contents  # strlen writes nothing, so system reads nothing back
    everything, _ = adapter.extract_program(bv)
    assert SSAVar(MAIN, "<buf before 0x401008>", 0) in everything.contents
    manual = rules.writer([ManualSource(0x401004, "network", "arg", 0)])
    by_hand, _ = adapter.extract_program(bv, adapter.ExtractOptions(writes_args=manual))
    assert SSAVar(MAIN, "<buf after 0x401004>", 0) in by_hand.defs

    def broken(*args):
        raise RuntimeError("predicate failed")

    defensive, _ = adapter.extract_program(bv, adapter.ExtractOptions(writes_args=broken))
    assert defensive.contents  # a failing predicate falls back to "may write"


def test_manual_sources_and_sinks_at_calls():
    """A custom read wrapper and an unknown dangerous call, marked by hand."""
    bv = view_with_imports()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403040, "my_read"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403048, "run_it"))
    buf, arg = il.Variable("buf"), il.Variable("arg")
    bv.add_function(HELPER, "handler", parameter_vars=[arg], instructions=[il.call([], il.imported(0x403048), [r(arg, 0)], address=0x401104)])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(0x403040), [il.address_of(buf)], address=0x401004),
        il.call([], il.imported(0x403048), [il.const(1), il.address_of(buf)], address=0x401008),
    ])
    rules = parse_rules('{"version": 1, "labels": [{"name": "input"}]}')
    manual = [ManualSource(0x401004, "input", "arg", 0), ManualSource(HELPER, "input", "param", 0), ManualSource(0x999, "input", "arg", 1)]
    sinks = [ManualSink(0x401008, (1,), "critical"), ManualSink(0x401104, (), "low")]
    program, _ = adapter.extract_program(bv, adapter.ExtractOptions(writes_args=rules.writer(manual)))
    analysis = analyze(program, rules, manual, manual_sinks=sinks)
    found = sorted((alert.site.address, alert.rule.severity) for alert in analysis.alerts)
    assert found == [(0x401008, "critical"), (0x401104, "low")]
    assert analysis.seeds.unmatched_manual == (ManualSource(0x999, "input", "arg", 1),)


# -------------------------------------------------------------------- sanitizers


def test_sanitizers_clean_results_and_buffers():
    bv = view_with_imports()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403050, "escape"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403058, "clean_in_place"))
    buf, e, n = il.Variable("buf"), il.Variable("e"), il.Variable("n")
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        il.call([s(e, 1)], il.imported(0x403050), [r(n, 1)], address=0x401008),
        il.call([], il.imported(SYSTEM), [r(e, 1)], address=0x40100C),
        il.call([], il.imported(0x403058), [il.address_of(buf)], address=0x401010),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401014),
    ])
    rules = parse_rules(
        '{"version": 1, "labels": [{"name": "net"}], '
        '"sources": [{"function": "recv", "label": "net", "target": "args", "indices": [1]}, {"function": "recv", "label": "net"}], '
        '"propagators": [{"function": "clean_in_place", "from": [0], "to": [0]}], '
        '"sanitizers": [{"function": "escape"}, {"function": "clean_in_place", "args": [0]}], '
        '"sinks": [{"function": "system", "params": [0], "severity": "high"}]}'
    )
    _, _, analysis = run(bv, rules)
    assert not analysis.labels[SSAVar(MAIN, "e", 1)]
    assert not analysis.labels[SSAVar(MAIN, "<buf after 0x401010>", 0)]
    # The sanitizer cleans what it writes; the recv write still reaches the second system (weak updates).
    assert [alert.site.address for alert in alerts(analysis)] == [0x401014]


# ---------------------------------------------------------------------- inspection


def test_inspect_address(sample_view):
    (info,) = adapter.inspect_address(sample_view, 0x401004)
    assert info.function == MAIN and not info.function_start and info.call_arguments == 4 and info.callee_name == "recv"
    assert SSAVar(MAIN, "n", 1) in info.defined and SSAVar(MAIN, "<*buf#1 after 0x401004>", 0) in info.defined
    assert SSAVar(MAIN, "fd", 0) in info.used
    (at_system,) = adapter.inspect_address(sample_view, 0x401008)
    assert at_system.defined == () and SSAVar(MAIN, "<*buf#1 before 0x401008>", 0) in at_system.used
    (entry,) = adapter.inspect_address(sample_view, HELPER)
    assert entry.function_start and entry.parameters == (SSAVar(HELPER, "arg1", 0), SSAVar(HELPER, "<*arg1#0 at entry>", 0))
    assert adapter.inspect_address(sample_view, 0x10) == []
    sample_view.get_function_at(MAIN).mlil_error = RuntimeError("gone")
    assert adapter.inspect_address(sample_view, 0x401004) == []


def test_analysis_state_and_binary_context(sample_view):
    assert adapter.analysis_idle(sample_view)
    sample_view.analysis_progress = bn.AnalysisProgress(bn.AnalysisState.AnalyzeState)
    assert not adapter.analysis_idle(sample_view)
    assert adapter.analysis_idle(object())
    sample_view.file.filename = "/samples/server.bndb"
    context = adapter.binary_context(sample_view)
    assert context["name"] == "server.bndb" and context["path"] == "/samples/server.bndb"
    import hashlib

    assert context["sha256"] == hashlib.sha256(b"\x00" * 0x4000).hexdigest()
    assert adapter.binary_context(object()) == {}


# ------------------------------------------------------------------- annotations


def test_tags_are_added_and_removed(sample_view):
    from dataflow_labels.core.analysis import PlannedAnnotation

    main = sample_view.get_function_at(MAIN)
    applied = adapter.apply_annotations(sample_view, [PlannedAnnotation(0x401008, MAIN, None, None, "Dataflow Labels: critical sink system")])
    assert sample_view.get_tag_type(adapter.TAG_TYPE_NAME) is not None
    (tag,) = main.get_tags_at(0x401008)
    assert tag.data == "Dataflow Labels: critical sink system" and applied[0].tag == tag.data
    again = adapter.apply_annotations(sample_view, [PlannedAnnotation(0x401008, MAIN, None, None, tag.data)])
    assert again == () and len(main.get_tags_at(0x401008)) == 1  # not added twice
    assert adapter.clear_annotations(sample_view, applied) == 1 and main.get_tags_at(0x401008) == []
    assert adapter.clear_annotations(sample_view, applied) == 0
    applied = adapter.apply_annotations(sample_view, [PlannedAnnotation(0x401008, MAIN, None, None, "t")])
    assert sample_view.undo() and main.get_tags_at(0x401008) == []

    class NoTags:
        def get_function_at(self, address):
            return main

        def get_tag_type(self, name):
            raise RuntimeError("no tags")

    assert adapter.apply_annotations(NoTags(), [PlannedAnnotation(0x401008, MAIN, None, None, "t")]) == ()


def test_metadata_for_manual_sinks_and_rules_origin(sample_view):
    assert adapter.load_manual_sinks(sample_view) == ()
    adapter.store_manual_sinks(sample_view, [ManualSink(2, (1,), "low"), ManualSink(1)])
    assert adapter.load_manual_sinks(sample_view) == (ManualSink(1), ManualSink(2, (1,), "low"))
    adapter.store_manual_sinks(sample_view, [])
    assert adapter.MANUAL_SINKS_KEY not in sample_view.metadata
    assert adapter.load_rules_origin(sample_view) == ""
    adapter.store_rules_origin(sample_view, '{"path": "x"}')
    assert adapter.load_rules_origin(sample_view) == '{"path": "x"}'
    sample_view.store_metadata(adapter.RULES_ORIGIN_KEY, 5)
    assert adapter.load_rules_origin(sample_view) == ""
    adapter.store_rules_origin(sample_view, "")
    assert adapter.RULES_ORIGIN_KEY not in sample_view.metadata


def test_value_target_helpers_tolerate_odd_objects():
    class Odd:
        @property
        def value(self):
            raise RuntimeError("no value")

        possible_values = bn.PossibleValueSet(bn.RegisterValueType.ConstantPointerValue, value=0x1234)

    assert adapter._value_targets(Odd(), 4) == [0x1234]
    many = type("Many", (), {"value": None, "possible_values": bn.PossibleValueSet(bn.RegisterValueType.InSetOfValues, values=set(range(10)))})()
    assert adapter._value_targets(many, 4) == []
    assert adapter._value_targets(object(), 4) == []
    assert adapter._is_variadic(type("F", (), {"has_variable_arguments": True})())
    assert not adapter._is_variadic(object())
    assert adapter._variable_identity(type("V", (), {"identifier": True, "source_type": 1, "index": 2, "storage": 3})()) == ("parts", (1, 2, 3))
    assert adapter._variable_identity(type("V", (), {"name": "q"})())[0] == "name"


def test_tail_calls_that_change_arguments_are_not_thunks():
    bv = view_with_imports()
    a, b = il.Variable("a"), il.Variable("b")
    bv.add_function(0x402000, "pass", parameter_vars=[a, b], instructions=[il.tailcall([], il.const_ptr(HELPER), [r(a, 0), r(b, 0)], address=0x402000)])
    bv.add_function(0x402100, "swap", parameter_vars=[a, b], instructions=[il.tailcall([], il.const_ptr(HELPER), [r(b, 0), r(a, 0)], address=0x402100)])
    bv.add_function(0x402200, "more", parameter_vars=[a], instructions=[il.tailcall([], il.const_ptr(HELPER), [r(a, 0), il.const(1)], address=0x402200)])
    bv.add_function(0x402300, "edit", parameter_vars=[a], instructions=[il.tailcall([], il.const_ptr(HELPER), [il.add(r(a, 0), il.const(1))], address=0x402300)])
    bv.add_function(HELPER, "target", parameter_vars=[a, b], instructions=[il.ret([r(a, 0)], address=0x401104)])
    program, stats = adapter.extract_program(bv)
    assert stats.thunks == 1 and 0x402000 not in program.functions
    assert {0x402100, 0x402200, 0x402300} <= set(program.functions)


def test_thunk_checks_hold_even_when_binary_ninja_says_thunk():
    """Binary Ninja's is_thunk only means 'one block ending in a tail call'."""
    bv = view_with_imports()
    a, rdi, rsi = il.Variable("a"), il.Variable("rdi"), il.Variable("rsi")
    bv.add_function(0x402000, "die", is_thunk=True, instructions=[il.tailcall([], il.imported(SYSTEM), [il.const(1)], address=0x402000)])
    bv.add_function(0x402100, "untyped_stub", instructions=[il.tailcall([], il.imported(RECV), [r(rdi, 0), r(rsi, 0)], address=0x402100)])
    bv.add_function(0x402200, "twice", instructions=[il.tailcall([], il.imported(RECV), [r(rdi, 0), r(rdi, 0)], address=0x402200)])
    bv.add_function(0x402300, "too_many", parameter_vars=[a], instructions=[il.tailcall([], il.imported(RECV), [r(a, 0), r(rsi, 0)], address=0x402300)])
    program, stats = adapter.extract_program(bv)
    assert sorted(program.functions) == [0x402000, 0x402200, 0x402300] and stats.thunks == 1


def test_inspection_matches_the_run_for_calls_to_analyzed_functions():
    bv = view_with_imports()
    out, buf = il.Variable("out"), il.Variable("buf")
    bv.add_function(HELPER, "fill", parameter_vars=[out], instructions=[
        il.call([], il.imported(RECV), [il.const(3), r(out, 0), il.const(16), il.const(0)], address=0x401104),
    ])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.const_ptr(HELPER), [il.address_of(buf)], address=0x401004),
        il.call([], il.imported(SYSTEM), [il.address_of(buf)], address=0x401008),
    ])
    rules = default_rules()
    program, _ = adapter.extract_program(bv, adapter.ExtractOptions(writes_args=rules.writer()))
    (info,) = adapter.inspect_address(bv, 0x401008, adapter.ExtractOptions(writes_args=rules.writer()))
    seen = SSAVar(MAIN, "<buf before 0x401008>", 0)
    assert seen in program.contents and seen in info.used


def test_a_callee_that_only_writes_its_buffer_raises_no_store_alert():
    """clear(p) { p[0] = 0; } called with a received buffer: the store address is not labeled."""
    bv = view_with_imports()
    p, buf = il.Variable("p"), il.Variable("buf")
    bv.add_function(HELPER, "clear", parameter_vars=[p], instructions=[
        il.store(r(p, 0), il.const(0), src_memory=0, dest_memory=1, address=0x401104),
    ])
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.imported(RECV), [il.const(3), il.address_of(buf), il.const(16), il.const(0)], address=0x401004),
        il.call([], il.const_ptr(HELPER), [il.address_of(buf)], address=0x401008),
    ])
    program, _, analysis = run(bv)
    assert program.functions[HELPER].param_contents == ((0, SSAVar(HELPER, "<*p#0 at entry>", 0)),)
    assert analysis.alerts == () and not analysis.labels[SSAVar(HELPER, "p", 0)]
