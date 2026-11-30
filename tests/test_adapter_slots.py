"""Pointers kept in memory slots, buffers reachable through structures, default writes and result memory.

Each test builds the MLIL SSA Binary Ninja shows for a common pattern, runs
the extractor and the analysis with the built-in rules and checks the alerts
the user would see (or their absence).
"""

from __future__ import annotations

import pytest

import binaryninja as bn
from binaryninja import mediumlevelil as il

from dataflow_labels import bn_adapter as adapter
from dataflow_labels.core.analysis import analyze
from dataflow_labels.core.memory import MAX_DEREF_DEPTH, deref_depth
from dataflow_labels.core.models import Kind, SSAVar
from dataflow_labels.core.rules import ManualSource, default_rules

MAIN, HELPER, OTHER = 0x401000, 0x401100, 0x401200
RECV, SYSTEM, MEMCPY, WSARECV, RECVMSG, COPY, GETENV, STRCPY = (
    0x403000, 0x403008, 0x403010, 0x403018, 0x403020, 0x403028, 0x403030, 0x403038,
)
G_PTR = 0x404010


def s(var, version):
    return il.ssa(var, version)


def r(var, version):
    return il.var_ssa(il.ssa(var, version))


def view() -> bn.BinaryView:
    bv = bn.BinaryView(b"\x00" * 0x8000, start=0x400000, segments=[
        bn.Segment(0x400000, 0x4000, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable),
        bn.Segment(0x404000, 0x1000, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable),
        bn.Segment(0x405000, 0x1000, bn.SegmentFlag.SegmentReadable),
    ])
    names = (
        (RECV, "recv"), (SYSTEM, "system"), (MEMCPY, "memcpy"), (WSARECV, "WSARecv"), (RECVMSG, "recvmsg"),
        (COPY, "custom_copy"), (GETENV, "getenv"), (STRCPY, "strcpy"),
    )
    for address, name in names:
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, address, name))
    return bv


def options(rules=None, **extra) -> adapter.ExtractOptions:
    rules = rules or default_rules()
    return adapter.ExtractOptions(writes_args=rules.writer(), deep_writes_args=rules.deep_writer(), **extra)


def run(bv, *, manual=(), unknown_writes=False, **extra):
    rules = default_rules()
    program, stats = adapter.extract_program(
        bv,
        adapter.ExtractOptions(
            writes_args=rules.writer(manual), deep_writes_args=rules.deep_writer(manual), unknown_writes=unknown_writes, **extra
        ),
    )
    analysis = analyze(program, rules, manual, priority=stats.priority, unknown_writes=unknown_writes)
    return program, stats, analysis


def alerts(analysis, name="system"):
    return [alert for alert in analysis.alerts if alert.site.callee_name == name]


def recv(buffer, address, fd=None):
    return il.call([], il.imported(RECV), [fd if fd is not None else il.const(3), buffer, il.const(16), il.const(0)], address=address, src_memory=0, output_dest_memory=1)


def system(command, address):
    return il.call([], il.imported(SYSTEM), [command], address=address, src_memory=1, output_dest_memory=2)


def member(var, offset, memory=0, version=0):
    """``var->field`` at ``offset``: a load of the pointer stored there."""
    return il.load(il.add(r(var, version), il.const(offset)), memory)


# ------------------------------------------------------------- pointers in slots


@pytest.mark.parametrize("track_memory", [False, True])
def test_a_buffer_kept_in_a_struct_member_is_one_object_across_loads(track_memory):
    """recv(fd, conn->buf, 16, 0); system(conn->buf): two loads of the same slot point into one buffer."""
    bv = view()
    conn = il.Variable("conn")
    bv.add_function(MAIN, "handler", parameter_vars=[conn], instructions=[
        recv(member(conn, 8), 0x401004),
        system(member(conn, 8, 1), 0x401008),
    ])
    program, _, analysis = run(bv, track_memory=track_memory)
    (alert,) = alerts(analysis)
    assert program.defs[SSAVar(MAIN, "<*(*conn#0+0x8) after 0x401004>", 0)].address == 0x401004
    assert SSAVar(MAIN, "<*(*conn#0+0x8) before 0x401008>", 0) in alert.site.args[0]
    if not track_memory:  # with aliased memory the trace may go through <mem> instead
        (trace,) = alert.traces
        assert [step.text for step in trace.steps] == [
            "recv argument 1 (source rule)",
            "<*(*conn#0+0x8) after 0x401004>",
            "<*(*conn#0+0x8) before 0x401008>",
            "system argument 0",
        ]


@pytest.mark.parametrize("track_memory", [False, True])
def test_the_loaded_pointer_assigned_to_variables_first(track_memory):
    """p1 = conn->buf; recv(fd, p1); p2 = conn->buf; system(p2)."""
    bv = view()
    conn, p1, p2 = il.Variable("conn"), il.Variable("p1"), il.Variable("p2")
    bv.add_function(MAIN, "handler", parameter_vars=[conn], instructions=[
        il.set_var(s(p1, 1), member(conn, 8), address=0x401000),
        recv(r(p1, 1), 0x401004),
        il.set_var(s(p2, 1), il.add(member(conn, 8, 1), il.const(0)), address=0x401006),
        system(r(p2, 1), 0x401008),
    ])
    _, _, analysis = run(bv, track_memory=track_memory)
    assert len(alerts(analysis)) == 1
    # The pointer value itself is clean (with aliased memory, the loaded value reads what recv wrote anywhere).
    assert bool(analysis.labels[SSAVar(MAIN, "p2", 1)]) is track_memory


def test_pointer_arithmetic_on_the_slot_address_is_followed():
    """q = conn + 4; p = [q + 4] is the same slot as [conn + 8]; a copy chain of the base is followed too."""
    bv = view()
    conn, q, c2, p = il.Variable("conn"), il.Variable("q"), il.Variable("c2"), il.Variable("p")
    bv.add_function(MAIN, "handler", parameter_vars=[conn], instructions=[
        il.set_var(s(q, 1), il.add(r(conn, 0), il.const(4)), address=0x401000),
        recv(il.load(il.add(r(q, 1), il.const(4)), 0), 0x401004),
        il.set_var(s(c2, 1), il.unary("MLIL_ZX", r(conn, 0)), address=0x401006),
        il.set_var(s(p, 1), il.load(il.binary("MLIL_SUB", il.add(r(c2, 1), il.const(16)), il.const(8)), 1), address=0x401007),
        system(r(p, 1), 0x401008),
    ])
    _, _, analysis = run(bv)
    assert len(alerts(analysis)) == 1


def test_different_slots_do_not_alias():
    """recv(fd, conn->buf); system(conn->name): the two members point to different buffers."""
    bv = view()
    conn = il.Variable("conn")
    bv.add_function(MAIN, "handler", parameter_vars=[conn], instructions=[
        recv(member(conn, 8), 0x401004),
        system(member(conn, 16, 1), 0x401008),
    ])
    _, _, analysis = run(bv)
    assert alerts(analysis) == []


def test_a_use_before_the_fill_is_not_reported():
    bv = view()
    conn = il.Variable("conn")
    bv.add_function(MAIN, "handler", parameter_vars=[conn], instructions=[
        system(member(conn, 8), 0x401004),
        recv(member(conn, 8, 1), 0x401008),
    ])
    _, _, analysis = run(bv)
    assert alerts(analysis) == []


def test_an_unknown_index_is_one_slot_per_base():
    """recv(fd, ctx->bufs[i]); system(ctx->bufs[j]): any element may be any other."""
    bv = view()
    ctx, i, j = il.Variable("ctx"), il.Variable("i"), il.Variable("j")
    bv.add_function(MAIN, "handler", parameter_vars=[ctx, i, j], instructions=[
        recv(il.load(il.add(r(ctx, 0), r(i, 0)), 0), 0x401004),
        system(il.load(il.add(r(ctx, 0), r(j, 0)), 1), 0x401008),
    ])
    program, _, analysis = run(bv)
    assert len(alerts(analysis)) == 1
    assert SSAVar(MAIN, "<*(*ctx#0+?) after 0x401004>", 0) in program.defs


@pytest.mark.parametrize("track_memory", [False, True])
def test_a_buffer_kept_in_a_global_is_shared_by_every_function(track_memory):
    """main: p = [g_ptr]; recv(fd, p)   helper: q = [g_ptr]; system(q)."""
    bv = view()
    p, q = il.Variable("p"), il.Variable("q")
    bv.add_function(MAIN, "main", instructions=[
        il.set_var(s(p, 1), il.load(il.const_ptr(G_PTR), 0), address=0x401000),
        recv(r(p, 1), 0x401004),
    ])
    bv.add_function(HELPER, "helper", instructions=[
        il.set_var(s(q, 1), il.load(il.const_ptr(G_PTR), 0), address=0x401100),
        system(r(q, 1), 0x401108),
    ])
    program, _, analysis = run(bv, track_memory=track_memory)
    (alert,) = alerts(analysis)
    assert alert.site.func == HELPER
    shared = SSAVar(HELPER, "<global *[0x404010]>", 0)
    assert shared in alert.site.args[0] and analysis.labels[shared].names() == ("network",)
    assert SSAVar(MAIN, "<global *[0x404010]>", 0) in program.contents
    (trace,) = alert.traces
    assert trace.steps[0].text == "recv argument 1 (source rule)" and trace.steps[-1].text == "system argument 0"


def test_a_global_slot_in_a_structure_and_its_neighbour():
    """A data variable at 0x404000 holds two pointers: [0x404008] and [0x404010] are different slots."""
    bv = view()
    bv.data_vars[0x404000] = bn.DataVariable(0x404000, 0x20)
    p, q = il.Variable("p"), il.Variable("q")
    bv.add_function(MAIN, "main", instructions=[
        il.set_var(s(p, 1), il.load(il.const_ptr(0x404008), 0), address=0x401000),
        recv(r(p, 1), 0x401004),
        il.set_var(s(q, 1), il.load(il.add(il.const_ptr(0x404000), il.const(0x10)), 1), address=0x401006),
        system(r(q, 1), 0x401008),
        system(il.load(il.add(il.const_ptr(0x404000), il.const(8)), 1), 0x40100C),
    ])
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == [0x40100C]


def test_a_slot_in_read_only_data_is_keyed_by_its_address_in_the_function():
    """A pointer loaded from read-only memory (a constant table) is not a shared slot, but loads of it match."""
    bv = view()
    p = il.Variable("p")
    bv.add_function(MAIN, "main", instructions=[
        il.set_var(s(p, 1), il.load(il.const_ptr(0x405000), 0), address=0x401000),
        recv(r(p, 1), 0x401004),
        system(r(p, 1), 0x401008),
        system(il.load(il.const_ptr(0x405000), 1), 0x40100C),
    ])
    program, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == [0x401008, 0x40100C]
    assert SSAVar(MAIN, "<*loaded@0x401000 after 0x401004>", 0) in program.defs
    assert not any(var.name.startswith("<global") for var in program.defs)


def test_a_struct_member_of_a_local_struct():
    """recv(fd, s.buf) through &s + 8, then system(s.buf) through the same slot."""
    bv = view()
    st = il.Variable("s")
    bv.add_function(MAIN, "main", instructions=[
        recv(il.load(il.add(il.address_of(st), il.const(8)), 0), 0x401004),
        system(il.load_struct(il.address_of(st), 8, 1), 0x401008),
    ])
    program, _, analysis = run(bv)
    assert len(alerts(analysis)) == 1
    assert SSAVar(MAIN, "<*(s+0x8) after 0x401004>", 0) in program.defs


def test_pointers_loaded_in_a_cycle_terminate_and_keep_objects_of_their_own():
    """p = phi(head, next); next = *p; recv(fd, next); system(p): a linked list walk."""
    bv = view()
    p, n, head = il.Variable("p"), il.Variable("next"), il.Variable("head")
    bv.add_function(MAIN, "walk", parameter_vars=[head], instructions=[
        il.phi(s(p, 1), [s(head, 0), s(n, 1)], address=0x401000),
        il.set_var(s(n, 1), il.load(r(p, 1), 0), address=0x401004),
        recv(r(n, 1), 0x401008),
        system(r(p, 1), 0x40100C),
        il.goto(0, address=0x401010),
    ], blocks=[(0, 5, [0])])
    program, stats, analysis = run(bv)
    assert stats.skipped_instructions == 0
    assert SSAVar(MAIN, "<*loaded@0x401004 after 0x401008>", 0) in program.defs
    # The next iteration's node is the one recv filled: its contents reach p through the loop.
    assert [alert.site.address for alert in alerts(analysis)] == [0x40100C]
    again, _ = adapter.extract_program(bv, options())
    assert sorted(again.defs) == sorted(program.defs)  # deterministic


def test_deeply_nested_loads_stay_bounded():
    """****...p: every level is a slot of the level before, up to the nesting limit."""
    bv = view()
    p = il.Variable("p")
    loads = [il.set_var(s(p, 1), il.load(r(p, 0), 0), address=0x401000)]
    for level in range(2, 8):
        loads.append(il.set_var(s(p, level), il.load(r(p, level - 1), 0), address=0x401000 + level))
    loads.append(recv(r(p, 7), 0x401010))
    loads.append(system(r(p, 7), 0x401014))
    bv.add_function(MAIN, "deep", parameter_vars=[p], instructions=loads)
    program, stats, analysis = run(bv)
    assert stats.skipped_instructions == 0 and len(alerts(analysis)) == 1
    extractor = adapter._FunctionExtractor(adapter._Context(bv, options(), adapter.ExtractStats(), None), bv.get_function_at(MAIN), MAIN)
    extractor.run()
    assert extractor.aliases and all(deref_depth(obj) <= MAX_DEREF_DEPTH for objects in extractor.aliases.values() for obj in objects)


def test_loads_of_unkeyable_addresses_keep_the_old_model():
    """An address with an operation the extractor does not model ([f(x)]) gives every load its own object."""
    bv = view()
    x, p = il.Variable("x"), il.Variable("p")
    odd = il.binary("MLIL_MUL", r(x, 0), il.const(8))
    bv.add_function(MAIN, "main", parameter_vars=[x], instructions=[
        recv(il.load(odd, 0), 0x401004),
        system(il.load(il.binary("MLIL_MUL", r(x, 0), il.const(8)), 1), 0x401008),
        il.set_var(s(p, 1), il.load(odd, 1), address=0x40100C),
        system(r(p, 1), 0x401010),
    ])
    _, stats, analysis = run(bv)
    assert stats.skipped_instructions == 0 and alerts(analysis) == []


# -------------------------------------------------------- slots across functions


def _handler_views(caller_body):
    bv = view()
    conn, c2 = il.Variable("conn"), il.Variable("conn")
    bv.add_function(OTHER, "process", parameter_vars=[c2], instructions=[system(member(c2, 8), 0x401204)])
    bv.add_function(HELPER, "fill", parameter_vars=[conn], instructions=caller_body(conn))
    return bv


@pytest.mark.parametrize("address_taint", [True, False])
def test_a_callee_reads_the_buffer_its_caller_filled_through_the_struct(address_taint):
    """fill(conn) { recv(fd, conn->buf); process(conn); }  process(conn) { system(conn->buf); }"""
    bv = _handler_views(lambda conn: [recv(member(conn, 8), 0x401104), il.call([], il.const_ptr(OTHER), [r(conn, 0)], address=0x401108)])
    program, _, analysis = run(bv, address_taint=address_taint)
    (alert,) = alerts(analysis)
    assert alert.site.func == OTHER
    entry = SSAVar(OTHER, "<*conn#0 at entry>", 0)
    assert analysis.labels[entry].names() == ("network",)
    assert program.functions[OTHER].param_contents == ((0, entry),)


@pytest.mark.parametrize("address_taint", [True, False])
def test_a_callee_that_fills_the_buffer_of_its_callers_struct(address_taint):
    """main: fill(&c); process(&c), and main: fill(&c); system(c.buf)."""
    bv = _handler_views(lambda conn: [recv(member(conn, 8), 0x401104)])
    c = il.Variable("c")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.const_ptr(HELPER), [il.address_of(c)], address=0x401004),
        il.call([], il.const_ptr(OTHER), [il.address_of(c)], address=0x401008),
        system(il.load(il.add(il.address_of(c), il.const(8)), 1), 0x40100C),
    ])
    program, _, analysis = run(bv, address_taint=address_taint)
    assert sorted(alert.site.address for alert in alerts(analysis)) == [0x40100C, 0x401204]
    # The callee's write of conn->buf is part of what it writes through its parameter.
    (writes,) = [items for position, items in program.functions[HELPER].param_writes if position == 0]
    assert SSAVar(HELPER, "<*(*conn#0+0x8) after 0x401104>", 0) in writes


def test_a_callee_is_passed_only_what_is_reachable_before_the_call():
    bv = _handler_views(lambda conn: [il.call([], il.const_ptr(OTHER), [r(conn, 0)], address=0x401104), recv(member(conn, 8), 0x401108)])
    _, _, analysis = run(bv)
    assert alerts(analysis) == []


# ------------------------------------------------------------ trackMemory calls


@pytest.mark.parametrize("track_memory, expected", [(False, []), (True, [0x401008])])
def test_track_memory_reaches_call_arguments_of_unknown_origin(track_memory, expected):
    """*p = n (n received); system(q): with aliased memory, q may point where p does."""
    bv = view()
    p, q, n = il.Variable("p"), il.Variable("q"), il.Variable("n")
    bv.add_function(MAIN, "handler", parameter_vars=[p, q], instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(16), il.const(0)], address=0x401000, src_memory=0, output_dest_memory=1),
        il.store(r(p, 0), r(n, 1), src_memory=1, dest_memory=2, address=0x401004),
        il.call([], il.imported(SYSTEM), [r(q, 0)], address=0x401008, src_memory=2, output_dest_memory=3),
        il.call([], il.imported(SYSTEM), [il.const_ptr(0x405000)], address=0x40100C, src_memory=3, output_dest_memory=4),
    ])
    program, _, analysis = run(bv, track_memory=track_memory)
    assert [alert.site.address for alert in alerts(analysis)] == expected
    constant = next(site for site in program.call_sites if site.address == 0x40100C and site.is_call)
    assert constant.args == ((),)  # a constant argument never reads the aliased memory


# ------------------------------------------------------- buffers in structures


def test_wsarecv_fills_the_buffer_stored_into_its_wsabuf():
    """wsabuf.buf = &data; WSARecv(s, &wsabuf, 1, ...); system(&data)."""
    bv = view()
    sock, wsabuf, data = il.Variable("s"), il.Variable("wsabuf"), il.Variable("data")
    bv.add_function(MAIN, "handler", parameter_vars=[sock], instructions=[
        il.MediumLevelILInstruction("MLIL_SET_VAR_ALIASED_FIELD", 0x401000, dest=s(wsabuf, 2), prev=s(wsabuf, 1), offset=8, src=il.address_of(data)),
        il.call([], il.imported(WSARECV), [r(sock, 0), il.address_of(wsabuf), il.const(1), il.const(0), il.const(0), il.const(0), il.const(0)], address=0x401004),
        system(il.address_of(data), 0x401008),
    ])
    program, _, analysis = run(bv)
    (alert,) = alerts(analysis)
    assert alert.traces[0].steps[0].text == "WSARecv argument 1 (source rule)"
    site = next(site for site in program.call_sites if site.address == 0x401004)
    assert {var.name for var in site.writes[1]} == {"<wsabuf after 0x401004>", "<data after 0x401004>"}


@pytest.mark.parametrize(
    "order, expected",
    [("store first", [0x401008]), ("store after", [])],
)
def test_wsarecv_with_a_heap_buffer_stored_through_a_pointer(order, expected):
    """*(&wsabuf + 8) = p; WSARecv(s, &wsabuf); system(p) -- and the store after the call does not count."""
    bv = view()
    sock, wsabuf, p = il.Variable("s"), il.Variable("wsabuf"), il.Variable("p")
    store = il.store(il.add(il.address_of(wsabuf), il.const(8)), r(p, 0), src_memory=0, dest_memory=1, address=0x401000)
    call = il.call([], il.imported(WSARECV), [r(sock, 0), il.address_of(wsabuf), il.const(1)], address=0x401004)
    body = [store, call] if order == "store first" else [call, store]
    bv.add_function(MAIN, "handler", parameter_vars=[sock, p], instructions=body + [system(r(p, 0), 0x401008)])
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == expected


def test_recvmsg_fills_the_buffers_two_levels_down():
    """iov.iov_base = &buf; msg.msg_iov = &iov; recvmsg(fd, &msg, 0); system(&buf)."""
    bv = view()
    fd, msg, iov, buf = il.Variable("fd"), il.Variable("msg"), il.Variable("iov"), il.Variable("buf")
    bv.add_function(MAIN, "handler", parameter_vars=[fd], instructions=[
        il.store(il.address_of(iov), il.address_of(buf), src_memory=0, dest_memory=1, address=0x401000),
        il.store(il.add(il.address_of(msg), il.const(0x10)), il.address_of(iov), src_memory=1, dest_memory=2, address=0x401002),
        il.call([], il.imported(RECVMSG), [r(fd, 0), il.address_of(msg), il.const(0)], address=0x401004),
        system(il.address_of(buf), 0x401008),
    ])
    _, _, analysis = run(bv)
    assert len(alerts(analysis)) == 1


def test_a_propagator_copies_into_the_structure_only():
    """s.p = &x; memcpy(&s, received, n); system(&x): memcpy overwrites the pointer, not what it points to."""
    bv = view()
    st, x, src = il.Variable("s"), il.Variable("x"), il.Variable("src")
    bv.add_function(MAIN, "main", instructions=[
        recv(il.address_of(src), 0x401000),
        il.store(il.address_of(st), il.address_of(x), src_memory=1, dest_memory=2, address=0x401002),
        il.call([], il.imported(MEMCPY), [il.address_of(st), il.address_of(src), il.const(16)], address=0x401004),
        system(il.address_of(x), 0x401008),
        system(il.address_of(st), 0x40100C),
    ])
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == [0x40100C]


def test_a_manual_source_on_a_call_argument_fills_reachable_buffers_too():
    bv = view()
    st, x = il.Variable("s"), il.Variable("x")
    bv.add_function(MAIN, "main", instructions=[
        il.store(il.address_of(st), il.address_of(x), src_memory=0, dest_memory=1, address=0x401000),
        il.call([], il.const_ptr(0x403100), [il.address_of(st)], address=0x401004),
        system(il.address_of(x), 0x401008),
    ])
    assert alerts(run(bv)[2]) == []
    assert len(alerts(run(bv, manual=(ManualSource(0x401004, "network", "arg", 0),))[2])) == 1


# ------------------------------------------------------------ default writes


def _custom_copy_view(copy_type=None):
    bv = view()
    if copy_type is not None:
        bv.data_vars[COPY] = bn.DataVariable(COPY, 8, bn.Type.pointer(None, copy_type))
    dst, src = il.Variable("dst"), il.Variable("tainted")
    bv.add_function(MAIN, "main", instructions=[
        recv(il.address_of(src), 0x401000),
        il.call([], il.imported(COPY), [il.address_of(dst), il.address_of(src)], address=0x401004),
        system(il.address_of(dst), 0x401008),
        system(il.address_of(src), 0x40100C),
    ])
    return bv


def test_unanalyzed_calls_write_through_pointers_only_when_asked():
    """custom_copy(&dst, &tainted); system(&dst): 0 alerts by default, 1 with the setting."""
    _, _, plain = run(_custom_copy_view())
    assert [alert.site.address for alert in alerts(plain)] == [0x40100C]
    program, _, written = run(_custom_copy_view(), unknown_writes=True)
    assert [alert.site.address for alert in alerts(written)] == [0x401008, 0x40100C]
    site = next(site for site in program.call_sites if site.address == 0x401004)
    assert [len(group) for group in site.writes] == [1, 1]  # untyped: both pointer arguments may be written


def test_parameters_declared_as_pointers_to_const_are_not_written():
    char = bn.Type.char()
    prototype = bn.Type.function(bn.Type.void(), [bn.Type.pointer(None, char), bn.Type.pointer(None, bn.Type.char(const=True))])
    program, _, analysis = run(_custom_copy_view(prototype), unknown_writes=True)
    site = next(site for site in program.call_sites if site.address == 0x401004)
    assert [len(group) for group in site.writes] == [1, 0]
    assert [alert.site.address for alert in alerts(analysis)] == [0x401008, 0x40100C]


def test_the_prototype_of_a_function_without_il_is_used_too():
    bv = _custom_copy_view()
    prototype = bn.Type.function(None, [bn.Type.pointer(None, bn.Type.char(const=True)), bn.Type.array(bn.Type.char(const=True), 4)])
    bv.add_function(0x403100, "custom_copy2", mlil_missing=True, type=prototype)
    a, b = il.Variable("a"), il.Variable("b")
    bv.get_function_at(MAIN)._ssa._instructions.append(
        il.call([], il.const_ptr(0x403100), [il.address_of(a), il.address_of(b)], address=0x401010)
    )
    # Only main is analyzed (the function limit keeps the one that calls sources and sinks).
    program, stats, _ = run(bv, unknown_writes=True, max_functions=1, relevant=default_rules().mentions)
    assert sorted(program.functions) == [MAIN] and stats.over_limit == 1
    site = next(site for site in program.call_sites if site.address == 0x401010)
    assert site.writes == ((), ())


def test_default_writes_leave_described_and_analyzed_calls_alone():
    """strcpy's propagator says what it writes; an analyzed callee has its summary."""
    bv = view()
    dst, n, out = il.Variable("dst"), il.Variable("n"), il.Variable("out")
    bv.add_function(HELPER, "helper", parameter_vars=[out], instructions=[il.ret([], address=0x401104)])
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(16), il.const(0)], address=0x401000),
        il.call([], il.imported(STRCPY), [il.address_of(dst), il.const_ptr(0x405000), r(n, 1)], address=0x401004),
        system(il.address_of(dst), 0x401008),
        il.call([], il.const_ptr(HELPER), [il.address_of(out), r(n, 1)], address=0x40100C),
        system(il.address_of(out), 0x401010),
    ])
    _, _, analysis = run(bv, unknown_writes=True)
    assert alerts(analysis) == []


def test_default_writes_through_an_unresolved_indirect_call():
    bv = view()
    fp, dst, src = il.Variable("fp"), il.Variable("dst"), il.Variable("src")
    bv.add_function(MAIN, "main", parameter_vars=[fp], instructions=[
        recv(il.address_of(src), 0x401000),
        il.call([], r(fp, 0), [il.address_of(dst), il.address_of(src)], address=0x401004),
        system(il.address_of(dst), 0x401008),
    ])
    assert alerts(run(bv)[2]) == []
    assert len(alerts(run(bv, unknown_writes=True)[2])) == 1


def test_broken_prototypes_count_as_unknown():
    class Broken:
        @property
        def type_class(self):
            raise RuntimeError("no type")

    bv = _custom_copy_view()
    bv.data_vars[COPY] = bn.DataVariable(COPY, 8, bn.Type(bn.TypeClass.PointerTypeClass, target=bn.Type(bn.TypeClass.FunctionTypeClass)))
    program, _, _ = run(bv, unknown_writes=True)  # a function type without parameters: unknown, so written
    site = next(site for site in program.call_sites if site.address == 0x401004)
    assert [len(group) for group in site.writes] == [1, 1]
    assert adapter._type_class(Broken()) == "" and not adapter._points_to_const(Broken())
    assert adapter._parameter_types(type("V", (), {"get_data_var_at": lambda self, a: 1 / 0, "get_function_at": lambda self, a: None})(), 5) is None


# ----------------------------------------------------------- result memory


@pytest.mark.parametrize("address_taint", [True, False])
def test_the_memory_a_source_result_points_to_is_labeled(address_taint):
    """c = *getenv("X"); system(c)."""
    bv = view()
    e, c = il.Variable("e"), il.Variable("c")
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(e, 1)], il.imported(GETENV), [il.const_ptr(0x405000)], address=0x401000),
        il.set_var(s(c, 1), il.load(r(e, 1), 0), address=0x401004),
        system(r(c, 1), 0x401008),
    ])
    program, _, analysis = run(bv, address_taint=address_taint)
    assert len(alerts(analysis)) == 1
    content = SSAVar(MAIN, "<*e#1 at 0x401000>", 0)
    assert program.defs[content].kind is Kind.CONST and program.defs[content].address == 0x401000
    site = next(site for site in program.call_sites if site.address == 0x401000)
    assert content in site.outputs and analysis.labels[content].names() == ("environment",)
    origin = alerts(analysis)[0].traces[0].steps[0]
    assert origin.text == "getenv result (source rule)" and origin.address == 0x401000


def test_results_typed_as_numbers_get_no_memory_variable():
    bv = view()
    n, e = il.Variable("n", type=bn.Type.int(8)), il.Variable("e", type=bn.Type.int(8, confidence=128))
    bv.add_function(MAIN, "main", instructions=[
        il.call([s(n, 1)], il.imported(RECV), [il.const(3), il.const(0), il.const(16), il.const(0)], address=0x401000),
        il.call([s(e, 1)], il.imported(GETENV), [il.const_ptr(0x405000)], address=0x401004),
        il.call([], il.const_ptr(0x403100), [r(n, 1), r(e, 1)], address=0x401008),
    ])
    program, _, _ = run(bv)
    names = {var.name for var in program.defs}
    assert "<*n#1 at 0x401000>" not in names  # recv's count is surely a number
    assert "<*e#1 at 0x401004>" in names  # a guessed type may still be a pointer


def test_a_result_used_by_several_targets_shares_one_memory_variable():
    bv = view()
    fp, e, c = il.Variable("fp"), il.Variable("e"), il.Variable("c")
    bv.user_call_targets[0x401000] = [GETENV, RECV]
    bv.add_function(MAIN, "main", parameter_vars=[fp], instructions=[
        il.call([s(e, 1)], r(fp, 0), [il.const_ptr(0x405000)], address=0x401000),
        il.set_var(s(c, 1), il.load(r(e, 1), 0), address=0x401004),
        system(r(c, 1), 0x401008),
    ])
    program, _, analysis = run(bv, address_taint=False)
    sites = [site for site in program.call_sites if site.address == 0x401000]
    content = SSAVar(MAIN, "<*e#1 at 0x401000>", 0)
    assert len(sites) == 2 and all(content in site.outputs for site in sites)
    assert analysis.labels[content].names() == ("environment", "network")


# ------------------------------------------------------------------ inspection


def test_inspection_resolves_thunks_like_a_run():
    """Show Labels Here / Add Source Here at a call through a j_ stub see the import and the rules' writes."""
    bv = view()
    bv.add_function(0x402000, "j_recv", instructions=[il.tailcall([], il.imported(RECV), [], address=0x402000)])
    a, b = il.Variable("a"), il.Variable("b")
    bv.add_function(MAIN, "main", instructions=[
        il.call([], il.const_ptr(0x402000), [il.address_of(a), il.address_of(b), il.const(16), il.const(0)], address=0x401004),
    ])
    (info,) = adapter.inspect_address(bv, 0x401004, options())
    assert info.callee_name == "recv" and info.call_arguments == 4
    assert {var.name for var in info.defined} == {"<b after 0x401004>"}  # only recv's buffer, as a run writes it
    program, _ = adapter.extract_program(bv, options())
    site = next(site for site in program.call_sites if site.address == 0x401004)
    assert set(info.defined) == {var for group in site.writes for var in group}


def test_inspection_of_a_view_whose_function_list_fails():
    bv = view()
    a = il.Variable("a")
    bv.add_function(MAIN, "main", instructions=[recv(il.address_of(a), 0x401004)])

    class Flaky:
        def __init__(self, inner):
            self.inner = inner

        @property
        def functions(self):
            raise RuntimeError("busy")

        def __getattr__(self, name):
            return getattr(self.inner, name)

    (info,) = adapter.inspect_address(Flaky(bv), 0x401004, options())
    assert info.callee_name == "recv"
    assert adapter.inspect_address(bv, 0x10, options()) == []


@pytest.mark.parametrize("dependent_first", [False, True])
def test_only_the_loads_on_a_cycle_lose_their_slot(dependent_first):
    """x = phi(x0, y); y = [x + 8] is a cycle; z = [y] depends on it but is not on it."""
    bv = view()
    x, y, z = il.Variable("x"), il.Variable("y"), il.Variable("z")
    phi = il.phi(s(x, 2), [s(x, 0), s(y, 1)], address=0x401000)
    load_y = il.set_var(s(y, 1), il.load(il.add(r(x, 2), il.const(8)), 0), address=0x401004)
    load_z = il.set_var(s(z, 1), il.load(r(y, 1), 0), address=0x401008)
    body = [phi, load_z, load_y] if dependent_first else [phi, load_y, load_z]
    bv.add_function(MAIN, "walk", parameter_vars=[x], instructions=body + [
        recv(r(z, 1), 0x40100C),
        system(il.load(r(y, 1), 1), 0x401010),
        il.goto(0, address=0x401014),
    ], blocks=[(0, 6, [0])])
    ctx = adapter._Context(bv, options(), adapter.ExtractStats(), None)
    extractor = adapter._FunctionExtractor(ctx, bv.get_function_at(MAIN), MAIN)
    extractor.run()
    by_address = {extractor.load_exprs[key][1]: objects for key, objects in extractor.aliases.items()}
    assert by_address[0x401004][0][0] == "root"  # on the cycle: an object of its own
    (z_object,) = by_address[0x401008]
    assert z_object[0] == "deref" and z_object[1][0] == by_address[0x401004][0]
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == [0x401010]  # [y] again is the same slot as z's


@pytest.mark.parametrize(
    "blocks, store_block, expected",
    [
        # 0: entry -> 1, 2;  1: store -> 3;  2: (nothing) -> 3;  3: WSARecv, system
        ([(0, 1, [1, 2]), (1, 2, [3]), (2, 3, [3]), (3, 5, [])], 1, [0x401010]),
        # the store is on a branch that never reaches the call
        ([(0, 1, [1, 2]), (1, 2, []), (2, 3, [3]), (3, 5, [])], 1, []),
        # the store comes after the call, but a loop brings it back before the next call
        ([(0, 1, [3]), (1, 2, [3]), (2, 3, [3]), (3, 5, [1])], 1, [0x401010]),
    ],
    ids=["predecessor", "sibling branch", "loop"],
)
def test_stored_pointers_follow_the_control_flow(blocks, store_block, expected):
    bv = view()
    sock, wsabuf, p = il.Variable("s"), il.Variable("wsabuf"), il.Variable("p")
    instructions = [
        il.nop(address=0x401000),
        il.store(il.add(il.address_of(wsabuf), il.const(8)), r(p, 0), src_memory=0, dest_memory=1, address=0x401004),
        il.nop(address=0x401008),
        il.call([], il.imported(WSARECV), [r(sock, 0), il.address_of(wsabuf), il.const(1)], address=0x40100C),
        system(r(p, 0), 0x401010),
    ]
    assert store_block == 1
    bv.add_function(MAIN, "handler", parameter_vars=[sock, p], instructions=instructions, blocks=blocks)
    _, _, analysis = run(bv)
    assert [alert.site.address for alert in alerts(analysis)] == expected


def test_stores_later_in_the_same_block_and_many_pointees():
    """Only stores before the call count; the reachable set is capped, deterministically."""
    bv = view()
    sock, wsabuf = il.Variable("s"), il.Variable("wsabuf")
    buffers = [il.Variable(f"b{i}") for i in range(40)]
    body = [
        il.store(il.address_of(wsabuf), il.address_of(buffer), src_memory=0, dest_memory=1, address=0x401000 + i)
        for i, buffer in enumerate(buffers[:20])
    ]
    body.append(il.call([], il.imported(WSARECV), [r(sock, 0), il.address_of(wsabuf), il.const(1)], address=0x401100))
    body.extend(
        il.store(il.address_of(wsabuf), il.address_of(buffer), src_memory=0, dest_memory=1, address=0x401200 + i)
        for i, buffer in enumerate(buffers[20:])
    )
    body.extend(system(il.address_of(buffer), 0x401300 + i) for i, buffer in enumerate(buffers))
    bv.add_function(MAIN, "handler", parameter_vars=[sock], instructions=body)
    program, _, analysis = run(bv)
    reported = [alert.site.address - 0x401300 for alert in alerts(analysis)]
    # The buffers stored before the call, at most _MAX_REACHABLE of them (the earliest stores first).
    assert adapter._MAX_REACHABLE < 20 and reported == list(range(adapter._MAX_REACHABLE))
    again, _, _ = run(bv)
    assert sorted(again.defs) == sorted(program.defs)
