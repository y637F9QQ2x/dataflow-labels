"""Regression tests for defects found in review: each fails on the code before its fix."""

from __future__ import annotations

import inspect
import json

import pytest

import binaryninja as bn
from binaryninja import mediumlevelil as il

from dataflow_labels import bn_adapter as adapter
from dataflow_labels import plugin as plugin_module
from dataflow_labels.core import analysis as analysis_module
from dataflow_labels.core import reporter
from dataflow_labels.core.analysis import analyze
from dataflow_labels.core.models import memory_var
from dataflow_labels.core.patterns import name_candidates
from dataflow_labels.core.rules import ManualSource, NamePattern, default_rules

MAIN = 0x401000


def s(var: il.Variable, version: int) -> il.SSAVariable:
    return il.ssa(var, version)


def r(var: il.Variable, version: int):
    return il.var_ssa(il.ssa(var, version))


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.setattr(plugin_module, "_REGISTERED", False)
    plugin_module._BUSY.clear()
    assert plugin_module.register() is True
    yield plugin_module
    plugin_module._BUSY.clear()


def run(name: str, *args) -> None:
    bn.PluginCommand.find("Dataflow Labels\\" + name)["action"](*args)


def last_message() -> str:
    return bn.message_boxes[-1]["text"] if bn.message_boxes else ""


def _in_background_task() -> bool:
    """The caller runs inside a BackgroundTaskThread (the fake runs tasks synchronously on this thread)."""
    return any(isinstance(frame.frame.f_locals.get("self"), bn.BackgroundTaskThread) for frame in inspect.stack())


def _extractor(bv: bn.BinaryView, start: int) -> adapter._FunctionExtractor:
    ctx = adapter._Context(bv, adapter.ExtractOptions(), adapter.ExtractStats(), None)
    return adapter._FunctionExtractor(ctx, bv.get_function_at(start), start)


# ------------------------------------------------------- signed MLIL constants (BN 6.0 _get_int)

HIGH = 0xFFFFFFFF81000000
HIGH_RECV, HIGH_SYSTEM = HIGH + 0x3000, HIGH + 0x3008


def _signed(value: int) -> int:
    """What Binary Ninja 6.0's ``MediumLevelILInstruction._get_int`` returns for a 64-bit operand."""
    return (value & ((1 << 63) - 1)) - (value & (1 << 63))


def test_high_half_call_targets_arrive_sign_converted_and_still_resolve():
    bv = bn.BinaryView(b"\x00" * 0x4000, start=HIGH)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, HIGH_RECV, "recv", "__imp_recv"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, HIGH_SYSTEM, "system", "__imp_system"))
    helper = bv.add_function(HIGH + 0x1100, "helper")
    fd, buf, n = il.Variable("fd"), il.Variable("buf"), il.Variable("n")
    bv.add_function(
        HIGH + 0x1000,
        "main",
        instructions=[
            il.call([s(n, 1)], il.imported(_signed(HIGH_RECV)), [r(fd, 0), r(buf, 1), il.const(0x100), il.const(0)], address=HIGH + 0x1004),
            il.call([], il.imported(_signed(HIGH_SYSTEM)), [r(buf, 1)], address=HIGH + 0x1008),
            il.call([], il.const_ptr(_signed(helper.start)), [r(n, 1)], address=HIGH + 0x100C),
            il.call([], il.const(-1), [], address=HIGH + 0x1010),  # junk: stays unresolved
        ],
    )
    assert _signed(HIGH_RECV) < 0
    program, _ = adapter.extract_program(bv)
    sites = {site.address - HIGH: site for site in program.call_sites if site.is_call}
    assert (sites[0x1004].callee_name, sites[0x1008].callee_name) == ("recv", "system")
    assert sites[0x100C].callee == helper.start and sites[0x100C].callee_name == "helper"
    assert sites[0x1010].callee is None
    alerts = analyze(program, default_rules()).alerts
    assert [alert.site.callee_name for alert in alerts] == ["system"]


def test_negative_offsets_are_signed_offsets():
    bv = bn.BinaryView()
    p = il.Variable("p")
    bv.add_function(MAIN, "f", instructions=[il.ret([], address=MAIN)])
    extractor = _extractor(bv, MAIN)
    minus8, minus16 = il.load_struct(r(p, 0), -8, 1), il.load_struct(r(p, 0), -16, 1)
    assert extractor._expr_key(minus8) != extractor._expr_key(minus16)  # two slots, not one
    base, offset = extractor._split(il.add(r(p, 0), il.const(-8)))
    assert offset == -8 and base is not None
    unsigned_base, unsigned_offset = extractor._split(il.add(r(p, 0), il.const((1 << 64) - 8)))
    assert unsigned_offset == -8  # the unsigned encoding still reads the same
    assert adapter._addr_attr(il.const_ptr(-8), "constant") == (1 << 64) - 8
    assert adapter._signed_attr(il.const(True), "constant") is None
    assert adapter._signed_attr(il.const(-(1 << 63) - 1), "constant") is None


# ------------------------------------------------------- is_thunk without LLIL


def test_is_thunk_false_without_llil_is_not_proof(monkeypatch):
    bv = bn.BinaryView()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403000, "recv", "__imp_recv"))
    body = [il.tailcall([], il.imported(0x403000), [], address=0x402000)]
    stub = bv.add_function(0x402000, "j_recv", is_thunk=False, size=6, instructions=body)
    ctx = adapter._Context(bv, adapter.ExtractOptions(), adapter.ExtractStats(), None)
    stub.llil_if_available = None  # what BN 6.0's is_thunk reports False for
    assert adapter._thunk_target(ctx, stub) == (0x403000, "recv")
    stub.llil_if_available = object()  # LLIL exists: False is Binary Ninja's real answer
    assert adapter._thunk_target(ctx, stub) is None
    # A function too large to be a thunk is not inspected: its MLIL is never generated just to ask.
    large = bv.add_function(0x404000, "large", is_thunk=False, size=0x400, instructions=body)
    large.llil_if_available = None
    reads: list[object] = []
    original = adapter._ssa_function
    monkeypatch.setattr(adapter, "_ssa_function", lambda func: reads.append(func) or original(func))
    assert adapter._thunk_target(ctx, large) is None and reads == []
    assert adapter._thunk_target(ctx, stub) is None and reads == []  # LLIL exists: nothing read either
    stub.llil_if_available = None
    assert adapter._thunk_target(ctx, stub) == (0x403000, "recv") and reads == [stub]


# ------------------------------------------------------- untyped SSA calls read params_src_memory


def test_untyped_call_keeps_the_memory_chain():
    bv = bn.BinaryView()
    a, out = il.Variable("a"), il.Variable("out")
    bv.add_function(
        MAIN,
        "f",
        instructions=[
            il.call_untyped([s(out, 1)], il.const(0x500000), [r(a, 1)], address=0x10, params_src_memory=4, output_dest_memory=5),
            il.call_untyped([s(out, 2)], il.const(0x500000), [r(a, 1)], address=0x14, params_src_memory=5, output_dest_memory=6, wrapped=True),
        ],
    )
    program, _ = adapter.extract_program(bv, adapter.ExtractOptions(track_memory=True))
    assert program.defs[memory_var(MAIN, 5)].operands == (memory_var(MAIN, 4),)
    assert program.defs[memory_var(MAIN, 6)].operands == (memory_var(MAIN, 5),)


# ------------------------------------------------------- a thunk as the root of a limited run


def test_a_thunk_root_stands_for_its_target():
    bv = bn.BinaryView()
    a, y = il.Variable("a"), il.Variable("y")
    bv.add_function(0x401100, "real", parameter_vars=[a], instructions=[il.set_var(s(y, 1), r(a, 0), address=0x401104), il.ret([r(y, 1)], address=0x401108)])
    bv.add_function(0x402000, "j_real", is_thunk=True, instructions=[il.tailcall([], il.const_ptr(0x401100), [], address=0x402000)])
    bv.add_function(MAIN, "other", instructions=[il.ret([], address=MAIN)])
    program, stats = adapter.extract_program(bv, adapter.ExtractOptions(roots=(0x402000,)))
    assert set(program.functions) == {0x401100}
    assert stats.out_of_scope == 1


# ------------------------------------------------------- unique names are not probed quadratically


class _CountingSet(set):
    probes = 0

    def __contains__(self, item):
        _CountingSet.probes += 1
        return set.__contains__(self, item)


def test_unique_names_are_found_in_linear_time():
    bv = bn.BinaryView()
    bv.add_function(MAIN, "f", instructions=[il.ret([], address=MAIN)])
    extractor = _extractor(bv, MAIN)
    extractor.taken = _CountingSet()
    extractor.synthetic = _CountingSet()
    _CountingSet.probes = 0
    count = 2000
    names = [extractor._name(il.Variable("v")) for _ in range(count)]
    synthetic = [extractor._synthetic("<buf before 0x10>").name for _ in range(count)]
    assert len(set(names)) == count and names[:3] == ["v", "v~2", "v~3"]
    assert len(set(synthetic)) == count and synthetic[:2] == ["<buf before 0x10>", "<buf before 0x10 (2)>"]
    assert _CountingSet.probes < 6 * count  # was about count**2


# ------------------------------------------------------- late Cancel


def test_a_cancel_after_propagation_leaves_the_view_unchanged(sample_view):
    state = {"cancel": False}

    def progress(text: str) -> None:
        if text.endswith("annotating"):
            state["cancel"] = True

    request = plugin_module.build_request(sample_view)
    snapshot = plugin_module.run_propagation(sample_view, request, progress=progress, cancelled=lambda: state["cancel"])
    assert snapshot is None and adapter.load_snapshot(sample_view) is None


def test_analysis_stops_tracing_when_cancelled(sample_view, monkeypatch):
    program, _ = adapter.extract_program(sample_view)
    whole = analyze(program, default_rules(), cancel=lambda: False)
    assert all(alert.traces for alert in whole.alerts)
    assert whole.stats.complete and whole.stats.reason == ""
    state = {"cancel": False}
    original = analysis_module.check_sinks

    def check_sinks(*args, **kwargs):
        state["cancel"] = True  # propagation is over: the user presses Cancel now
        return original(*args, **kwargs)

    monkeypatch.setattr(analysis_module, "check_sinks", check_sinks)
    result = analyze(program, default_rules(), cancel=lambda: state["cancel"])
    assert result.alerts and not any(alert.traces for alert in result.alerts)
    # A core caller (no plugin around it) sees the cut: the result is marked cancelled, not complete.
    assert result.stats.reason == "cancelled" and result.stats.complete is False
    assert result.stats.iterations == whole.stats.iterations


# ------------------------------------------------------- in-app report trace budget


def test_in_app_report_caps_the_traces_section(plugin, sample_view, monkeypatch):
    run("Run Propagation", sample_view)
    alerts = adapter.load_snapshot(sample_view).alerts
    traces = sum(len(alert.traces) for alert in alerts)
    assert traces >= 2
    full = reporter.to_markdown(alerts, max_rows=100)
    assert "more trace" not in full  # a normal report is unchanged
    monkeypatch.setattr(reporter, "MAX_REPORT_TRACE_CHARS", 1)
    capped = reporter.to_markdown(alerts, max_rows=100)
    assert capped.count("\n- #") == 1
    assert f"{traces - 1} more trace" in capped and "the JSON export contains every trace" in capped
    exported = reporter.to_markdown(alerts)  # the exported Markdown keeps every trace
    assert exported.count("\n- #") == traces


# ------------------------------------------------------- statistics of the wrong type


def test_stored_statistics_of_the_wrong_type_do_not_break_the_report(plugin, sample_view):
    run("Run Propagation", sample_view)
    document = json.loads(sample_view.query_metadata(adapter.SNAPSHOT_KEY))
    document["stats"].update({"extract_over_limit": "many", "complete": "no", "iterations": "x", "extract_thunks": "y"})
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, json.dumps(document, separators=(",", ":"), sort_keys=True))
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot.stat("extract_over_limit") == "many"
    summary = dict(plugin._summary(snapshot))
    assert summary["Propagation"].startswith("complete; 0 iterations")
    assert plugin.render_report(sample_view, snapshot)
    assert plugin._count(snapshot, "extract_over_limit") == 0 and plugin._flag(snapshot, "complete", True) is True


# ------------------------------------------------------- Add Source / Mark Sink off the UI thread


def test_add_source_and_mark_sink_inspect_in_a_background_task(plugin, sample_view, monkeypatch):
    calls: list[bool] = []
    original = adapter.inspect_address

    def inspect_address(*args, **kwargs):
        calls.append(_in_background_task())
        return original(*args, **kwargs)

    monkeypatch.setattr(adapter, "inspect_address", inspect_address)
    names = default_rules().label_names
    bn.queue_answers("get_choice_input", 0, names.index("environment"))
    run("Add Source Here...", sample_view, 0x40100C)
    assert adapter.load_manual_sources(sample_view) == (ManualSource(0x40100C, "environment"),)
    bn.queue_answers("get_choice_input", 1, 0)
    run("Mark Sink Here...", sample_view, 0x40100C)
    assert len(adapter.load_manual_sinks(sample_view)) == 1
    assert len(calls) == 3 and all(calls)
    assert not plugin._BUSY
    # While another command holds the view, the commands are refused instead of running beside it.
    assert plugin._acquire(sample_view)
    run("Add Source Here...", sample_view, 0x40100C)
    assert last_message() == "Dataflow Labels is already working on this view."
    plugin._release(sample_view)


def test_reload_rules_reads_the_file_in_a_background_task(plugin, sample_view, monkeypatch, tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"version": 1, "labels": [{"name": "net"}]}), encoding="utf-8")
    plugin._store_rules_file(sample_view, str(path))
    reads: list[bool] = []
    original = plugin._read_file

    def read_file(*args, **kwargs):
        reads.append(_in_background_task())
        return original(*args, **kwargs)

    monkeypatch.setattr(plugin, "_read_file", read_file)
    run("Rules\\Reload Rules for This View", sample_view)
    assert reads == [True] and last_message().startswith(f"Reloaded the rules from {path}")


# ------------------------------------------------------- rules origin is never cut


def test_a_long_non_ascii_rules_path_keeps_a_readable_origin(plugin, sample_view, tmp_path):
    folder = tmp_path / ("\u898f\u5247" * 40)
    folder.mkdir()
    path = folder / "rules.json"
    path.write_text(json.dumps({"version": 1, "labels": [{"name": "net"}]}), encoding="utf-8")
    assert len(json.dumps(str(path))) > 480  # escaped, the old origin text grew six-fold
    plugin._store_rules_file(sample_view, str(path))
    assert plugin._stored_path(sample_view) == str(path)
    assert plugin._stored_origin(sample_view).startswith(f"rules loaded from {path} on ")
    odd = "C:/rules\u2028\x85.json"
    assert json.loads(plugin._origin_document(odd, "today"))["path"] == odd
    assert "\u2028" not in plugin._origin_document(odd, "today")
    huge = plugin._origin_document("x" * 5000, "today")
    assert json.loads(huge) == {"loaded": "today"} and len(huge) <= plugin.MAX_ORIGIN_TEXT


# ------------------------------------------------------- __imp__X on x64


def test_x64_import_of_an_underscored_function_matches():
    assert "_wsystem" in name_candidates("__imp__wsystem")
    assert NamePattern("system|_wsystem|popen").matches("__imp__wsystem")
    assert name_candidates("__imp__recv@16")[:2] == ("__imp__recv@16", "recv")
    assert name_candidates("mod!__imp__dupenv_s")[-1] == "_dupenv_s"
    assert name_candidates("__imp__") == ("__imp__", "_")
