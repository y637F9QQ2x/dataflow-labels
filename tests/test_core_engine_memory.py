"""Engine features of the memory model: written memory, globals, filters, contexts, provenance."""

from __future__ import annotations

import pytest

from dataflow_labels.core.engine import Budget, PropagationEngine
from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.models import EMPTY, CallSite, FunctionInfo, Kind, Label, LabelSet, Program, SSADef, SSAVar, memory_var

F, G, H = 0x1000, 0x2000, 0x3000
NET, ENV, FILE = Label("network"), Label("environment", "yellow"), Label("file", "orange")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def m(name: str, func: int = F) -> SSAVar:
    return SSAVar(func, name, 0)


# --------------------------------------------------------------- written memory


def _filler():
    """fill(out): recv writes *out inside the callee (param_writes)."""
    out = v("out", 0, G)
    written = m("<*out#0 after 0x2004>", G)
    defs = [SSADef(out, Kind.PARAM, index=0), SSADef(written, Kind.ASSIGN, address=0x2004)]
    info = FunctionInfo(G, "fill", param_writes=((0, (written,)),))
    return defs, info, written


def test_callee_writes_reach_the_call_sites_memory():
    defs, info, written = _filler()
    buf, after, before = v("buf"), m("<buf after 0x1004>"), m("<buf before 0x1008>")
    defs += [SSADef(after, Kind.ASSIGN, address=0x1004), SSADef(before, Kind.ASSIGN, [after])]
    sites = [CallSite(F, 0x1004, G, "fill", [[buf]], writes=[[after]])]
    engine = PropagationEngine(defs, {written: [NET]}, functions=[info, FunctionInfo(F, "main")], call_sites=sites)
    result = engine.propagate()
    assert result[after] == {NET} and result[before] == {NET}
    assert result[buf] == EMPTY  # the pointer itself is not labeled
    root = next(s for s in engine.summaries if s.func == G and not s.params)
    assert root.params_out == ((0, LabelSet([NET])),)
    path = engine.witness(before, NET)
    assert [var for var, _ in path] == [written, after, before]
    assert [via for _, via in path] == ["source", "write", "flow"]


def test_legacy_sites_without_writes_label_the_argument():
    defs, info, written = _filler()
    buf = v("buf")
    engine = PropagationEngine(defs, {written: [NET]}, functions=[info], call_sites=[CallSite(F, 0x1004, G, "fill", [[buf]])])
    assert engine.propagate()[buf] == {NET}


def test_varargs_positions_fold_into_the_varargs_parameter():
    fmt, rest, out = v("fmt", 0, G), v("<varargs>", 0, G), v("y", 1, G)
    defs = [SSADef(fmt, Kind.PARAM, index=0), SSADef(rest, Kind.PARAM, index=1), SSADef(out, Kind.ASSIGN, [rest])]
    info = FunctionInfo(G, "log", returns=(out,), varargs=1, param_writes=())
    a, b, c, r = v("a"), v("b"), v("c"), v("r")
    defs.append(SSADef(r, Kind.CALL, args=[[a], [b], [c]], callee=G, address=0x1004))
    engine = PropagationEngine(defs, {a: [ENV], b: [NET], c: [FILE]}, functions=[info])
    result = engine.propagate()
    assert result[rest] == {NET, FILE} and result[r] == {NET, FILE}  # fmt's label stays in fmt
    assert [via for _, via in engine.witness(r, FILE)] == ["source", "parameter", "flow", "return"]


def test_pointer_value_and_memory_use_separate_slots():
    """use(p): the caller passes a plain pointer whose buffer is labeled."""
    p, entry, seen = v("p", 0, G), m("<*p#0 at entry>", G), m("<*p#0 before 0x2008>", G)
    defs = [SSADef(p, Kind.PARAM, index=0), SSADef(seen, Kind.ASSIGN, [entry])]
    info = FunctionInfo(G, "use", param_writes=((0, ()),), param_contents=((0, entry),))
    ptr, content, value = v("ptr"), m("<*ptr#1 before 0x1004>"), v("n")
    sites = [CallSite(F, 0x1004, G, "use", [[ptr, content], [value]], writes=[[], []])]
    initial = {content: [NET], value: [ENV]}
    engine = PropagationEngine(defs, initial, functions=[info], call_sites=sites, contents=[content])
    result = engine.propagate()
    assert result[p] == EMPTY and result[entry] == {NET} and result[seen] == {NET}
    assert [via for _, via in engine.witness(seen, NET)] == ["source", "parameter", "flow"]
    # Without the content split (no ``contents``) the old behavior merges both into the parameter.
    merged = PropagationEngine(defs, initial, functions=[info], call_sites=sites).propagate()
    assert merged[p] == {NET}
    # A callee without param_contents also gets the memory in the parameter itself.
    plain = FunctionInfo(G, "use", param_writes=((0, ()),))
    assert PropagationEngine(defs, initial, functions=[plain], call_sites=sites, contents=[content]).propagate()[p] == {NET}


def test_memory_writes_of_a_callee_reach_the_callers_memory():
    stored = memory_var(G, 2)
    defs = [SSADef(stored, Kind.STORE, [v("x", 1, G)])]
    info = FunctionInfo(G, "store", memory_writes=(stored,))
    mem_in, mem_out = memory_var(F, 1), memory_var(F, 2)
    defs += [SSADef(mem_out, Kind.ASSIGN, [mem_in], address=0x1004)]
    sites = [CallSite(F, 0x1004, G, "store", [], memory_out=mem_out)]
    engine = PropagationEngine(defs, {v("x", 1, G): [NET]}, functions=[info], call_sites=sites)
    result = engine.propagate()
    assert result[mem_out] == {NET}
    assert next(s for s in engine.summaries if s.func == G).memory_out == {NET}
    assert [via for _, via in engine.witness(mem_out, NET)] == ["source", "flow", "memory"]


def test_unknown_calls_under_propagate_also_label_the_memory_after_the_call():
    a, mem_out = v("a"), memory_var(F, 2)
    defs = [SSADef(mem_out, Kind.ASSIGN, [memory_var(F, 1)])]
    sites = [CallSite(F, 0x1004, 0x9000, "memcpy", [[a]], memory_out=mem_out)]
    engine = PropagationEngine(defs, {a: [NET]}, call_sites=sites)
    assert engine.propagate()[mem_out] == {NET}
    assert [var for var, _ in engine.witness(mem_out, NET)] == [a, mem_out]
    assert PropagationEngine(defs, {a: [NET]}, call_sites=sites, unknown_calls="drop").propagate()[mem_out] == EMPTY


# ----------------------------------------------------------------------- globals


def test_globals_are_shared_by_every_function():
    write_f, proxy_f = m("<[0x4000] after 0x1004>"), m("<global 0x4000>")
    proxy_g, use_g = m("<global 0x4000>", G), v("use", 1, G)
    proxy_h = m("<global 0x4000>", H)
    defs = [
        SSADef(write_f, Kind.ASSIGN, address=0x1004),
        SSADef(proxy_f, Kind.ASSIGN, [write_f]),
        SSADef(proxy_g, Kind.ASSIGN),
        SSADef(use_g, Kind.ASSIGN, [proxy_g]),
        SSADef(proxy_h, Kind.ASSIGN),
    ]
    functions = [FunctionInfo(F, "reader"), FunctionInfo(G, "runner"), FunctionInfo(H, "other")]
    engine = PropagationEngine(defs, {write_f: [NET]}, functions=functions)
    result = engine.propagate()
    assert result[proxy_g] == result[use_g] == result[proxy_h] == {NET}
    assert [via for _, via in engine.witness(use_g, NET)] == ["source", "flow", "global", "flow"]
    # A global written later in the run reaches functions solved earlier (re-queued).
    late = PropagationEngine(list(reversed(defs)), {write_f: [NET]}, functions=list(reversed(functions)))
    assert late.propagate()[use_g] == {NET}


def test_a_global_written_through_a_callee():
    out, proxy_g = v("out", 0, G), m("<global 0x4000>", G)
    write_g = m("<[0x4000] after 0x2004>", G)
    defs = [SSADef(out, Kind.PARAM, index=0), SSADef(write_g, Kind.ASSIGN, address=0x2004), SSADef(proxy_g, Kind.ASSIGN, [write_g])]
    info = FunctionInfo(G, "fill", param_writes=((0, (write_g,)),))
    proxy_f, written_f = m("<global 0x4000>"), m("<[0x4000] after 0x1004>")
    defs += [SSADef(written_f, Kind.ASSIGN, address=0x1004), SSADef(proxy_f, Kind.ASSIGN, [written_f])]
    sites = [CallSite(F, 0x1004, G, "fill", [[proxy_f]], writes=[[written_f]])]
    result = PropagationEngine(defs, {write_g: [NET]}, functions=[info, FunctionInfo(F, "main")], call_sites=sites).propagate()
    assert result[written_f] == result[proxy_f] == {NET}


# ------------------------------------------------------------- filters and opaque


def test_filters_block_labels_from_every_direction():
    defs, info, written = _filler()
    a, cleaned, after, out = v("a"), v("clean"), m("<buf after 0x1004>"), v("out")
    defs += [
        SSADef(cleaned, Kind.CALL, [a], callee=0x9000, address=0x1008),
        SSADef(after, Kind.ASSIGN, address=0x1004),
        SSADef(out, Kind.ASSIGN, [cleaned, after]),
    ]
    sites = [CallSite(F, 0x1004, G, "fill", [[v("buf")]], writes=[[after]])]
    filters = {cleaned: LabelSet([ENV]), after: [NET], v("never"): [FILE]}
    initial = {a: [ENV, FILE], written: [NET], cleaned: [ENV]}
    result = PropagationEngine(defs, initial, functions=[info], call_sites=sites, filters=filters).propagate()
    assert result[cleaned] == {FILE} and result[after] == EMPTY and result[out] == {FILE}


def test_opaque_outputs_ignore_the_unknown_call_default():
    a, r, analyzed = v("a"), v("r"), v("ra")
    y = v("y", 1, G)
    defs = [
        SSADef(r, Kind.CALL, [a], callee=0x9000, address=0x1004),
        SSADef(v("p", 0, G), Kind.PARAM, index=0),
        SSADef(y, Kind.ASSIGN, [v("p", 0, G)]),
        SSADef(analyzed, Kind.CALL, [a], callee=G, address=0x1008),
    ]
    flows_target = v("from_rule")
    engine = PropagationEngine(
        defs, {a: [NET], flows_target: [ENV]}, functions=[FunctionInfo(G, "g", (y,))], opaque=[r, analyzed], flows=[]
    )
    result = engine.propagate()
    assert result[r] == EMPTY and result[analyzed] == {NET}  # opaque only affects unanalyzed calls


# ----------------------------------------------------------------------- contexts


def test_a_growing_call_site_keeps_one_context():
    """The argument of one call gains its labels in two steps (the second through an unknown call)."""
    p, y = v("p", 0, G), v("y", 1, G)
    callee = [SSADef(p, Kind.PARAM, index=0), SSADef(y, Kind.ASSIGN, [p])]
    info = FunctionInfo(G, "g", (y,))
    a, b, c, phi, r, z = v("a"), v("b"), v("c"), v("phi"), v("r"), v("z")
    caller = [
        SSADef(b, Kind.CALL, [z], callee=0x9000),  # ENV arrives only after this call is evaluated
        SSADef(c, Kind.ASSIGN, [b]),
        SSADef(phi, Kind.PHI, [a, c]),
        SSADef(r, Kind.CALL, [phi], callee=G),
    ]
    engine = PropagationEngine(callee + caller, {a: [NET], z: [ENV]}, functions=[info], budget=Budget(max_contexts=2))
    result = engine.propagate()
    assert result[r] == {NET, ENV}
    g = [summary for summary in engine.summaries if summary.func == G]
    assert engine.stats.grown_contexts == 1 and engine.stats.widened_functions == 0
    assert [dict(summary.params).get(0, EMPTY) for summary in g] == [EMPTY, LabelSet([NET, ENV])]
    # Without in-place growth the first, partial context would have used up the second slot.


def test_growth_does_not_steal_a_shared_context():
    p, y = v("p", 0, G), v("y", 1, G)
    callee = [SSADef(p, Kind.PARAM, index=0), SSADef(y, Kind.ASSIGN, [p])]
    info = FunctionInfo(G, "g", (y,))
    a, b, grow, r1, r2 = v("a"), v("b"), v("grow"), v("r1"), v("r2")
    defs = callee + [
        SSADef(grow, Kind.CALL, [a], callee=0x9000),
        SSADef(r1, Kind.CALL, [a], callee=G, address=0x1004),
        SSADef(r2, Kind.CALL, [grow, b], callee=G, address=0x1008),
    ]
    engine = PropagationEngine(defs, {a: [NET], b: [ENV], grow: [FILE]}, functions=[info])
    result = engine.propagate()
    assert result[r1] == {NET}  # r2's growth never leaks into r1's context
    assert result[r2] == {NET, FILE}


# ----------------------------------------------------------------------- priority


def test_priority_decides_which_functions_fit_the_budget():
    defs = [SSADef(v("x", 1, F), Kind.CONST), SSADef(v("y", 1, G), Kind.CONST), SSADef(v("z", 1, H), Kind.CONST)]
    first = PropagationEngine(defs, {}, budget=Budget(max_vars=2))
    first.propagate()
    assert first.stats.skipped_functions == (H,)
    ranked = PropagationEngine(defs, {}, budget=Budget(max_vars=2), priority=[H, G, H])
    ranked.propagate()
    assert ranked.stats.skipped_functions == (F,)


# ---------------------------------------------------------------------- witness


def test_witness_edge_cases():
    a, b = v("a"), v("b")
    engine = PropagationEngine([SSADef(b, Kind.ASSIGN, [a])], {a: [NET]})
    assert engine.witness(b, NET) == ((a, "source"), (b, "flow"))
    assert engine.witness(b, ENV) == ()  # not in the lattice
    assert engine.witness(v("unknown"), NET) == ()
    assert engine.witness("b", NET) == ()  # type: ignore[arg-type]
    untraced = PropagationEngine([SSADef(b, Kind.ASSIGN, [a])], {a: [NET]}, trace=False)
    assert untraced.witness(b, NET) == ()
    skipped = PropagationEngine([SSADef(v("y", 1, G), Kind.CONST)], {v("y", 1, G): [NET], v("big", 1, G): [ENV]}, budget=Budget(max_vars=1))
    assert skipped.witness(v("y", 1, G), NET) == ((v("y", 1, G), "source"),)
    assert skipped.witness(v("y", 1, G), ENV) == ()
    absent = PropagationEngine([SSADef(b, Kind.ASSIGN, [a])], {a: [NET], v("c"): [ENV]})
    assert absent.witness(b, ENV) == ()


def test_witness_cut_by_the_provenance_budget(monkeypatch):
    from dataflow_labels.core import engine as engine_module

    monkeypatch.setattr(engine_module, "MAX_PROVENANCE", 1)
    a, b, c = v("a"), v("b"), v("c")
    engine = PropagationEngine([SSADef(b, Kind.ASSIGN, [a]), SSADef(c, Kind.ASSIGN, [b])], {a: [NET]})
    assert engine.propagate()[c] == {NET}
    # b's gain used the only record; c's gain was not recorded, so the path is cut at c.
    assert engine.witness(b, NET) == ((a, "source"), (b, "flow"))
    assert engine.witness(c, NET) == ((c, "unknown"),)

    from dataflow_labels.core.analysis import analyze
    from dataflow_labels.core.rules import RuleSet, SourceRule
    from dataflow_labels.core.sinks import SinkRule

    program = Program(
        [SSADef(b, Kind.ASSIGN, [a]), SSADef(c, Kind.ASSIGN, [b]), SSADef(a, Kind.CALL, [], callee=0x9000, address=0x10)],
        [FunctionInfo(F, "f")],
        [CallSite(F, 0x10, 0x9000, "recv", [], [a]), CallSite(F, 0x14, 0x9008, "system", [[c]])],
    )
    rules = RuleSet((NET,), (SourceRule("recv", "network"),), (), (SinkRule("system"),))
    (alert,) = analyze(program, rules).alerts
    (trace,) = alert.traces
    assert trace.truncated and trace.steps[0].text == "c#1" and trace.steps[-1].text == "system argument 0"


def test_witness_through_an_unknown_call():
    a, r = v("a"), v("r")
    engine = PropagationEngine([SSADef(r, Kind.CALL, [a], callee=0x9000)], {a: [NET]})
    assert engine.witness(r, NET) == ((a, "source"), (r, "call"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"filters": []},
        {"filters": {"x": [NET]}},
        {"opaque": "x"},
        {"opaque": ["x"]},
        {"priority": "1"},
        {"priority": [-1]},
        {"contents": [1]},
        {"trace": 1},
    ],
)
def test_new_engine_arguments_are_validated(kwargs):
    with pytest.raises(ModelError):
        PropagationEngine([], {}, **kwargs)
