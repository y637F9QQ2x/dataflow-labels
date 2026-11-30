"""Propagation engine: chains, PHI joins, monotonicity, summaries, budgets, policies."""

from __future__ import annotations

import pytest

from dataflow_labels.core.engine import Budget, PropagationEngine, PropagationStats, Summary
from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.models import (
    EMPTY,
    CallSite,
    Flow,
    FunctionInfo,
    Kind,
    Label,
    LabelSet,
    SSADef,
    SSAVar,
    memory_var,
)
from dataflow_labels.core.sinks import SinkRule, check_sinks

F, G, H = 0x1000, 0x2000, 0x3000
SRC = Label("source", "red")
SRC1 = Label("src1", "red")
SRC2 = Label("src2", "blue")
NET = Label("network", "orange")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def labels(*items: Label) -> LabelSet:
    return LabelSet(items)


# ------------------------------------------------------------- the spec cases


def test_simple_chain():
    """a = source; b = a; c = b  ->  c has the source label."""
    a, b, c = v("a"), v("b"), v("c")
    defs = {
        a: SSADef(a, Kind.CONST),
        b: SSADef(b, Kind.ASSIGN, [a]),
        c: SSADef(c, Kind.ASSIGN, [b]),
    }
    result = PropagationEngine(defs, {a: labels(SRC)}).propagate()
    assert result == {a: labels(SRC), b: labels(SRC), c: labels(SRC)}


def test_phi_joins_both_branches():
    """if (x) a1 = src1 else a2 = src2; a3 = phi(a1, a2)  ->  a3 has both labels."""
    x, a1, a2, a3, y = v("x"), v("a", 1), v("a", 2), v("a", 3), v("y")
    defs = [
        SSADef(x, Kind.PARAM, index=0),
        SSADef(a1, Kind.CONST),
        SSADef(a2, Kind.CONST),
        SSADef(a3, Kind.PHI, [a1, a2]),
        SSADef(y, Kind.ASSIGN, [a3]),
    ]
    result = PropagationEngine(defs, {a1: labels(SRC1), a2: labels(SRC2)}).propagate()
    assert result[a3] == {SRC1, SRC2}
    assert result[y] == {SRC1, SRC2}
    assert result[a1] == {SRC1} and result[a2] == {SRC2} and result[x] == EMPTY


def test_loop_phi_reaches_fixpoint():
    """i1 = 0; i2 = phi(i1, i3); i3 = i2 + k  with k labeled."""
    i1, i2, i3, k = v("i", 1), v("i", 2), v("i", 3), v("k")
    defs = [
        SSADef(i1, Kind.CONST),
        SSADef(i2, Kind.PHI, [i1, i3]),
        SSADef(i3, Kind.ASSIGN, [i2, k]),
        SSADef(k, Kind.CONST),
        SSADef(v("self"), Kind.PHI, [v("self"), i1]),
    ]
    result = PropagationEngine(defs, {k: labels(SRC)}).propagate()
    assert result[i2] == result[i3] == {SRC}
    assert result[i1] == EMPTY and result[v("self")] == EMPTY


def test_no_label_loss():
    """Monotonicity: every initial label survives, and more sources never remove labels."""
    a, b, c, d = v("a"), v("b"), v("c"), v("d")
    defs = [SSADef(b, Kind.ASSIGN, [a]), SSADef(c, Kind.CONST), SSADef(d, Kind.PHI, [b, c])]
    base = {a: labels(SRC1), c: labels(SRC2), d: labels(NET)}
    result = PropagationEngine(defs, base).propagate()
    for var, initial in base.items():
        assert initial.leq(result[var])
    assert result[d] == {SRC1, SRC2, NET}
    more = dict(base)
    more[b] = labels(SRC)
    bigger = PropagationEngine(defs, more).propagate()
    for var in result:
        assert result[var].leq(bigger[var])
    assert SRC in bigger[d]


def test_kinds_load_store_const_param():
    p, addr, value, mem1, mem2, loaded, k = v("p", 0), v("addr"), v("value"), memory_var(F, 1), memory_var(F, 2), v("loaded"), v("k")
    defs = [
        SSADef(p, Kind.PARAM, index=0),
        SSADef(mem2, Kind.STORE, [value, addr, mem1]),
        SSADef(loaded, Kind.LOAD, [mem2, addr]),
        SSADef(k, Kind.CONST),
    ]
    result = PropagationEngine(defs, {value: labels(SRC), k: labels(SRC2)}).propagate()
    assert result[mem2] == {SRC} and result[loaded] == {SRC}
    assert result[mem1] == EMPTY and result[p] == EMPTY and result[k] == {SRC2}


def test_result_covers_every_mentioned_variable_in_sorted_order():
    a, b, flow_dst, ret, out, mem = v("a"), v("b"), v("flow"), v("ret", func=G), v("out", func=H), memory_var(H, 4)
    engine = PropagationEngine(
        [SSADef(b, Kind.ASSIGN, [a])],
        {v("lonely", func=H): labels(SRC)},
        functions=[FunctionInfo(G, "g", [ret])],
        call_sites=[CallSite(H, 0x3010, None, "x", outputs=[out], memory_out=mem)],
        flows=[Flow(b, flow_dst)],
    )
    result = engine.propagate()
    assert list(result) == sorted(result)
    assert set(result) == {a, b, flow_dst, ret, out, mem, v("lonely", func=H)}
    assert result[v("lonely", func=H)] == {SRC}


def test_propagate_is_cached_and_returns_copies():
    a, b = v("a"), v("b")
    engine = PropagationEngine([SSADef(b, Kind.ASSIGN, [a])], {a: [SRC]})
    first = engine.propagate()
    first[b] = EMPTY
    assert engine.propagate()[b] == {SRC}
    assert engine.stats.iterations == engine.stats.iterations
    assert engine.lattice.top == {SRC}
    assert engine.budget == Budget()


# ------------------------------------------------------------- interprocedural


def _callee(func: int = G, name: str = "g") -> tuple[list[SSADef], FunctionInfo]:
    """g(p): y = p; return y."""
    p, y = v("p", 0, func), v("y", 1, func)
    return [SSADef(p, Kind.PARAM, index=0), SSADef(y, Kind.ASSIGN, [p])], FunctionInfo(func, name, [y])


def test_interprocedural_summary():
    callee_defs, callee_info = _callee()
    x, r = v("x"), v("r")
    defs = [SSADef(x, Kind.CONST), SSADef(r, Kind.CALL, [x], callee=G, index=0, address=0x1004)] + callee_defs
    engine = PropagationEngine(defs, {x: labels(SRC)}, functions=[FunctionInfo(F, "f"), callee_info])
    result = engine.propagate()
    assert result[r] == {SRC}
    assert result[v("p", 0, G)] == {SRC} and result[v("y", 1, G)] == {SRC}
    summaries = {(s.func, s.params): s for s in engine.summaries}
    tainted = summaries[(G, ((0, labels(SRC)),))]
    assert tainted == Summary(G, ((0, labels(SRC)),), labels(SRC), ((0, labels(SRC)),), False)
    root = summaries[(G, ())]
    assert root.returns == EMPTY and root.params_out == ()
    assert engine.stats.contexts == 3  # f's root, g's root, g with a labeled parameter


def test_summary_cache_is_shared_by_equal_contexts():
    callee_defs, callee_info = _callee()
    x1, x2, r1, r2, clean, r3 = v("x1"), v("x2"), v("r1"), v("r2"), v("clean"), v("r3")
    defs = callee_defs + [
        SSADef(x1, Kind.CONST),
        SSADef(x2, Kind.CONST),
        SSADef(clean, Kind.CONST),
        SSADef(r1, Kind.CALL, [x1], callee=G, address=0x1004),
        SSADef(r2, Kind.CALL, [x2], callee=G, address=0x1008),
        SSADef(r3, Kind.CALL, [clean], callee=G, address=0x100C),
    ]
    engine = PropagationEngine(defs, {x1: [SRC], x2: [SRC]}, functions=[callee_info])
    result = engine.propagate()
    assert result[r1] == result[r2] == {SRC} and result[r3] == EMPTY
    g_entries = [s for s in engine.summaries if s.func == G]
    assert [s.params for s in g_entries] == [(), ((0, labels(SRC)),)]
    assert engine.stats.summary_hits >= 2


def test_context_sensitivity_keeps_callers_apart():
    callee_defs, callee_info = _callee()
    x1, x2, r1, r2 = v("x1"), v("x2"), v("r1"), v("r2")
    defs = callee_defs + [
        SSADef(r1, Kind.CALL, [x1], callee=G, address=0x1004),
        SSADef(r2, Kind.CALL, [x2], callee=G, address=0x1008),
    ]
    result = PropagationEngine(defs, {x1: [SRC1], x2: [SRC2]}, functions=[callee_info]).propagate()
    assert result[r1] == {SRC1} and result[r2] == {SRC2}
    assert result[v("y", 1, G)] == {SRC1, SRC2}  # the callee's own variables collect every context


def test_callee_without_returns_gives_nothing_back():
    p = v("p", 0, G)
    x, r = v("x"), v("r")
    defs = [SSADef(p, Kind.PARAM, index=0), SSADef(x, Kind.CONST), SSADef(r, Kind.CALL, [x], callee=G)]
    result = PropagationEngine(defs, {x: [SRC]}, functions=[FunctionInfo(G, "void_fn")]).propagate()
    assert result[r] == EMPTY and result[p] == {SRC}


def test_argument_count_mismatch():
    """Extra arguments are ignored; missing ones pass nothing."""
    p0, p1, y = v("p", 0, G), v("q", 0, G), v("y", 1, G)
    defs = [
        SSADef(p0, Kind.PARAM, index=0),
        SSADef(p1, Kind.PARAM, index=1),
        SSADef(y, Kind.ASSIGN, [p0, p1]),
        SSADef(v("few"), Kind.CALL, args=[[v("a")]], callee=G),
        SSADef(v("many"), Kind.CALL, args=[[], [v("b")], [v("c")]], callee=G),
    ]
    engine = PropagationEngine(defs, {v("a"): [SRC1], v("b"): [SRC2], v("c"): [NET]}, functions=[FunctionInfo(G, "g", [y])])
    result = engine.propagate()
    assert result[v("few")] == {SRC1}
    assert result[v("many")] == {SRC2}
    assert all(position in (0, 1) for s in engine.summaries for position, _ in s.params)


def test_callee_labels_flow_back_into_arguments():
    """fill(buf): a source labels buf#0 inside the callee; the caller's buffer gets the label."""
    buf_param = v("buf", 0, G)
    fill_defs = [SSADef(buf_param, Kind.PARAM, index=0)]
    buf, copy = v("buf"), v("copy")
    caller_defs = [SSADef(buf, Kind.CONST), SSADef(copy, Kind.ASSIGN, [buf])]
    void_call = CallSite(F, 0x1004, G, "fill", [[buf]])
    engine = PropagationEngine(
        fill_defs + caller_defs,
        {buf_param: [NET]},
        functions=[FunctionInfo(G, "fill")],
        call_sites=[void_call],
    )
    result = engine.propagate()
    assert result[buf] == {NET} and result[copy] == {NET}
    root = next(s for s in engine.summaries if s.func == G and not s.params)
    assert root.params_out == ((0, labels(NET)),)


def test_direct_recursion_converges():
    """f(p): q = f(p); r = phi(p, q); return r."""
    p, q, r = v("p", 0), v("q"), v("r")
    x, out = v("x", func=H), v("out", func=H)
    defs = [
        SSADef(p, Kind.PARAM, index=0),
        SSADef(q, Kind.CALL, [p], callee=F),
        SSADef(r, Kind.PHI, [p, q]),
        SSADef(x, Kind.CONST),
        SSADef(out, Kind.CALL, [x], callee=F),
    ]
    engine = PropagationEngine(defs, {x: [SRC]}, functions=[FunctionInfo(F, "f", [r]), FunctionInfo(H, "main")])
    result = engine.propagate()
    assert result[out] == {SRC} and result[q] == {SRC} and result[r] == {SRC}
    assert engine.stats.complete


def test_mutual_recursion_converges():
    """f(a) returns g(a); g(b) returns phi(b, f(b)); a labeled argument comes out of both."""
    a, fa = v("a", 0, F), v("fa", 1, F)
    b, gb, gr = v("b", 0, G), v("gb", 1, G), v("gr", 1, G)
    x, out = v("x", func=H), v("out", func=H)
    defs = [
        SSADef(a, Kind.PARAM, index=0),
        SSADef(fa, Kind.CALL, [a], callee=G),
        SSADef(b, Kind.PARAM, index=0),
        SSADef(gb, Kind.CALL, [b], callee=F),
        SSADef(gr, Kind.PHI, [b, gb]),
        SSADef(x, Kind.CONST),
        SSADef(out, Kind.CALL, [x], callee=F),
    ]
    functions = [FunctionInfo(F, "f", [fa]), FunctionInfo(G, "g", [gr]), FunctionInfo(H, "main")]
    engine = PropagationEngine(defs, {x: [SRC]}, functions=functions)
    result = engine.propagate()
    assert result[out] == {SRC} and result[fa] == {SRC} and result[gb] == {SRC}
    assert engine.stats.complete and engine.stats.reason == ""


def test_widening_merges_extra_contexts():
    callee_defs, callee_info = _callee()
    xs = [v(f"x{i}") for i in range(3)]
    rs = [v(f"r{i}") for i in range(3)]
    defs = callee_defs + [SSADef(r, Kind.CALL, [x], callee=G, address=0x1000 + i) for i, (x, r) in enumerate(zip(xs, rs))]
    initial = {xs[0]: [SRC1], xs[1]: [SRC2], xs[2]: [NET]}
    precise = PropagationEngine(defs, initial, functions=[callee_info]).propagate()
    assert [precise[r] for r in rs] == [{SRC1}, {SRC2}, {NET}]
    engine = PropagationEngine(defs, initial, functions=[callee_info], budget=Budget(max_contexts=1))
    widened = engine.propagate()
    wide = [s for s in engine.summaries if s.widened]
    assert len(wide) == 1 and wide[0].func == G
    assert dict(wide[0].params)[0] == {SRC1, SRC2, NET}
    assert engine.stats.widened_functions == 1
    for var in precise:
        assert precise[var].leq(widened[var])
    assert widened[rs[0]] == {SRC1, SRC2, NET}


def test_widening_with_room_for_one_extra_context():
    callee_defs, callee_info = _callee()
    defs = callee_defs + [SSADef(v(f"r{i}"), Kind.CALL, [v(f"x{i}")], callee=G) for i in range(4)]
    initial = {v("x0"): [SRC1], v("x1"): [SRC2], v("x2"): [NET], v("x3"): [SRC1]}
    engine = PropagationEngine(defs, initial, functions=[callee_info], budget=Budget(max_contexts=2))
    result = engine.propagate()
    assert result[v("r0")] == {SRC1} == result[v("r3")]
    assert {SRC2, NET} <= result[v("r1")] and {SRC2, NET} <= result[v("r2")]
    assert len([s for s in engine.summaries if s.func == G]) == 3


# ------------------------------------------------------------------ policies


def test_unknown_calls_propagate_or_drop():
    a, b, r, known = v("a"), v("b"), v("r"), v("known")
    defs = [SSADef(r, Kind.CALL, [a, b], callee=0xDEAD), SSADef(known, Kind.CALL, [a])]
    initial = {a: [SRC1], b: [SRC2]}
    assert PropagationEngine(defs, initial).propagate()[r] == {SRC1, SRC2}
    dropped = PropagationEngine(defs, initial, unknown_calls="drop").propagate()
    assert dropped[r] == EMPTY and dropped[known] == EMPTY
    with_initial = PropagationEngine(defs, {**initial, r: [NET]}, unknown_calls="drop").propagate()
    assert with_initial[r] == {NET}


def test_extra_operands_of_call_definitions_count_for_unknown_calls():
    a, b, r = v("a"), v("b"), v("r")
    definition = SSADef(r, Kind.CALL, [b], args=[[a]])
    result = PropagationEngine([definition], {b: [SRC]}).propagate()
    assert result[r] == {SRC}


def test_two_outputs_share_one_call():
    a, lo, hi = v("a"), v("lo"), v("hi")
    defs = [SSADef(lo, Kind.CALL, [a], index=0), SSADef(hi, Kind.CALL, [a], index=1)]
    result = PropagationEngine(defs, {a: [SRC]}).propagate()
    assert result[lo] == result[hi] == {SRC}


def test_user_flows():
    src, dst, after, other = v("src"), v("dst"), v("after"), v("other")
    defs = [SSADef(dst, Kind.CALL, [other], callee=None), SSADef(after, Kind.ASSIGN, [dst])]
    engine = PropagationEngine(defs, {src: [SRC]}, flows=[Flow(src, dst), Flow(src, dst)], unknown_calls="drop")
    result = engine.propagate()
    assert result[dst] == {SRC} and result[after] == {SRC} and result[other] == EMPTY


# ------------------------------------------------------------------- budgets


def _chain(length: int) -> tuple[list[SSADef], SSAVar]:
    vars_ = [v("c", i) for i in range(length)]
    defs = [SSADef(vars_[0], Kind.CONST)] + [SSADef(vars_[i], Kind.ASSIGN, [vars_[i - 1]]) for i in range(1, length)]
    return defs, vars_[0]


def test_iteration_budget_cutoff_reports_only_correct_labels():
    defs, head = _chain(50)
    full = PropagationEngine(defs, {head: [SRC]}).propagate()
    engine = PropagationEngine(defs, {head: [SRC]}, budget=Budget(max_iterations=10))
    partial = engine.propagate()
    assert engine.stats.complete is False and engine.stats.reason == "max_iterations"
    assert engine.stats.iterations == 10
    assert all(partial[var].leq(full[var]) for var in full)
    assert partial[head] == {SRC}
    assert sum(1 for var in partial if partial[var]) < sum(1 for var in full if full[var])


def test_variable_budget_skips_whole_functions():
    callee_defs, callee_info = _callee()
    x, r = v("x"), v("r")
    defs = [SSADef(x, Kind.CONST), SSADef(r, Kind.CALL, [x], callee=G)] + callee_defs
    big = {v(f"filler{i}", func=G): [SRC2] for i in range(5)}
    engine = PropagationEngine(defs, {x: [SRC], **big}, functions=[callee_info], budget=Budget(max_vars=3))
    result = engine.propagate()
    assert engine.stats.complete is False and engine.stats.reason == "max_vars"
    assert engine.stats.skipped_functions == (G,)
    assert engine.stats.functions == 1 and engine.stats.variables == 2
    assert result[r] == {SRC}  # g was skipped: the call is treated as unknown (propagate)
    assert result[v("y", 1, G)] == EMPTY  # a skipped function keeps its initial labels only
    assert result[v("filler0", func=G)] == {SRC2}
    dropped = PropagationEngine(defs, {x: [SRC], **big}, functions=[callee_info], budget=Budget(max_vars=3), unknown_calls="drop")
    assert dropped.propagate()[r] == EMPTY


def test_cancellation():
    defs, head = _chain(3000)
    engine = PropagationEngine(defs, {head: [SRC]}, cancel=lambda: True)
    result = engine.propagate()
    assert engine.stats.reason == "cancelled" and engine.stats.iterations == 0
    assert result[head] == {SRC}
    calls = []

    def cancel_on_second_poll() -> bool:
        calls.append(1)
        return len(calls) >= 2

    later = PropagationEngine(defs, {head: [SRC]}, cancel=cancel_on_second_poll)
    later.propagate()
    assert later.stats.reason == "cancelled" and later.stats.iterations == 1024
    never = PropagationEngine(defs, {head: [SRC]}, cancel=lambda: False)
    assert never.propagate()[v("c", 2999)] == {SRC} and never.stats.complete


def test_stats_dictionary():
    stats = PropagationStats(iterations=3, skipped_functions=(1, 2))
    assert stats.as_dict() == {
        "iterations": 3,
        "variables": 0,
        "functions": 0,
        "contexts": 0,
        "summary_hits": 0,
        "widened_functions": 0,
        "complete": True,
        "reason": "",
        "skipped_functions": 2,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": 0},
        {"max_iterations": True},
        {"max_vars": 0},
        {"max_contexts": 0},
        {"max_contexts": 5000},
        {"max_labels": 0},
        {"max_iterations": "10"},
    ],
)
def test_budget_validation(kwargs):
    with pytest.raises(ModelError):
        Budget(**kwargs)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (([], []), {}),
        (([], {"x": [SRC]}), {}),
        (([], {v("a"): "source"}), {}),
        (([], {v("a"): [object()]}), {}),
        (({v("a"): SSADef(v("b"), Kind.CONST)}, {}), {}),
        ((5, {}), {}),
        (([], {}), {"budget": {"max_iterations": 1}}),
        (([], {}), {"unknown_calls": "ignore"}),
        (([], {}), {"cancel": True}),
        (([], {}), {"call_sites": "x"}),
        (([], {}), {"call_sites": [object()]}),
        (([], {}), {"call_sites": 5}),
        (([], {}), {"flows": [(v("a"), v("b"))]}),
        (([], {}), {"flows": None}),
        (([], {}), {"functions": [FunctionInfo(F), FunctionInfo(F)]}),
        (([], {v("a"): [SRC, SRC1, SRC2]}), {"budget": Budget(max_labels=2)}),
    ],
)
def test_engine_input_validation(args, kwargs):
    with pytest.raises(ModelError):
        PropagationEngine(*args, **kwargs)


def test_determinism_regardless_of_input_order():
    callee_defs, callee_info = _callee()
    x, y, r, z = v("x"), v("y"), v("r"), v("z")
    defs = callee_defs + [
        SSADef(r, Kind.CALL, [x], callee=G),
        SSADef(z, Kind.PHI, [r, y]),
    ]
    initial = {x: [SRC1], y: [SRC2]}
    flows = [Flow(y, x), Flow(x, z)]
    first = PropagationEngine(defs, initial, functions=[callee_info, FunctionInfo(F)], flows=flows)
    second = PropagationEngine(list(reversed(defs)), dict(reversed(list(initial.items()))), functions=[FunctionInfo(F), callee_info], flows=list(reversed(flows)))
    assert list(first.propagate().items()) == list(second.propagate().items())
    assert first.stats == second.stats and first.summaries == second.summaries


def test_engine_with_sinks_end_to_end():
    """recv fills buf; system(buf) is reported."""
    buf, n = v("buf"), v("n")
    defs = [SSADef(n, Kind.CALL, [v("fd", 0), buf], callee=0x9000, address=0x1004)]
    sites = [
        CallSite(F, 0x1004, 0x9000, "recv", [[v("fd", 0)], [buf]], [n]),
        CallSite(F, 0x1008, 0x9008, "__imp_system", [[buf]]),
        CallSite(F, 0x100C, 0x9010, "puts", [[buf]]),
    ]
    result = PropagationEngine(defs, {buf: [NET]}, call_sites=sites).propagate()
    alerts = check_sinks(result, sites, [SinkRule("system|popen", [0], "critical")])
    assert [(a.site.address, a.rule.severity, a.labels_at_site) for a in alerts] == [(0x1008, "critical", labels(NET))]
