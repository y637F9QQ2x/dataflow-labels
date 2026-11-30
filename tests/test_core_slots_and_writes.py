"""Core support for slot objects, deep and default writes, recorded settings and message wording."""

from __future__ import annotations

import json

import pytest

from dataflow_labels.core import memory
from dataflow_labels.core.errors import ModelError, ParseError
from dataflow_labels.core.memory import MAX_DEREF_DEPTH, anchor_of, deref_depth, is_shared, object_text, shared_name
from dataflow_labels.core.models import CallSite, Flow, FunctionInfo, Kind, Label, Program, SSADef, SSAVar, article, is_global_name
from dataflow_labels.core.reporter import MAX_SETTINGS, from_json, to_json
from dataflow_labels.core.rules import ManualSource, PropagatorRule, RuleSet, SanitizerRule, SourceRule, parse_rules, seed
from dataflow_labels.core.sinks import SinkRule

F = 0x401000
NET = Label("network")
CTX = ("root", "ctx#0")
GLOBAL = ("global", 0x404000)


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def m(name: str) -> SSAVar:
    return SSAVar(F, name, 0)


# ----------------------------------------------------------------- slot objects


def test_deref_objects_are_named_after_their_slot():
    slot = ("deref", (CTX, 8))
    assert object_text(slot) == "*(*ctx#0+0x8)"
    assert object_text(("deref", (CTX, 0))) == "*(*ctx#0)"
    assert object_text(("deref", (CTX, -16))) == "*(*ctx#0-0x10)"
    assert object_text(("deref", (CTX, None))) == "*(*ctx#0+?)"
    assert object_text(("deref", (slot, 0))) == "*(*(*ctx#0+0x8))"
    # A slot in a global is named by its absolute address.
    assert object_text(("deref", (GLOBAL, 0x10))) == "*[0x404010]"
    assert object_text(("deref", (GLOBAL, None))) == "*([0x404000]+?)"
    assert object_text(("deref", (("local", "var_18"), 4))) == "*(var_18+0x4)"
    # A callable display names every root of the chain; a text only the top-level root.
    assert object_text(("deref", (("root", 7), 8)), display=lambda key: f"k{key}") == "*(*k7+0x8)"
    assert object_text(("root", 7), display=lambda key: f"k{key}") == "*k7"
    assert object_text(("root", 7), display="p#1") == "*p#1"


def test_anchors_depths_and_sharing():
    inner = ("deref", (GLOBAL, 8))
    outer = ("deref", (inner, 0))
    assert anchor_of(outer) == GLOBAL and anchor_of(CTX) == CTX
    assert deref_depth(outer) == 2 and deref_depth(inner) == 1 and deref_depth(("local", "x")) == 0
    assert is_shared(GLOBAL) and is_shared(inner) and is_shared(outer)
    assert not is_shared(CTX) and not is_shared(("deref", (CTX, 8))) and not is_shared(("local", "x"))
    assert shared_name(GLOBAL) == "<global 0x404000>"
    assert shared_name(inner) == "<global *[0x404008]>" and is_global_name(shared_name(outer))
    assert shared_name(("global", "g")) == "<global g>"
    with pytest.raises(ModelError):
        shared_name(("deref", (CTX, 8)))


@pytest.mark.parametrize(
    "bad",
    [
        ("deref", CTX),
        ("deref", (CTX,)),
        ("deref", (CTX, "8")),
        ("deref", (CTX, True)),
        ("deref", (("heap", 1), 0)),
        ("deref", ("not an object", 0)),
    ],
)
def test_bad_deref_objects_are_rejected(bad):
    with pytest.raises(ModelError):
        object_text(bad)


def test_deref_nesting_is_bounded():
    obj = CTX
    for _ in range(MAX_DEREF_DEPTH):
        obj = ("deref", (obj, 0))
    assert deref_depth(obj) == MAX_DEREF_DEPTH
    with pytest.raises(ModelError):
        anchor_of(("deref", (obj, 0)))
    assert "deref" in memory.OBJECT_KINDS


def test_resolve_bases_still_rejects_object_kinds_it_does_not_model():
    with pytest.raises(ModelError):
        memory.resolve_bases({"p": {("deref", (CTX, 0))}})


# ----------------------------------------------------------------- deep writer


def _rules(**sections) -> RuleSet:
    return RuleSet(labels=(NET,), **sections)


def test_deep_writer_covers_args_sources_and_manual_sources_only():
    rules = _rules(
        sources=(SourceRule("WSARecv", "network", "args", [1]), SourceRule("recv", "network")),
        propagators=(PropagatorRule("memcpy", [1], [0]),),
        sanitizers=(SanitizerRule("clean", args=[0]),),
    )
    deep = rules.deep_writer([ManualSource(0x50, "network", "arg", 2), ManualSource(0x60, "network")])
    shallow = rules.writer()
    assert deep("WSARecv", 0x10, 1, 7) and not deep("WSARecv", 0x10, 0, 7)
    assert not deep("recv", 0x10, 0, 4)  # a 'return' source writes no memory
    # Propagators and sanitizers copy into or clean only what the argument points to.
    assert not deep("memcpy", 0x10, 0, 3) and shallow("memcpy", 0x10, 0, 3)
    assert not deep("clean", 0x10, 0, 1) and shallow("clean", 0x10, 0, 1)
    assert deep("anything", 0x50, 2, 3) and not deep("anything", 0x50, 1, 3)
    assert deep("anything", 0x60, 4, 5)
    with pytest.raises(ModelError):
        rules.deep_writer([object()])


def test_builtin_rules_fill_the_buffers_of_wsarecv_and_recvmsg_deeply():
    from dataflow_labels.core.rules import default_rules

    deep = default_rules().deep_writer()
    assert deep("WSARecv", 0, 1, 7) and deep("recvmsg", 0, 1, 3) and not deep("strcpy", 0, 0, 2)


# -------------------------------------------------------------- default writes


def _unknown_program() -> Program:
    """custom_copy(&dst, &src) (unanalysed), memcpy(&d2, &s2, n), helper(&d3) (analysed), an indirect call."""
    dst_after, src_seen = m("<dst after 0x1004>"), m("<src before 0x1004>")
    d2_after, s2_seen, d3_after, d4_after = m("<d2 after 0x1008>"), m("<s2 before 0x1008>"), m("<d3 after 0x100c>"), m("<d4 after 0x1010>")
    defs = [
        SSADef(v("n"), Kind.CONST),
        SSADef(src_seen, Kind.ASSIGN),
        SSADef(dst_after, Kind.ASSIGN, address=0x1004),
        SSADef(s2_seen, Kind.ASSIGN),
        SSADef(d2_after, Kind.ASSIGN, address=0x1008),
        SSADef(d3_after, Kind.ASSIGN, address=0x100C),
        SSADef(d4_after, Kind.ASSIGN, address=0x1010),
        SSADef(v("x", 0, 0x402000), Kind.PARAM, index=0),
    ]
    sites = [
        CallSite(F, 0x1004, 0x9000, "custom_copy", [[], [src_seen]], writes=[[dst_after], []]),
        CallSite(F, 0x1008, 0x9008, "memcpy", [[], [s2_seen], [v("n")]], writes=[[d2_after], [], []]),
        CallSite(F, 0x100C, 0x402000, "helper", [[v("n")]], writes=[[d3_after]]),
        CallSite(F, 0x1010, None, "", [[v("n")]], writes=[[d4_after]]),
        CallSite(F, 0x1014, 0x9010, "no_writes", [[v("n")]]),
    ]
    return Program(defs, [FunctionInfo(F, "main"), FunctionInfo(0x402000, "helper")], sites)


def test_unknown_writes_flow_every_argument_into_the_written_memory():
    rules = _rules(propagators=(PropagatorRule("memcpy", [1], [0]),))
    assert seed(_unknown_program(), rules).flows == (Flow(m("<s2 before 0x1008>"), m("<d2 after 0x1008>")),)
    flows = set(seed(_unknown_program(), rules, unknown_writes=True).flows)
    assert Flow(m("<src before 0x1004>"), m("<dst after 0x1004>")) in flows
    assert Flow(v("n"), m("<d4 after 0x1010>")) in flows  # an unresolved indirect call is unanalysed code too
    # The rules describe memcpy, and helper is analysed (its summary decides): no default flows for them.
    assert Flow(v("n"), m("<d2 after 0x1008>")) not in flows
    assert not any(flow.dst == m("<d3 after 0x100c>") for flow in flows)
    assert len(flows) == 3


def test_unknown_writes_skip_calls_an_args_source_describes():
    rules = _rules(sources=(SourceRule("custom_copy", "network", "args", [0]),))
    flows = seed(_unknown_program(), rules, unknown_writes=True).flows
    assert not any(flow.dst == m("<dst after 0x1004>") for flow in flows)
    assert any(flow.dst == m("<d4 after 0x1010>") for flow in flows)


def test_unknown_writes_respect_the_flow_budget_and_validate():
    seeds = seed(_unknown_program(), _rules(), unknown_writes=True, max_flows=1)
    assert len(seeds.flows) == 1 and seeds.flows_truncated
    with pytest.raises(ModelError):
        seed(_unknown_program(), _rules(), unknown_writes="yes")


def test_unknown_writes_reach_the_written_memory_in_a_full_analysis():
    """recv(fd, &src); custom_copy(&dst, &src); system(&dst): only with unknown writes, and traced as a flow."""
    from dataflow_labels.core.analysis import analyze

    src_after, src_seen = m("<src after 0x1000>"), m("<src before 0x1004>")
    dst_after, dst_seen = m("<dst after 0x1004>"), m("<dst before 0x1008>")
    defs = [
        SSADef(src_after, Kind.ASSIGN, address=0x1000),
        SSADef(src_seen, Kind.ASSIGN, [src_after]),
        SSADef(dst_after, Kind.ASSIGN, address=0x1004),
        SSADef(dst_seen, Kind.ASSIGN, [dst_after]),
    ]
    sites = [
        CallSite(F, 0x1000, 0x9000, "recv", [[], []], writes=[[], [src_after]]),
        CallSite(F, 0x1004, 0x9008, "custom_copy", [[], [src_seen]], writes=[[dst_after], []]),
        CallSite(F, 0x1008, 0x9010, "system", [[dst_seen]]),
    ]
    program = Program(defs, [FunctionInfo(F, "main")], sites)
    rules = _rules(sources=(SourceRule("recv", "network", "args", [1]),), sinks=(SinkRule("system", (0,), "critical"),))
    assert analyze(program, rules).alerts == ()
    (alert,) = analyze(program, rules, unknown_writes=True).alerts
    (trace,) = alert.traces
    assert [step.text for step in trace.steps] == [
        "recv argument 1 (source rule)",
        "<src after 0x1000>",
        "<src before 0x1004>",
        "<dst after 0x1004>",
        "<dst before 0x1008>",
        "system argument 0",
    ]


# ------------------------------------------------------------- recorded settings


def test_json_export_records_the_settings_of_the_run():
    settings = {"track_memory": False, "unknown_calls": "propagate", "max_contexts": 8}
    text = to_json([], rules="built-in rules", settings=settings)
    document = json.loads(text)
    assert document["settings"] == settings and from_json(text) == []
    assert "settings" not in json.loads(to_json([], settings={})) and "settings" not in json.loads(to_json([]))


@pytest.mark.parametrize(
    "settings",
    [
        {"Track": True},
        {"": 1},
        {"x" * 65: 1},
        {"ok": -1},
        {"ok": 1.5},
        {"ok": None},
        {"ok": "a\nb"},
        {f"k{i}": i for i in range(MAX_SETTINGS + 1)},
        ["track_memory"],
    ],
)
def test_bad_settings_are_rejected_on_export(settings):
    with pytest.raises(ModelError):
        to_json([], settings=settings)


@pytest.mark.parametrize(
    "settings, path",
    [
        ('[]', "$.settings"),
        ('{"Bad": 1}', "$.settings.Bad"),
        ('{"ok": -1}', "$.settings.ok"),
        ('{"ok": [1]}', "$.settings.ok"),
        ('{"ok": null}', "$.settings.ok"),
        ("{" + ", ".join(f'"k{i}": {i}' for i in range(MAX_SETTINGS + 1)) + "}", "$.settings"),
    ],
)
def test_bad_settings_are_rejected_on_import(settings, path):
    text = '{"format": "dataflow-labels-alerts", "version": 1, "alerts": [], "settings": ' + settings + "}"
    with pytest.raises(ParseError) as error:
        from_json(text)
    assert error.value.path == path


# ------------------------------------------------------------------------ words


def test_articles():
    assert article("indirect-call") == "an indirect-call" and article("indirect-jump") == "an indirect-jump"
    assert article("store-address") == "a store-address" and article("load-address") == "a load-address"
    assert article("") == "a " and article("Apple") == "an Apple"


def test_messages_use_the_right_article():
    with pytest.raises(ParseError, match="an indirect-call sink has no 'function'"):
        parse_rules('{"version": 1, "sinks": [{"kind": "indirect-call", "function": "x"}]}')
    with pytest.raises(ParseError, match="a store-address sink has no 'function'"):
        parse_rules('{"version": 1, "sinks": [{"kind": "store-address", "function": "x"}]}')
    with pytest.raises(ModelError, match="an indirect-jump sink checks one value"):
        SinkRule("*", (1,), kind="indirect-jump")
    with pytest.raises(ModelError, match="an indirect-call site has no callee"):
        CallSite(F, 0x10, 0x20, kind="indirect-call")
    with pytest.raises(ModelError, match="a load-address site has one argument group"):
        CallSite(F, 0x10, args=[[], []], kind="load-address")
