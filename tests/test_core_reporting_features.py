"""Sink kinds, traces, report links/ordering/caps, JSON context, snapshots with tags, analysis traces."""

from __future__ import annotations

import json

import pytest

from dataflow_labels.core.analysis import analyze, build_snapshot, comment_for_alerts, list_text, plan_annotations, labeled_variables
from dataflow_labels.core.errors import ModelError, ParseError
from dataflow_labels.core.models import (
    CallSite,
    FunctionInfo,
    Kind,
    Label,
    LabelSet,
    Program,
    SSADef,
    SSAVar,
    is_global_name,
    memory_var,
)
from dataflow_labels.core.patterns import consumes_va_list
from dataflow_labels.core.reporter import from_json, render_location, severity_order, to_json, to_markdown, trace_text
from dataflow_labels.core.rules import ManualSink, ManualSource, RuleSet, SourceRule, parse_rules
from dataflow_labels.core.sinks import SinkAlert, SinkRule, Trace, TraceStep, check_sinks, positions_from_json, selects_position
from dataflow_labels.core.snapshot import Annotation, HighlightSpec, LabeledVar, Snapshot, decode_snapshot, encode_snapshot

F, G = 0x401000, 0x402000
NET, ENV = Label("network"), Label("environment", "yellow")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def trace(label: str = "network", truncated: bool = False) -> Trace:
    return Trace(label, (TraceStep(F, 0x401004, "recv argument 1 (source rule)"), TraceStep(F, None, "<buf before 0x401008>"), TraceStep(F, 0x401008, "system argument 0")), truncated)


def alert(severity: str = "critical", address: int = 0x401008, name: str = "system", traces=()) -> SinkAlert:
    site = CallSite(F, address, 0x9000, name, [[v("buf")]])
    return SinkAlert(site, SinkRule(name, [0], severity, name="cmd"), LabelSet([NET]), ((0, LabelSet([NET])),), traces)


# ---------------------------------------------------------------------- models


def test_call_site_kinds_and_writes():
    site = CallSite(F, 0x10, None, "", [[v("p")]], kind="indirect-call")
    assert not site.is_call and site.written(0) == (v("p"),)
    full = CallSite(F, 0x10, 0x9000, "recv", [[v("fd", 0)], [v("buf")]], writes=[[], [v("<buf after 0x10>", 0)]])
    assert full.written(1) == (v("<buf after 0x10>", 0),) and full.written(5) == () and full.written(True) == ()
    assert full.sort_key() < site.sort_key()
    for kwargs in (
        {"kind": "jump"},
        {"kind": "indirect-call", "outputs": [v("o")]},
        {"kind": "store-address", "args": [[v("a")], [v("b")]]},
        {"kind": "load-address", "callee": 5},
        {"args": [[v("a")]], "writes": [[], []]},
        {"args": [[v("a")]], "writes": [[v("x", 1, G)]]},
    ):
        with pytest.raises(ModelError):
            CallSite(F, 0x10, **kwargs)


def test_function_info_fields():
    info = FunctionInfo(F, "f", param_writes=((1, [v("w")]), (0, ())), varargs=2, memory_writes=[memory_var(F, 3)], param_contents=((1, v("e", 0)),))
    assert info.param_writes == ((0, ()), (1, (v("w"),))) and info.param_contents == ((1, v("e", 0)),)
    for kwargs in (
        {"param_writes": [(0, ()), (0, ())]},
        {"param_writes": [("0", ())]},
        {"param_writes": [(0,)]},
        {"param_writes": 5},
        {"varargs": -1},
        {"memory_writes": [v("x", 1, G)]},
        {"param_contents": [(0, "e")]},
        {"param_contents": [(0, v("e", 0)), (0, v("f", 0))]},
        {"param_contents": [(0, v("e", 0, G))]},
    ):
        with pytest.raises(ModelError):
            FunctionInfo(F, "f", **kwargs)


def test_program_contents_and_names():
    program = Program(contents=[v("a"), v("a")])
    assert program.contents == {v("a")}
    with pytest.raises(ModelError):
        Program(contents=["a"])
    assert is_global_name("<global 0x10>") and not is_global_name("<mem>") and not is_global_name(5)
    assert v("<buf after 0x10>", 0).display == "<buf after 0x10>"
    assert v("x", 0).display == "x#0" and memory_var(F, 0).display == "<mem>#0" and v("<a>", 2).display == "<a>#2"


def test_va_list_consumers():
    for name in ("vsnprintf", "__vsnprintf_chk", "vfprintf@plt", "_vsnwprintf_s", "vsyslog", "wvsprintfA", "StringCchVPrintfW", "verrx", "vwarn"):
        assert consumes_va_list(name), name
    for name in ("printf", "verify_error", "vector_push", "", "snprintf"):
        assert not consumes_va_list(name), name


# ----------------------------------------------------------------------- sinks


def test_sink_rule_kinds_and_addresses():
    assert SinkRule("*", kind="indirect-jump").display_name == "indirect-jump"
    for kwargs in (
        {"func_name_pattern": "*", "kind": "teleport"},
        {"func_name_pattern": "*", "kind": "store-address", "param_indices": [0]},
        {"func_name_pattern": "*", "kind": "store-address", "params_from": 1},
        {"func_name_pattern": "*", "kind": "load-address", "address": 5},
        {"func_name_pattern": "*", "address": -1},
        {"func_name_pattern": "*", "params_from": "1"},
    ):
        with pytest.raises(ModelError):
            SinkRule(**kwargs)
    assert selects_position(3, (), None) and not selects_position(3, (), None, empty_means_all=False)


def test_check_sinks_with_pseudo_sites_and_manual_sinks():
    labels = {v("idx"): LabelSet([NET]), v("buf"): LabelSet([NET]), v("fp"): LabelSet([ENV])}
    sites = [
        CallSite(F, 0x10, None, "", [[v("idx")]], kind="store-address"),
        CallSite(F, 0x14, None, "", [[v("fp")]], kind="indirect-call"),
        CallSite(F, 0x14, None, "", [[v("buf")], [v("buf")]]),
        CallSite(F, 0x18, 0x9000, "puts", [[v("buf")]]),
        CallSite(F, 0x1C, None, "", [], kind="load-address"),
    ]
    rules = [
        SinkRule("*", kind="store-address"),
        SinkRule("*", kind="indirect-call", labels=["network"]),
        SinkRule("*", [1], "high", address=0x14),
        SinkRule("*", kind="load-address"),
        SinkRule("puts", params_from=0),
    ]
    found = [(alert.site.kind, alert.site.address, alert.rule.display_name) for alert in check_sinks(labels, sites, rules)]
    assert found == [
        ("store-address", 0x10, "store-address"),
        ("call", 0x14, "manual sink at 0x14"),
        ("call", 0x18, "puts"),
    ]


def test_traces_and_origins():
    with_traces = alert(traces=(trace(), trace("environment")))
    assert len(with_traces.origins()) == 1 and with_traces.origins()[0].address == 0x401004
    with pytest.raises(ModelError):
        Trace("network", ())
    with pytest.raises(ModelError):
        Trace("network", ("step",))
    with pytest.raises(ModelError):
        Trace("network", (TraceStep(F, None, "x"),), truncated=1)
    with pytest.raises(ModelError):
        Trace("network", "steps")
    with pytest.raises(ModelError):
        TraceStep(F, None, "a\nb")
    with pytest.raises(ModelError):
        alert(traces=["x"])
    with pytest.raises(ModelError):
        alert(traces=5)
    with pytest.raises(ModelError):
        alert(traces=[trace()] * 17)


def test_positions_from_json():
    assert positions_from_json([0, "2.."], "$") == ((0,), 2)
    for value in (["x"], ["1..", "2.."], [-1], "1..", ["9999.."]):
        with pytest.raises(ParseError):
            positions_from_json(value, "$")


# -------------------------------------------------------------------- reporter


def test_reports_order_by_severity_and_cap_rows():
    alerts = [alert("low", 0x401010), alert("critical", 0x401020), alert("high", 0x401004), alert("critical", 0x401008)]
    assert [a.site.address for a in severity_order(alerts)] == [0x401008, 0x401020, 0x401004, 0x401010]
    report = to_markdown(alerts, max_rows=2)
    rows = [line for line in report.splitlines() if line.startswith("| 1 ") or line.startswith("| 2 ") or line.startswith("| 3 ")]
    assert len(rows) == 2 and "| critical |" in rows[0] and "| critical |" in rows[1]
    assert "2 more alerts are not listed here; the JSON export contains every alert." in report
    assert "1 more alert is not listed here" in to_markdown(alerts, max_rows=3)
    assert "not listed" not in to_markdown(alerts)


def test_reports_with_links_origins_and_traces():
    traced = alert(traces=(trace(), trace("environment", truncated=True)))
    report = to_markdown([traced, alert("low", 0x401010)], names={F: "main"}, links=True)
    assert "| [0x401008](binaryninja://?expr=0x401008) | main ([0x401000](binaryninja://?expr=0x401000)) |" in report
    assert "| Origin |" in report and "recv argument 1 (source rule) @ [0x401004](binaryninja://?expr=0x401004)" in report
    assert report.splitlines()[-1].startswith("- #1 **environment:** … → recv argument 1")
    assert "| - |" in report  # the second alert has no trace
    plain = trace_text(trace())
    assert plain == "**network:** recv argument 1 (source rule) (0x401004) → \\<buf before 0x401008\\> → system argument 0 (0x401008)"
    many = SinkAlert(traced.site, traced.rule, traced.labels_at_site, traced.param_labels, tuple(Trace("network", (TraceStep(F, a, f"s{a}"),)) for a in range(5)))
    assert "2 more" in to_markdown([many])


def test_pseudo_site_rows():
    site = CallSite(F, 0x10, None, "", [[v("idx")]], kind="store-address")
    pseudo = SinkAlert(site, SinkRule("*", kind="store-address", name="write address"), LabelSet([NET]), ((0, LabelSet([NET])),))
    report = to_markdown([pseudo])
    assert "| (store-address) (write address) | 0x10 | 0x401000 | network |" in report
    assert comment_for_alerts([pseudo]) == "Dataflow Labels: medium sink store-address (write address): network"


def test_render_location_sections():
    report = render_location(
        0x401000,
        [(v("n"), LabelSet([NET]))],
        [alert(traces=(trace(),))],
        names={F: "main"},
        used=[(v("<buf before 0x401008>", 0), LabelSet([NET]))],
        parameters=[(v("argv", 0), LabelSet([ENV]))],
        links=True,
    )
    for heading in ("## Defined here", "## Used here", "## Parameters of this function", "## Alerts", "## Traces"):
        assert heading in report
    assert "\\<buf before 0x401008\\>" in report and "[0x401008](binaryninja://?expr=0x401008)" in report
    assert not report.endswith("\n\n")


def test_json_context_and_traces_round_trip():
    alerts = [alert(traces=(trace(),)), alert("low", 0x401010)]
    text = to_json(alerts, binary={"name": "a.out", "sha256": "00" * 32, "path": "/x/a.out"}, rules="built-in rules", names={F: "main"})
    document = json.loads(text)
    assert document["binary"]["name"] == "a.out" and document["rules"] == "built-in rules"
    assert document["alerts"][0]["function_name"] == "main" and document["alerts"][0]["trace"][0]["label"] == "network"
    assert "trace" not in document["alerts"][1]
    assert from_json(text) == alerts
    assert to_json(alerts) != text and from_json(to_json(alerts)) == alerts
    with pytest.raises(ModelError):
        to_json(alerts, binary={"size": "1"})
    with pytest.raises(ModelError):
        to_json(alerts, binary={"name": 5})
    assert "binary" not in json.loads(to_json(alerts, binary={}))


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda d: d.update(binary={"size": "1"}), "$.binary"),
        (lambda d: d.update(binary={"name": 5}), "$.binary.name"),
        (lambda d: d.update(rules=5), "$.rules"),
        (lambda d: d["alerts"][0].update(function_name=5), "$.alerts[0].function_name"),
        (lambda d: d["alerts"][0]["trace"][0].update(label="a|b"), "$.alerts[0].trace[0]"),
        (lambda d: d["alerts"][0]["trace"][0].update(truncated="no"), "$.alerts[0].trace[0].truncated"),
        (lambda d: d["alerts"][0]["trace"][0].update(steps=[]), "$.alerts[0].trace[0].steps"),
        (lambda d: d["alerts"][0]["trace"][0]["steps"][0].update(address=5), "$.alerts[0].trace[0].steps[0].address"),
        (lambda d: d["alerts"][0]["trace"][0]["steps"][0].update(text=""), "$.alerts[0].trace[0].steps[0].text"),
        (lambda d: d["alerts"][0]["trace"][0]["steps"][0].update(text="a" * 300), "$.alerts[0].trace[0].steps[0].text"),
        (lambda d: d["alerts"][0]["site"].update(kind="jump"), "$.alerts[0].site.kind"),
        (lambda d: d["alerts"][0]["site"].update(writes=[[["x", 1]], []]), "$.alerts[0].site"),
        (lambda d: d["alerts"][0]["rule"].update(kind="teleport"), "$.alerts[0].rule"),
        (lambda d: d["alerts"][0]["rule"].update(address=16), "$.alerts[0].rule.address"),
        (lambda d: d["alerts"][0]["rule"].update(params=["x.."]), "$.alerts[0].rule.params[0]"),
    ],
)
def test_json_errors_in_new_fields(mutate, path):
    document = json.loads(to_json([alert(traces=(trace(),))], binary={"name": "x"}, rules="r"))
    mutate(document)
    with pytest.raises(ParseError) as info:
        from_json(json.dumps(document))
    assert info.value.path == path, (info.value.path, str(info.value))


def test_new_site_and_rule_fields_round_trip():
    site = CallSite(F, 0x10, 0x9000, "recv", [[v("fd", 0)], [v("buf")]], writes=[[], [v("<buf after 0x10>", 0)]])
    rule = SinkRule("*", [], "high", (), "manual sink", params_from=1, address=0x10)
    pseudo = CallSite(F, 0x14, None, "", [[v("i")]], kind="load-address")
    alerts = [
        SinkAlert(site, rule, LabelSet([NET]), ((1, LabelSet([NET])),)),
        SinkAlert(pseudo, SinkRule("*", kind="load-address"), LabelSet([ENV]), ((0, LabelSet([ENV])),)),
    ]
    assert from_json(to_json(alerts)) == alerts


# -------------------------------------------------------------------- snapshot


def test_snapshot_tags_and_lookup():
    tagged = Annotation(0x10, F, None, "", None, None, "Dataflow Labels: x")
    both = Annotation(0x14, F, "c", "", HighlightSpec("standard", "red"), HighlightSpec(), "t")
    snapshot = Snapshot(labels=(NET,), variables=(LabeledVar(v("a"), 0x10, LabelSet([NET])),), annotations=(tagged, both))
    assert decode_snapshot(encode_snapshot(snapshot)) == snapshot
    assert snapshot.labels_of(v("a")) == {NET} and snapshot.labels_of(v("b")) is None
    for kwargs in ({"tag": ""}, {"tag": "a\x00b"}, {"tag": "x" * 5000}):
        with pytest.raises(ModelError):
            Annotation(0x10, F, **kwargs)
    with pytest.raises(ModelError):
        Annotation(0x10, F)
    document = json.loads(encode_snapshot(snapshot))
    document["annotations"][0]["tag"] = 5
    with pytest.raises(ParseError):
        decode_snapshot(json.dumps(document))
    old_style = json.loads(encode_snapshot(Snapshot(annotations=(Annotation(0x10, F, "c"),))))
    assert "tag" not in old_style["annotations"][0]


# -------------------------------------------------------------------- analysis


def _two_functions() -> Program:
    """main: n = recv(); r = helper(n); system(r).  helper(a): return a."""
    a, y = v("a", 0, G), v("y", 1, G)
    n, r = v("n"), v("r")
    defs = [
        SSADef(a, Kind.PARAM, index=0),
        SSADef(y, Kind.ASSIGN, [a], address=0x402004),
        SSADef(n, Kind.CALL, [], callee=0x9000, address=0x401004),
        SSADef(r, Kind.CALL, [n], callee=G, address=0x401008),
    ]
    sites = [
        CallSite(F, 0x401004, 0x9000, "recv", [], [n]),
        CallSite(F, 0x401008, G, "helper", [[n]], [r]),
        CallSite(F, 0x40100C, 0x9008, "system", [[r]]),
    ]
    return Program(defs, [FunctionInfo(F, "main"), FunctionInfo(G, "helper", (y,))], sites)


RULES = parse_rules(
    '{"version": 1, "labels": [{"name": "network"}], "sources": [{"function": "recv", "label": "network"}], '
    '"sinks": [{"function": "system", "params": [0], "severity": "critical", "name": "cmd"}]}'
)


def test_analysis_traces_cross_functions():
    analysis = analyze(_two_functions(), RULES)
    (found,) = analysis.alerts
    (path,) = found.traces
    assert [step.text for step in path.steps] == ["recv result (source rule)", "n#1", "parameter a#0", "y#1", "returned r#1", "system argument 0"]
    assert [step.func for step in path.steps] == [F, F, G, G, F, F]
    assert path.steps[0].address == 0x401004 and path.steps[-1].address == 0x40100C
    assert "[from recv result (source rule) @ 0x401004]" in comment_for_alerts(analysis.alerts)
    untraced = analyze(_two_functions(), RULES, traces=False)
    assert untraced.alerts[0].traces == ()


def test_analysis_with_manual_sinks_and_invalid_input():
    analysis = analyze(_two_functions(), RULES, manual_sinks=[ManualSink(0x401008, (0,), "low")])
    assert sorted((a.site.address, a.rule.severity) for a in analysis.alerts) == [(0x401008, "low"), (0x40100C, "critical")]
    with pytest.raises(ModelError):
        analyze(_two_functions(), RULES, manual_sinks=["x"])


def test_comment_lists_more_origins():
    steps = [Trace("network", (TraceStep(F, address, f"source {address:#x}"),)) for address in (1, 2, 3)]
    many = alert(traces=tuple(steps))
    assert comment_for_alerts([many]).endswith("[from source 0x1 @ 0x1; source 0x2 @ 0x2 and 1 more]")
    unaddressed = alert(traces=(Trace("network", (TraceStep(F, None, "manual"),)),))
    assert comment_for_alerts([unaddressed]).endswith("[from manual]")


def test_plan_with_tags_and_snapshot_details():
    rules = RuleSet(labels=(NET,), sources=(SourceRule("recv", "network"),), sinks=(SinkRule("system"),))
    analysis = analyze(_two_functions(), rules, [ManualSource(0x999, "network"), ManualSource(0x401004, "unknown")])
    variables, truncated = labeled_variables(analysis, limit=100)
    planned, _ = plan_annotations(analysis, variables, comments=False, highlights=False, tags=True)
    (only,) = planned
    assert only.address == 0x40100C and only.comment is None and only.highlight is None and only.tag.startswith("Dataflow Labels: medium sink system")
    snapshot = build_snapshot(analysis, variables, truncated, ())
    assert snapshot.stat("unmatched_manual_sources") == 1 and snapshot.stat("unmatched_manual_detail") == "0x999 (network, defs)"
    assert snapshot.stat("unknown_manual_labels") == 1 and snapshot.stat("unknown_manual_label_names") == "unknown"
    assert list_text([str(i) for i in range(12)], limit=10) == "0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 2 more"
    assert list_text(["x" * 2000]) == "x" * 1024


def test_fit_snapshot_drops_traces_then_variables():
    from dataflow_labels.core.snapshot import fit_snapshot

    alerts = tuple(alert(address=0x401000 + i, traces=(trace(),)) for i in range(8))
    variables = tuple(LabeledVar(v(f"x{i}"), None, LabelSet([NET])) for i in range(40))
    snapshot = Snapshot(labels=(NET,), variables=variables, alerts=alerts)
    same, text = fit_snapshot(snapshot)
    assert same is snapshot and decode_snapshot(text) == snapshot
    no_traces = len(encode_snapshot(Snapshot(labels=(NET,), variables=variables, alerts=tuple(alert(address=0x401000 + i) for i in range(8)))))
    reduced, text = fit_snapshot(snapshot, max_bytes=no_traces + 600)
    assert len(text) <= no_traces + 600 and decode_snapshot(text) == reduced
    assert reduced.alerts[0].traces and not reduced.alerts[-1].traces and reduced.stat("snapshot_reduced") == "traces"
    assert reduced.variables == variables and not reduced.variables_truncated
    bare = len(encode_snapshot(Snapshot(labels=(NET,), alerts=tuple(alert(address=0x401000 + i) for i in range(8)), variables_truncated=True)))
    small, text = fit_snapshot(snapshot, max_bytes=bare + 100)
    assert len(text) <= bare + 100 and not any(a.traces for a in small.alerts)
    assert small.variables_truncated and len(small.variables) < 40 and small.stat("snapshot_reduced") == "traces, variables"
    assert len(small.alerts) == 8  # alerts are dropped only as a last resort
    mixed = Snapshot(labels=(NET,), alerts=(alert("low", 0x10), alert("critical", 0x20), alert("info", 0x30), alert("high", 0x40)))
    tiny, text = fit_snapshot(mixed, max_bytes=len(encode_snapshot(Snapshot(labels=(NET,), alerts=mixed.alerts[1:2]))) + 60)
    assert [a.site.address for a in tiny.alerts] == [0x20] and tiny.stat("snapshot_reduced") == "alerts"
    assert decode_snapshot(text) == tiny
