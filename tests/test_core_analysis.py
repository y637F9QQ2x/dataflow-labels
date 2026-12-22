"""The pure pipeline: analyze, labeled variables, annotation planning, snapshot building."""

from __future__ import annotations

import pytest

from dataflow_labels.core.analysis import (
    COMMENT_PREFIX,
    MAX_ALERT_COMMENT,
    analyze,
    build_snapshot,
    cap_alerts,
    comment_for_alerts,
    label_highlight,
    labeled_variables,
    plan_annotations,
    preferred_label,
)
from dataflow_labels.core import analysis as analysis_module
from dataflow_labels.core import engine as engine_module
from dataflow_labels.core.engine import Budget
from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.models import CallSite, FunctionInfo, Kind, Label, LabelSet, Program, SSADef, SSAVar
from dataflow_labels.core.rules import ManualSource, RuleSet, SourceRule, default_rules
from dataflow_labels.core.sinks import SinkAlert, SinkRule
from dataflow_labels.core.snapshot import HighlightSpec, LabeledVar, decode_snapshot, encode_snapshot

MAIN, HELPER = 0x401000, 0x401100
NET = Label("network", "red")
ENV = Label("environment", "#00ff80")


def v(name: str, version: int = 1, func: int = MAIN) -> SSAVar:
    return SSAVar(func, name, version)


def sample_program() -> Program:
    """main: n = recv(fd, buf); r = helper(n); system(buf); printf(r); helper(x): return x * 2."""
    fd, buf, n, r = v("fd", 0), v("buf"), v("n"), v("r")
    x, y = v("x", 0, HELPER), v("y", 1, HELPER)
    defs = [
        SSADef(n, Kind.CALL, [fd, buf], callee=0x9000, address=0x401004),
        SSADef(r, Kind.CALL, [n], callee=HELPER, address=0x40100C),
        SSADef(x, Kind.PARAM, index=0),
        SSADef(y, Kind.ASSIGN, [x], address=0x401104),
    ]
    sites = [
        CallSite(MAIN, 0x401004, 0x9000, "recv", [[fd], [buf], [], []], [n]),
        CallSite(MAIN, 0x401008, 0x9008, "system", [[buf]]),
        CallSite(MAIN, 0x40100C, HELPER, "helper", [[n]], [r]),
        CallSite(MAIN, 0x401010, 0x9010, "printf", [[r]]),
    ]
    return Program(defs, [FunctionInfo(MAIN, "main"), FunctionInfo(HELPER, "helper", [y])], sites)


def test_cap_alerts_keeps_the_most_severe_in_order():
    def alert(address: int, severity: str) -> SinkAlert:
        return SinkAlert(CallSite(MAIN, address, 0x9000, "system", [[v("a")]]), SinkRule("system", [0], severity), LabelSet([NET]))

    alerts = [alert(0x10, "low"), alert(0x20, "critical"), alert(0x30, "info"), alert(0x40, "critical"), alert(0x50, "high")]
    kept, dropped = cap_alerts(alerts, 3)
    assert [item.site.address for item in kept] == [0x20, 0x40, 0x50] and dropped == 2
    kept, dropped = cap_alerts(alerts, 1)
    assert [item.site.address for item in kept] == [0x20] and dropped == 4
    assert cap_alerts(alerts) == (tuple(alerts), 0) and cap_alerts([], 0) == ((), 0)
    with pytest.raises(ModelError):
        cap_alerts(["alert"], 3)
    with pytest.raises(ModelError):
        cap_alerts(alerts, -1)


def test_analyze_with_default_rules():
    analysis = analyze(sample_program(), default_rules())
    assert [(a.site.address, a.rule.severity, a.rule.name) for a in analysis.alerts] == [
        (0x401008, "critical", "command execution"),
        (0x401010, "high", "format string"),
    ]
    network = default_rules().label("network")
    assert analysis.labels[v("r")] == {network} and analysis.labels[v("y", 1, HELPER)] == {network}
    assert analysis.stats.complete
    assert analysis.seeds.initial_labels[v("buf")] == {network}
    with pytest.raises(TypeError):
        analysis.labels[v("r")] = LabelSet()  # type: ignore[index]


def test_analyze_options_and_manual_sources():
    rules = RuleSet(labels=(NET, ENV), sinks=(SinkRule("printf", [0]),))
    manual = [ManualSource(0x401004, "environment")]
    analysis = analyze(sample_program(), rules, manual, unknown_calls="drop")
    assert analysis.labels[v("n")] == {ENV} and analysis.labels[v("r")] == {ENV}
    assert [a.site.callee_name for a in analysis.alerts] == ["printf"]
    stopped = analyze(sample_program(), rules, manual, budget=Budget(max_iterations=1))
    assert not stopped.stats.complete
    cancelled = analyze(sample_program(), rules, manual, cancel=lambda: True)
    assert cancelled.stats.reason == "cancelled"


def test_labeled_variables():
    analysis = analyze(sample_program(), default_rules())
    variables, truncated = labeled_variables(analysis, limit=100)
    assert not truncated
    assert [item.var for item in variables] == sorted(item.var for item in variables)
    by_var = {item.var: item for item in variables}
    assert by_var[v("n")].address == 0x401004
    assert by_var[v("buf")].address is None  # labeled, but defined outside the program
    assert v("fd", 0) not in by_var
    some, cut = labeled_variables(analysis, limit=2)
    assert len(some) == 2 and cut
    with pytest.raises(ModelError):
        labeled_variables(analysis, limit=-1)


def test_preferred_label_and_highlight():
    rules = RuleSet(labels=(ENV, NET))
    assert preferred_label([NET, ENV], rules) == ENV
    assert preferred_label([NET, Label("zzz"), Label("aaa")], rules) == NET
    assert preferred_label([Label("zzz"), Label("aaa", "blue")], rules) == Label("aaa", "blue")
    assert preferred_label([], rules) is None
    assert label_highlight(NET) == HighlightSpec("standard", "red")
    assert label_highlight(ENV) == HighlightSpec("custom", red=0, green=0xFF, blue=0x80)


def _alert(name: str, rule_name: str, severity: str, pairs) -> SinkAlert:
    site = CallSite(MAIN, 0x401008, None, name, [[v("a")], [v("b")]])
    union = LabelSet().join(*(labels for _, labels in pairs)) if pairs else LabelSet([NET])
    return SinkAlert(site, SinkRule(name or "*", severity=severity, name=rule_name), union, tuple(pairs))


def test_comment_for_alerts():
    text = comment_for_alerts(
        [
            _alert("system", "command", "critical", [(0, LabelSet([NET, ENV])), (1, LabelSet([NET]))]),
            _alert("", "", "low", []),
        ]
    )
    assert text == (
        f"{COMMENT_PREFIX} critical sink system (command): arg 0 <- environment, network; arg 1 <- network\n"
        f"{COMMENT_PREFIX} low sink indirect call: network"
    )
    long_text = comment_for_alerts([_alert("system", "x" * 100, "high", [(0, LabelSet([NET]))])] * 100)
    assert len(long_text) == MAX_ALERT_COMMENT and long_text.endswith("...")


def test_plan_annotations():
    analysis = analyze(sample_program(), default_rules())
    variables, _ = labeled_variables(analysis, limit=100)
    planned, truncated = plan_annotations(analysis, variables)
    assert not truncated
    by_address = {(p.function, p.address): p for p in planned}
    red = HighlightSpec("standard", "red")
    assert by_address[(MAIN, 0x401004)].highlight == red and by_address[(MAIN, 0x401004)].comment is None
    assert by_address[(MAIN, 0x401008)].comment.startswith(f"{COMMENT_PREFIX} critical sink system")
    assert by_address[(MAIN, 0x401008)].highlight == red
    assert by_address[(HELPER, 0x401104)].highlight == red
    assert [(p.function, p.address) for p in planned] == sorted(by_address)
    comments_only, _ = plan_annotations(analysis, variables, highlights=False)
    assert all(p.highlight is None and p.comment for p in comments_only) and len(comments_only) == 2
    highlights_only, _ = plan_annotations(analysis, variables, comments=False)
    assert all(p.comment is None and p.highlight for p in highlights_only)
    nothing, _ = plan_annotations(analysis, variables, comments=False, highlights=False)
    assert nothing == ()
    capped, cut = plan_annotations(analysis, variables, max_annotations=1)
    assert len(capped) == 1 and cut
    with pytest.raises(ModelError):
        plan_annotations(analysis, ["not a variable"])
    with pytest.raises(ModelError):
        plan_annotations(analysis, variables, max_annotations=-1)


def test_plan_prefers_earlier_labels_for_colors():
    rules = RuleSet(labels=(ENV, NET), sources=(SourceRule("recv", "network", "args", [1]), SourceRule("recv", "environment", "return")))
    analysis = analyze(sample_program(), rules)
    variables = (LabeledVar(v("n"), 0x401004, LabelSet([NET, ENV])),)
    planned, _ = plan_annotations(analysis, variables)
    assert planned[0].highlight == HighlightSpec("custom", red=0, green=0xFF, blue=0x80)


def test_build_snapshot_round_trips():
    analysis = analyze(sample_program(), default_rules())
    variables, truncated = labeled_variables(analysis, limit=100)
    stray = LabeledVar(v("stray"), None, LabelSet([Label("zz-extra", "black")]))
    snapshot = build_snapshot(analysis, variables + (stray,), truncated, (), {"rules": "built-in rules", "extract_functions": 2})
    assert snapshot.labels[: len(default_rules().labels)] == default_rules().labels
    assert snapshot.labels[-1] == Label("zz-extra", "black")
    assert snapshot.stat("alerts") == 2 and snapshot.stat("labeled_variables") == len(variables) + 1
    assert snapshot.stat("rules") == "built-in rules" and snapshot.stat("complete") is True
    assert snapshot.stat("flows") == len(analysis.seeds.flows) and snapshot.stat("flows_truncated") is False
    assert decode_snapshot(encode_snapshot(snapshot)) == snapshot
    plain = build_snapshot(analysis, variables, False, ())
    assert plain.stat("rules") is None


def test_trace_caps_are_counted_and_stored(monkeypatch):
    whole = analyze(sample_program(), default_rules())
    assert whole.untraced_alerts == 0 and whole.untraced_labels == 0 and whole.stats.dropped_provenance == 0
    assert all(alert.traces for alert in whole.alerts)
    plain = build_snapshot(whole, (), False, ())
    for key in ("untraced_alerts", "untraced_labels", "dropped_provenance"):
        assert plain.stat(key) is None, key
    monkeypatch.setattr(analysis_module, "MAX_TRACED_ALERTS", 1)
    capped = analyze(sample_program(), default_rules())
    assert len(capped.alerts) == 2 and capped.alerts[0].traces and not capped.alerts[1].traces
    assert capped.untraced_alerts == 1 and capped.untraced_labels == 0
    monkeypatch.setattr(analysis_module, "MAX_TRACES_PER_ALERT", 0)
    labels = analyze(sample_program(), default_rules())
    assert labels.untraced_alerts == 1
    assert labels.untraced_labels == len(labels.alerts[0].labels_at_site) > 0
    snapshot = build_snapshot(labels, (), False, ())
    assert snapshot.stat("untraced_alerts") == 1 and snapshot.stat("untraced_labels") == labels.untraced_labels
    assert decode_snapshot(encode_snapshot(snapshot)) == snapshot
    untraced = analyze(sample_program(), default_rules(), traces=False)
    assert untraced.untraced_alerts == 0 and untraced.untraced_labels == 0  # nothing asked for, nothing missing


def test_exhausted_provenance_is_counted_and_stored(monkeypatch):
    monkeypatch.setattr(engine_module, "MAX_PROVENANCE", 0)
    analysis = analyze(sample_program(), default_rules())
    assert analysis.stats.dropped_provenance > 0 and analysis.stats.complete
    assert any(trace.truncated for alert in analysis.alerts for trace in alert.traces)
    snapshot = build_snapshot(analysis, (), False, ())
    assert snapshot.stat("dropped_provenance") == analysis.stats.dropped_provenance
    monkeypatch.setattr(engine_module, "MAX_PROVENANCE", 1)
    one = analyze(sample_program(), default_rules())
    assert one.stats.dropped_provenance == analysis.stats.dropped_provenance - 1


def test_plan_skips_sites_without_anything_to_show():
    analysis = analyze(sample_program(), default_rules())
    bare = SinkAlert(CallSite(MAIN, 0x401FF0, None, "x", [[v("a")]]), SinkRule("x"), LabelSet())
    empty = type(analysis)(analysis.program, analysis.rules, analysis.seeds, analysis.labels, (bare,), analysis.stats)
    planned, truncated = plan_annotations(empty, (), comments=False)
    assert planned == () and not truncated
