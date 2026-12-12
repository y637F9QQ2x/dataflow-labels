"""Sink rules, alerts and check_sinks."""

from __future__ import annotations

import pytest

from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.models import EMPTY, CallSite, Label, LabelSet, SSAVar
from dataflow_labels.core.sinks import SEVERITIES, SinkAlert, SinkRule, check_sinks, severity_rank

F = 0x401000
NET = Label("network", "red")
ENV = Label("environment", "yellow")
FILE = Label("file", "orange")


def v(name: str, version: int = 1) -> SSAVar:
    return SSAVar(F, name, version)


def site(address: int, name: str, *groups: list[SSAVar], callee: int | None = 0x9000) -> CallSite:
    return CallSite(F, address, callee, name, [list(group) for group in groups])


# ---------------------------------------------------------------- SinkRule


def test_sink_rule_normalization():
    rule = SinkRule("system|popen", [2, 0, 2], " HIGH ", ["network", "network", "file"], "  command  ")
    assert rule.param_indices == (0, 2)
    assert rule.severity == "high"
    assert rule.labels == ("file", "network")
    assert rule.name == "command" and rule.display_name == "command"
    assert SinkRule("system").display_name == "system"
    assert SinkRule("system").severity == "medium" and SinkRule("system").param_indices == ()
    assert rule.pattern.alternatives == ("system", "popen")
    assert rule.matches("__imp_system") and rule.matches("popen@plt") and not rule.matches("systemd")
    assert rule.selects(0) and rule.selects(2) and not rule.selects(1)
    assert SinkRule("x").selects(99)
    assert SinkRule("x", [0], "low") == SinkRule("x", (0,), "low")
    assert hash(SinkRule("x")) == hash(SinkRule("x"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"func_name_pattern": ""},
        {"func_name_pattern": "a||b"},
        {"func_name_pattern": 5},
        {"func_name_pattern": "x", "param_indices": [-1]},
        {"func_name_pattern": "x", "param_indices": [True]},
        {"func_name_pattern": "x", "param_indices": [1024]},
        {"func_name_pattern": "x", "param_indices": "0"},
        {"func_name_pattern": "x", "param_indices": 0},
        {"func_name_pattern": "x", "param_indices": list(range(65))},
        {"func_name_pattern": "x", "severity": "severe"},
        {"func_name_pattern": "x", "severity": 3},
        {"func_name_pattern": "x", "labels": "network"},
        {"func_name_pattern": "x", "labels": 5},
        {"func_name_pattern": "x", "labels": ["bad|label"]},
        {"func_name_pattern": "x", "labels": [f"l{i}" for i in range(257)]},
        {"func_name_pattern": "x", "name": "a\nb"},
        {"func_name_pattern": "x", "name": "n" * 129},
        {"func_name_pattern": "x", "name": None},
    ],
)
def test_sink_rule_rejects(kwargs):
    with pytest.raises(ModelError):
        SinkRule(**kwargs)


def test_accepts_filters_by_label_name():
    both = LabelSet([NET, ENV])
    assert SinkRule("x").accepts(both) is both
    assert SinkRule("x", labels=["network"]).accepts(both) == {NET}
    assert SinkRule("x", labels=["file"]).accepts(both) == EMPTY


def test_severity_rank():
    assert [severity_rank(s) for s in SEVERITIES] == [0, 1, 2, 3, 4]
    assert severity_rank("unknown") == -1


# ---------------------------------------------------------------- SinkAlert


def test_sink_alert_validation():
    call = site(0x401010, "system", [v("a")], [v("b")])
    rule = SinkRule("system")
    alert = SinkAlert(call, rule, [NET, ENV], [(0, [NET]), (1, LabelSet([ENV]))])
    assert alert.labels_at_site == {NET, ENV} and alert.param_labels == ((0, LabelSet([NET])), (1, LabelSet([ENV])))
    assert SinkAlert(call, rule, [NET]).param_labels == ()
    assert alert.sort_key() == call.sort_key()
    for args in (
        ("site", rule, [NET]),
        (call, "rule", [NET]),
        (call, rule, "labels"),
        (call, rule, [NET], [(2, [NET])]),
        (call, rule, [NET], [(1, [NET]), (0, [NET])]),
        (call, rule, [NET], [(0, [NET]), (0, [NET])]),
        (call, rule, [NET], [(0, [])]),
        (call, rule, [NET], [(0, [NET], 1)]),
        (call, rule, [NET], [[0, [NET]]]),
        (call, rule, [NET], "pairs"),
        (call, rule, [NET, ENV], [(0, [NET])]),
        (call, rule, [NET], [(-1, [NET])]),
        (site(0x1, "system"), rule, [NET], [(0, [NET])]),
    ):
        with pytest.raises(ModelError):
            SinkAlert(*args)


# --------------------------------------------------------------- check_sinks


def test_alert_for_labeled_argument():
    a, b = v("a"), v("b")
    sites = [site(0x401010, "__imp_system", [a]), site(0x401020, "system", [b])]
    alerts = check_sinks({a: LabelSet([NET])}, sites, [SinkRule("system", [0], "critical", name="command")])
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.site.address == 0x401010 and alert.rule.name == "command"
    assert alert.labels_at_site == {NET} and alert.param_labels == ((0, LabelSet([NET])),)


def test_param_indices_select_arguments():
    dst, src, size = v("dst"), v("src"), v("size")
    labels = {src: LabelSet([NET]), size: LabelSet([FILE])}
    call = site(0x401010, "memcpy", [dst], [src], [size])
    only_size = check_sinks(labels, [call], [SinkRule("memcpy", [2], "high")])
    assert [(a.labels_at_site, a.param_labels) for a in only_size] == [(LabelSet([FILE]), ((2, LabelSet([FILE])),))]
    every = check_sinks(labels, [call], [SinkRule("memcpy")])
    assert every[0].param_labels == ((1, LabelSet([NET])), (2, LabelSet([FILE])))
    assert every[0].labels_at_site == {NET, FILE}
    beyond = check_sinks(labels, [call], [SinkRule("memcpy", [5])])
    assert beyond == []


def test_label_filter_and_multiple_rules():
    a = v("a")
    call = site(0x401010, "system", [a])
    labels = {a: LabelSet([NET, ENV])}
    rules = [SinkRule("system", [0], "critical", ["environment"], "env"), SinkRule("sys*", [0], "low", name="any"), SinkRule("system", [0], "high", ["file"])]
    alerts = check_sinks(labels, [call], rules)
    assert [(a.rule.name, a.labels_at_site) for a in alerts] == [("env", LabelSet([ENV])), ("any", LabelSet([NET, ENV]))]


def test_arguments_join_all_their_variables():
    base, index = v("base"), v("index")
    call = site(0x401010, "system", [base, index])
    alerts = check_sinks({index: LabelSet([NET]), base: [ENV]}, [call], [SinkRule("system")])
    assert alerts[0].labels_at_site == {NET, ENV}


def test_calls_without_names_or_arguments_never_match():
    a = v("a")
    labels = {a: LabelSet([NET])}
    indirect = site(0x401010, "", [a], callee=None)
    no_args = site(0x401020, "system")
    assert check_sinks(labels, [indirect, no_args], [SinkRule("*")]) == []
    assert check_sinks(labels, [indirect], []) == []


def test_results_are_sorted_and_deduplicated():
    a = v("a")
    labels = {a: LabelSet([NET])}
    late, early = site(0x401020, "system", [a]), site(0x401010, "system", [a])
    alerts = check_sinks(labels, [late, early, late], [SinkRule("system")])
    assert [alert.site.address for alert in alerts] == [0x401010, 0x401020]


def test_unlabeled_arguments_produce_nothing():
    a = v("a")
    assert check_sinks({}, [site(0x401010, "system", [a])], [SinkRule("system")]) == []
    assert check_sinks({a: EMPTY}, [site(0x401010, "system", [a])], [SinkRule("system")]) == []


def test_a_manual_sink_at_a_call_with_several_targets_alerts_once():
    """An indirect call resolved to two targets is two call sites at one address with the same arguments."""
    a = v("a")
    labels = {a: LabelSet([NET])}
    first = site(0x401010, "system", [a], callee=0x9000)
    second = site(0x401010, "popen", [a], callee=0x9008)
    manual = SinkRule("*", [0], "high", name="manual sink", address=0x401010)
    alerts = check_sinks(labels, [second, first], [manual])
    assert len(alerts) == 1 and alerts[0].site == min(first, second, key=lambda item: item.sort_key())
    # Rules matched by name still alert at each matching site.
    named = check_sinks(labels, [first, second], [SinkRule("system|popen", [0]), manual])
    assert sorted(alert.site.callee_name for alert in named if alert.rule.address is None) == ["popen", "system"]
    assert len([alert for alert in named if alert.rule.address is not None]) == 1
    # The same address in another function (shared code) is another call.
    elsewhere = CallSite(0x402000, 0x401010, 0x9000, "system", [[SSAVar(0x402000, "b", 1)]])
    both = check_sinks({**labels, SSAVar(0x402000, "b", 1): LabelSet([NET])}, [first, second, elsewhere], [manual])
    assert sorted(alert.site.func for alert in both) == [F, 0x402000]


@pytest.mark.parametrize(
    "args",
    [
        ([], [], []),
        ({}, "sites", []),
        ({}, [object()], []),
        ({}, 5, []),
        ({}, [], "rules"),
        ({}, [], [object()]),
        ({}, [], 5),
        ({v("a"): ["not a label"]}, [site(0x1, "system", [v("a")])], [SinkRule("system")]),
    ],
)
def test_check_sinks_validation(args):
    with pytest.raises(ModelError):
        check_sinks(*args)
