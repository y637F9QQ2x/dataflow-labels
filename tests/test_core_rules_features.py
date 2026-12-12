"""Rules features: open position ranges, sanitizers, replacing propagators, sink kinds, manual targets and sinks."""

from __future__ import annotations

import json
import random

import pytest

from dataflow_labels.core.analysis import analyze
from dataflow_labels.core.errors import ModelError, ParseError
from dataflow_labels.core.models import CallSite, Flow, FunctionInfo, Kind, Label, Program, SSADef, SSAVar
from dataflow_labels.core.rules import (
    MAX_ORIGIN_TEXT,
    ManualSink,
    ManualSource,
    PropagatorRule,
    RuleSet,
    SanitizerRule,
    SourceRule,
    dump_manual_sinks,
    dump_manual_sources,
    dump_rules,
    parse_manual_sinks,
    parse_manual_sources,
    parse_rules,
    seed,
    _positions_text,
)
from dataflow_labels.core.sinks import SinkRule

F = 0x401000
NET, ENV = Label("network"), Label("environment", "yellow")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def m(name: str) -> SSAVar:
    return SSAVar(F, name, 0)


def rules_with(**sections) -> RuleSet:
    sections.setdefault("labels", (NET, ENV))
    return RuleSet(**sections)


# --------------------------------------------------------------------- ranges


def test_open_ranges_in_every_position_list():
    document = {
        "version": 1,
        "labels": [{"name": "network"}],
        "sources": [{"function": "scanf", "label": "network", "target": "args", "indices": ["1.."]}],
        "propagators": [{"function": "sprintf", "from": [1, "3.."], "to": [0]}, {"function": "sscanf", "from": [0], "to": ["2.."]}],
        "sanitizers": [{"function": "zero", "args": ["0.."]}],
        "sinks": [{"function": "execl", "params": ["0.."], "severity": "critical"}],
    }
    rules = parse_rules(json.dumps(document))
    source = rules.sources[0]
    assert source.indices == () and source.indices_from == 1
    assert not source.selects(0) and source.selects(1) and source.selects(40)
    sprintf = rules.propagators[0]
    assert sprintf.selects_from(1) and not sprintf.selects_from(2) and sprintf.selects_from(9)
    assert rules.propagators[1].destinations(5) == [2, 3, 4] and rules.propagators[1].destinations(2) == []
    assert rules.sanitizers[0].cleaned(3) == [0, 1, 2]
    assert rules.sinks[0].selects(0) and rules.sinks[0].selects(11) and rules.sinks[0].params_from == 0
    text = dump_rules(rules)
    assert '"1.."' in text and '"3.."' in text
    assert parse_rules(text) == rules and dump_rules(parse_rules(text)) == text


def test_a_range_swallows_the_positions_it_covers_when_dumped():
    rule = PropagatorRule("x", (1, 4, 6), (0,), False, from_args_from=4)
    document = json.loads(dump_rules(rules_with(propagators=(rule,))))
    assert document["propagators"][0]["from"] == [1, "4.."]


@pytest.mark.parametrize(
    ("indices", "path"),
    [
        (["x.."], "$.sources[0].indices[0]"),
        (["1"], "$.sources[0].indices[0]"),
        (["1..", "2.."], "$.sources[0].indices[1]"),
        (["2000.."], "$.sources[0].indices[0]"),
        (["01.."], "$.sources[0].indices[0]"),
        ([1.5], ""),
    ],
)
def test_bad_ranges_name_their_location(indices, path):
    document = {"version": 1, "labels": [{"name": "n"}], "sources": [{"function": "f", "label": "n", "target": "args", "indices": indices}]}
    with pytest.raises(ParseError) as info:
        parse_rules(json.dumps(document))
    assert info.value.path.startswith(path)


def test_range_validation_in_models():
    with pytest.raises(ModelError):
        SourceRule("f", "network", "return", indices_from=1)
    with pytest.raises(ModelError):
        SourceRule("f", "network", "args", indices_from=-1)
    with pytest.raises(ModelError):
        PropagatorRule("f", to_args_from=5000)
    assert PropagatorRule("f", to_args_from=2).destinations(4) == [2, 3]


# ------------------------------------------------------------------ sanitizers


def test_sanitizer_defaults_and_validation():
    assert SanitizerRule("escape").to_return is True
    assert SanitizerRule("clean", args=[0]).to_return is False
    assert SanitizerRule("both", to_return=True, args=[1]).to_return is True
    assert SanitizerRule("f", labels=["network", "network"]).labels == ("network",)
    assert SanitizerRule("f").matches("__imp_f")
    for kwargs in (
        {"func_name_pattern": "f", "to_return": False},
        {"func_name_pattern": "f", "to_return": "yes"},
        {"func_name_pattern": "f", "labels": "network"},
        {"func_name_pattern": "f", "labels": ["bad label!"]},
        {"func_name_pattern": "", "to_return": True},
    ):
        with pytest.raises(ModelError):
            SanitizerRule(**kwargs)
    with pytest.raises(ModelError):
        rules_with(sanitizers=(SanitizerRule("f", labels=["missing"]),))


def test_sanitizer_parsing():
    document = {
        "version": 1,
        "labels": [{"name": "network"}],
        "sanitizers": [{"function": "escape", "labels": ["network"], "comment": "x"}, {"function": "clean", "args": [0]}],
    }
    rules = parse_rules(json.dumps(document))
    assert rules.sanitizers == (SanitizerRule("escape", ("network",), True), SanitizerRule("clean", (), False, (0,)))
    assert parse_rules(dump_rules(rules)) == rules
    for bad, path in (
        ({"function": "f", "return": 1}, "$.sanitizers[0].return"),
        ({"function": "f", "return": False}, "$.sanitizers[0]"),
        ({"function": "f", "labels": [1]}, "$.sanitizers[0].labels[0]"),
        ({"function": "f", "extra": 1}, "$.sanitizers[0]"),
        ({"labels": []}, "$.sanitizers[0]"),
    ):
        with pytest.raises(ParseError) as info:
            parse_rules(json.dumps({"version": 1, "labels": [{"name": "network"}], "sanitizers": [bad]}))
        assert info.value.path == path, (bad, info.value.path)


def test_replace_flag():
    rules = parse_rules('{"version": 1, "propagators": [{"function": "strlen", "from": [0], "return": true, "replace": true}]}')
    assert rules.propagators[0].replace is True
    assert '"replace": true' in dump_rules(rules) and parse_rules(dump_rules(rules)) == rules
    assert '"replace"' not in dump_rules(rules_with(propagators=(PropagatorRule("x", to_return=True),)))
    with pytest.raises(ModelError):
        PropagatorRule("x", to_return=True, replace=1)
    with pytest.raises(ParseError):
        parse_rules('{"version": 1, "propagators": [{"function": "x", "return": true, "replace": "yes"}]}')


# -------------------------------------------------------------------- sink kinds


def test_sink_kinds_in_rules_files():
    document = {
        "version": 1,
        "sinks": [{"kind": "indirect-call", "severity": "high"}, {"kind": "store-address"}, {"function": "system", "params": [0]}],
    }
    rules = parse_rules(json.dumps(document))
    assert [rule.kind for rule in rules.sinks] == ["indirect-call", "store-address", "call"]
    assert rules.sink_kinds == {"indirect-call", "store-address", "call"}
    assert rules.sinks[0].display_name == "indirect-call" and rules.sinks[0].func_name_pattern == "*"
    assert parse_rules(dump_rules(rules)) == rules
    assert '"kind": "indirect-call"' in dump_rules(rules)
    for bad, path in (
        ({"kind": "teleport"}, "$.sinks[0].kind"),
        ({"kind": "indirect-call", "function": "x"}, "$.sinks[0]"),
        ({"kind": "store-address", "params": [0]}, "$.sinks[0]"),
        ({"severity": "high"}, "$.sinks[0]"),
    ):
        with pytest.raises(ParseError) as info:
            parse_rules(json.dumps({"version": 1, "sinks": [bad]}))
        assert info.value.path == path, (bad, info.value.path)
    with pytest.raises(ModelError):
        dump_rules(rules_with(sinks=(SinkRule("*", address=0x10),)))


# ------------------------------------------------------------- manual sources


def test_manual_source_targets():
    arg = ManualSource(0x10, "network", "arg", 1)
    param = ManualSource(0x20, "network", "param")
    one_param = ManualSource(0x20, "network", "param", 2)
    assert "argument 1 of the call at 0x10" in arg.describe()
    assert param.describe() == "every parameter of the function at 0x20"
    assert one_param.describe() == "parameter 2 of the function at 0x20"
    assert ManualSource(0x30, "network").describe() == "the variables defined at 0x30"
    assert sorted([one_param, param, arg, ManualSource(0x10, "network")]) == [ManualSource(0x10, "network"), arg, param, one_param]
    assert ManualSource(0x10, "network").__lt__(5) is NotImplemented
    for args in ((0x10, "network", "arg"), (0x10, "network", "defs", 1), (0x10, "network", "heap"), (0x10, "network", "arg", -1)):
        with pytest.raises(ModelError):
            ManualSource(*args)


def test_manual_sources_round_trip_with_targets():
    sources = [ManualSource(0x10, "network", "arg", 1), ManualSource(0x20, "file", "param"), ManualSource(0x30, "x")]
    text = dump_manual_sources(sources)
    assert '"target": "arg"' in text and '"index": 1' in text
    assert parse_manual_sources(text) == tuple(sorted(sources))
    for entry in (
        {"address": "0x10", "label": "x", "target": "heap"},
        {"address": "0x10", "label": "x", "target": "arg"},
        {"address": "0x10", "label": "x", "index": "1"},
        {"address": "0x10", "label": "x", "target": 5},
    ):
        with pytest.raises(ParseError):
            parse_manual_sources(json.dumps({"format": "dataflow-labels-manual-sources", "version": 1, "sources": [entry]}))


def test_manual_sinks():
    sink = ManualSink(0x10, (1,), "CRITICAL", " my sink ")
    assert sink.severity == "critical" and sink.name == "my sink"
    rule = sink.rule()
    assert rule.address == 0x10 and rule.param_indices == (1,) and rule.display_name == "my sink"
    assert ManualSink(0x10).rule().name == "manual sink"
    assert SinkRule("*", address=0x20).display_name == "manual sink at 0x20"
    assert sorted([ManualSink(0x20), ManualSink(0x10, (2,)), ManualSink(0x10)]) == [ManualSink(0x10), ManualSink(0x10, (2,)), ManualSink(0x20)]
    assert ManualSink(0x10).__lt__("x") is NotImplemented
    for kwargs in ({"address": -1}, {"address": 1, "severity": "urgent"}, {"address": 1, "params": [9999]}, {"address": 1, "name": "a\nb"}):
        with pytest.raises(ModelError):
            ManualSink(**kwargs)
    text = dump_manual_sinks([ManualSink(0x20, (0, 1), "low", "n"), ManualSink(0x10)])
    assert parse_manual_sinks(text) == (ManualSink(0x10), ManualSink(0x20, (0, 1), "low", "n"))
    assert dump_manual_sinks(parse_manual_sinks(text)) == text
    with pytest.raises(ModelError):
        dump_manual_sinks(["x"])


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"format": "dataflow-labels-manual-sinks", "version": 1},
        {"format": "other", "version": 1, "sinks": []},
        {"format": "dataflow-labels-manual-sinks", "version": 2, "sinks": []},
        {"format": "dataflow-labels-manual-sinks", "version": 1, "sinks": [{"address": "0x1"}]},
        {"format": "dataflow-labels-manual-sinks", "version": 1, "sinks": [{"address": "0x1", "params": [-1], "severity": "low", "name": ""}]},
        {"format": "dataflow-labels-manual-sinks", "version": 1, "sinks": [{"address": "0x1", "params": [], "severity": "urgent", "name": ""}]},
    ],
)
def test_manual_sink_errors(document):
    with pytest.raises(ParseError):
        parse_manual_sinks(json.dumps(document))


def test_manual_sinks_fuzz():
    rng = random.Random(7)
    base = dump_manual_sinks([ManualSink(0x401000 + i, (i % 3,), "high") for i in range(4)]).encode()
    for _ in range(2500):
        data = bytearray(base)
        for _ in range(rng.randint(1, 3)):
            position = rng.randrange(len(data))
            if rng.random() < 0.5:
                data[position] = rng.randrange(256)
            else:
                del data[position : position + rng.randint(1, 8)]
        try:
            assert all(isinstance(item, ManualSink) for item in parse_manual_sinks(bytes(data)))
        except ParseError:
            pass


# ---------------------------------------------------------------------- seeding


def _program() -> Program:
    """main(argc, argv): n = recv(fd, &buf); strcpy(&dst, &buf); e = escape(n); clean(&buf); system(&dst)."""
    argc, argv, entry = v("argc", 0), v("argv", 0), m("<*argv#0 at entry>")
    n, e, copy = v("n"), v("e"), v("copy")
    buf_after, buf_seen, dst_after, clean_after = m("<buf after 0x1004>"), m("<buf before 0x1008>"), m("<dst after 0x1008>"), m("<buf after 0x1010>")
    defs = [
        SSADef(argc, Kind.PARAM, index=0),
        SSADef(argv, Kind.PARAM, index=1),
        SSADef(n, Kind.CALL, [v("fd", 0)], callee=0x9000, address=0x1004),
        SSADef(buf_after, Kind.ASSIGN, address=0x1004),
        SSADef(buf_seen, Kind.ASSIGN, [buf_after]),
        SSADef(copy, Kind.CALL, [buf_seen], callee=0x9008, address=0x1008),
        SSADef(dst_after, Kind.ASSIGN, address=0x1008),
        SSADef(e, Kind.CALL, [n], callee=0x9010, address=0x100C),
        SSADef(clean_after, Kind.ASSIGN, address=0x1010),
    ]
    sites = [
        CallSite(F, 0x1004, 0x9000, "recv", [[v("fd", 0)], []], [n], writes=[[], [buf_after]]),
        CallSite(F, 0x1008, 0x9008, "strcpy", [[], [buf_seen]], [copy], writes=[[dst_after], []]),
        CallSite(F, 0x100C, 0x9010, "escape", [[n]], [e], writes=[[]]),
        CallSite(F, 0x1010, 0x9018, "clean", [[]], writes=[[clean_after]]),
        CallSite(F, 0x1014, None, "", [[v("fp")]], kind="indirect-call"),
    ]
    info = FunctionInfo(F, "main", param_writes=(), param_contents=((1, entry),))
    return Program(defs, [info], sites)


def test_seeding_labels_written_memory_and_parameter_memory():
    rules = rules_with(
        labels=(NET, ENV, Label("argv", "magenta")),
        sources=(SourceRule("recv", "network", "args", [1]), SourceRule("recv", "network"), SourceRule("main", "argv", "params", [1])),
        propagators=(PropagatorRule("strcpy", [1], [0], True),),
        sanitizers=(SanitizerRule("escape"), SanitizerRule("clean", ("network",), args=[0])),
    )
    seeds = seed(_program(), rules)
    initial = dict(seeds.initial_labels)
    assert initial[m("<buf after 0x1004>")] == {NET} and initial[v("n")] == {NET}
    assert initial[v("argv", 0)] == {Label("argv", "magenta")} == initial[m("<*argv#0 at entry>")]
    assert Flow(m("<buf before 0x1008>"), m("<dst after 0x1008>")) in seeds.flows
    assert Flow(m("<buf before 0x1008>"), v("copy")) in seeds.flows
    assert seeds.filters[v("e")] == set(rules.labels) and seeds.filters[m("<buf after 0x1010>")] == {NET}
    origin = dict(seeds.origins[m("<buf after 0x1004>")])["network"]
    assert origin.text == "recv argument 1 (source rule)" and origin.address == 0x1004 and origin.func == F
    assert dict(seeds.origins[v("n")])["network"].text == "recv result (source rule)"
    assert dict(seeds.origins[v("argv", 0)])["argv"].text.startswith("parameter 1 of main")


def test_replacing_propagators_make_outputs_opaque():
    rules = rules_with(propagators=(PropagatorRule("strcpy", [1], [0], replace=True),))
    assert seed(_program(), rules).opaque == {v("copy")}


def test_manual_source_targets_in_seeding():
    program = _program()
    manual = [
        ManualSource(0x1008, "network", "arg", 0),
        ManualSource(F, "environment", "param", 1),
        ManualSource(F, "environment", "param"),
        ManualSource(0x1004, "environment"),
        ManualSource(0x1008, "network", "arg", 7),
        ManualSource(0x9999, "network", "param"),
        ManualSource(0x9999, "network"),
    ]
    seeds = seed(program, rules_with(), manual)
    initial = dict(seeds.initial_labels)
    assert initial[m("<dst after 0x1008>")] == {NET}
    assert initial[v("argv", 0)] == {ENV} == initial[v("argc", 0)] == initial[m("<*argv#0 at entry>")]
    assert initial[m("<buf after 0x1004>")] == {ENV} and initial[v("n")] == {ENV}  # defs at a call: result and written memory
    assert seeds.unmatched_manual == (
        ManualSource(0x1008, "network", "arg", 7),
        ManualSource(0x9999, "network"),
        ManualSource(0x9999, "network", "param"),
    )
    assert seeds.unmatched_manual_addresses == (0x1008, 0x9999)
    assert dict(seeds.origins[m("<dst after 0x1008>")])["network"].text.startswith("manual source (the memory argument 0")


def test_pseudo_sites_are_ignored_by_seeding():
    rules = rules_with(sources=(SourceRule("*", "network", "args"),))
    seeds = seed(_program(), rules)
    assert v("fp") not in seeds.initial_labels


# --------------------------------------------------------------------- writer


def test_writer_predicate():
    rules = rules_with(
        sources=(SourceRule("recv", "network", "args", [1]), SourceRule("recv", "network")),
        propagators=(PropagatorRule("sprintf", (1,), (0,)), PropagatorRule("sscanf", (0,), to_args_from=2)),
        sanitizers=(SanitizerRule("clean", args=[3]),),
    )
    writes = rules.writer([ManualSource(0x50, "network", "arg", 2), ManualSource(0x60, "network")])
    assert writes("__imp_recv", 0x10, 1, 4) and not writes("recv", 0x10, 0, 4)
    assert writes("sprintf", 0x10, 0, 3) and not writes("sprintf", 0x10, 1, 3)
    assert writes("sscanf", 0x10, 5, 6) and not writes("sscanf", 0x10, 1, 6)
    assert writes("clean", 0x10, 3, 4) and not writes("clean", 0x10, 3, 3)
    assert writes("anything", 0x50, 2, 3) and not writes("anything", 0x50, 1, 3)
    assert writes("anything", 0x60, 0, 1) and writes("", 0x60, 5, 6)
    assert not writes("", 0x10, 0, 1) and not writes("strlen", 0x10, 0, 1)
    with pytest.raises(ModelError):
        rules.writer(["x"])


def test_mentions():
    rules = rules_with(sources=(SourceRule("recv", "network"),), sinks=(SinkRule("system"), SinkRule("*", kind="indirect-call")))
    assert rules.mentions("__imp_recv") and rules.mentions("system@plt")
    assert not rules.mentions("printf") and not rules.mentions("")


# ---------------------------------------------------------------- origin texts


def test_a_source_rule_with_many_positions_has_a_short_origin():
    """64 positions (the most a rule may list) and an open range on an 80-character callee still fit an origin text."""
    callee = "c" * 80
    document = {
        "version": 1,
        "labels": [{"name": "network"}],
        "sources": [{"function": callee, "label": "network", "target": "args", "indices": list(range(63)) + ["1000.."]}],
    }
    rules = parse_rules(json.dumps(document))
    assert len(rules.sources[0].indices) == 63 and rules.sources[0].indices_from == 1000
    args = [[v(f"a{i}")] for i in range(70)]
    writes = [[m(f"<w{i} after 0x10>")] for i in range(70)]
    defs = [SSADef(m(f"<w{i} after 0x10>"), Kind.ASSIGN, address=0x10) for i in range(70)]
    program = Program(defs, [FunctionInfo(F, "main")], [CallSite(F, 0x10, 0x9000, callee, args, writes=writes)])
    seeds = seed(program, rules)
    origin = dict(seeds.origins[m("<w0 after 0x10>")])["network"]
    assert len(origin.text) <= MAX_ORIGIN_TEXT and origin.text.endswith("(source rule)")
    assert origin.text == f"{callee} argument 0, 1, 2, 3, 4, 5, 6, 7, 55 more, 1000.. (source rule)"
    analysis = analyze(program, rules)
    assert analysis.labels[m("<w0 after 0x10>")].names() == ("network",)
    assert analysis.labels[m("<w62 after 0x10>")].names() == ("network",) and m("<w63 after 0x10>") not in seeds.initial_labels
    assert _positions_text((), None) == "every argument" and _positions_text((1, 2), 3) == "1, 2, 3.."
    assert _positions_text(tuple(range(9)), None) == "0, 1, 2, 3, 4, 5, 6, 7, 1 more"


# ---------------------------------------------------------------- flow limits


def _old_add_flows(flows: set, max_flows: int, truncated: bool, sources, targets) -> bool:
    """add_flows of 1.0.0 (kept going after the cap): the oracle for the early return."""
    sources = list(sources)
    for target in dict.fromkeys(targets):
        for source in sources:
            if source == target:
                continue
            flow = Flow(source, target)
            if flow in flows:
                continue
            if len(flows) >= max_flows:
                truncated = True
                continue
            flows.add(flow)
    return truncated


def _wide_program(width: int, sites: int = 3) -> Program:
    """Calls to ``cp`` whose argument 1 has ``width`` variables and whose argument 0 writes ``width`` objects."""
    defs, call_sites = [], []
    for site in range(sites):
        written = [m(f"<d{site}.{i} after {site:#x}>") for i in range(width)]
        defs.extend(SSADef(var, Kind.ASSIGN, address=0x100 + site) for var in written)
        call_sites.append(CallSite(F, 0x100 + site, 0x9000, "cp", [[], [v(f"s{site}.{i}") for i in range(width)]], writes=[written, []]))
    return Program(defs, [FunctionInfo(F, "main")], call_sites)


def test_flows_stop_at_the_cap_with_the_same_result(monkeypatch):
    from dataflow_labels.core import rules as rules_module

    width = 100
    program = _wide_program(width)
    rules = rules_with(propagators=(PropagatorRule("cp", [1], [0]),))
    expected_flows: set = set()
    expected_truncated = False
    for site in program.call_sites:
        sources = [var for group in site.args[1:] for var in group]
        expected_truncated = _old_add_flows(expected_flows, 10, expected_truncated, sources, site.written(0))
    built = []

    class CountingFlow(Flow):
        def __init__(self, *args, **kwargs):
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(rules_module, "Flow", CountingFlow)
    seeds = seed(program, rules, max_flows=10)
    pairs = {(flow.src, flow.dst) for flow in seeds.flows}
    assert pairs == {(flow.src, flow.dst) for flow in expected_flows} and len(seeds.flows) == 10
    assert seeds.flows_truncated is expected_truncated is True
    assert len(built) == 11  # ten flows and the first one over the cap; 30000 pairs before
    monkeypatch.undo()
    assert seed(_wide_program(3, 1), rules, max_flows=9).flows_truncated is False


def test_flows_are_sorted_like_the_dataclass_order():
    rng = random.Random(9)
    for _ in range(50):
        names = ["a", "b", "<x>", "ä", "a~2"]
        flows = {
            Flow(SSAVar(F, rng.choice(names), rng.randrange(3)), SSAVar(F, rng.choice(names), rng.randrange(3)))
            for _ in range(rng.randint(1, 30))
        }
        flows = {flow for flow in flows if flow.src != flow.dst}
        defs = [SSADef(flow.dst, Kind.ASSIGN) for flow in flows]
        sites = [CallSite(F, 0x10 + i, 0x9000, "cp", [[], [flow.src]], writes=[[flow.dst], []]) for i, flow in enumerate(sorted(flows))]
        program = Program({d.var: d for d in defs}.values(), [FunctionInfo(F, "main")], sites)
        seeds = seed(program, rules_with(propagators=(PropagatorRule("cp", [1], [0]),)))
        assert list(seeds.flows) == sorted(seeds.flows) and set(seeds.flows) == flows
