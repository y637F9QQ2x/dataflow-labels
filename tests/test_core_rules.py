"""Rule models, the rules file parser/writer, the built-in rules and seeding."""

from __future__ import annotations

import json
import random

import pytest

from dataflow_labels.core.errors import ModelError, ParseError
from dataflow_labels.core.models import CallSite, Flow, FunctionInfo, Kind, Label, LabelSet, Program, SSADef, SSAVar, memory_var
from dataflow_labels.core.rules import (
    DEFAULT_RULES_TEXT,
    MAX_RULES_BYTES,
    ManualSource,
    PropagatorRule,
    RuleSet,
    SourceRule,
    default_rules,
    dump_manual_sources,
    dump_rules,
    parse_manual_sources,
    parse_rules,
    rules_from_dict,
    rules_to_dict,
    seed,
)
from dataflow_labels.core.sinks import SinkRule

F, G = 0x401000, 0x402000
NET = Label("network", "red")
ENV = Label("environment", "yellow")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def ruleset(**sections) -> RuleSet:
    sections.setdefault("labels", (NET, ENV))
    return RuleSet(**sections)


# --------------------------------------------------------------- rule models


def test_source_rule():
    rule = SourceRule("recv|recvfrom", "network", " ARGS ", [1, 1])
    assert rule.target == "args" and rule.indices == (1,)
    assert rule.matches("__imp_recv") and not rule.matches("recvmsg")
    assert rule.selects(1) and not rule.selects(0)
    assert SourceRule("getenv", "environment").target == "return"
    assert SourceRule("main", "argv", "params").selects(7)
    for kwargs in (
        {"func_name_pattern": "", "label": "network"},
        {"func_name_pattern": "x", "label": "bad label!"},
        {"func_name_pattern": "x", "label": "network", "target": "memory"},
        {"func_name_pattern": "x", "label": "network", "target": 1},
        {"func_name_pattern": "x", "label": "network", "target": "return", "indices": [0]},
        {"func_name_pattern": "x", "label": "network", "target": "args", "indices": [-1]},
    ):
        with pytest.raises(ModelError):
            SourceRule(**kwargs)


def test_propagator_rule():
    rule = PropagatorRule("strcpy", [1], [0], True)
    assert rule.matches("strcpy@plt") and rule.selects_from(1) and not rule.selects_from(0)
    assert PropagatorRule("strdup", to_return=True).selects_from(3)
    for kwargs in (
        {"func_name_pattern": "strcpy", "from_args": [1]},
        {"func_name_pattern": "strcpy", "to_args": [0], "to_return": 1},
        {"func_name_pattern": "strcpy", "to_args": [2000]},
        {"func_name_pattern": "|", "to_return": True},
    ):
        with pytest.raises(ModelError):
            PropagatorRule(**kwargs)


def test_manual_source():
    assert sorted([ManualSource(2, "b"), ManualSource(1, "z"), ManualSource(1, "a")]) == [
        ManualSource(1, "a"),
        ManualSource(1, "z"),
        ManualSource(2, "b"),
    ]
    for args in ((-1, "x"), ("0x1", "x"), (1, ""), (1, "a|b")):
        with pytest.raises(ModelError):
            ManualSource(*args)


def test_ruleset_consistency():
    rules = ruleset(sources=[SourceRule("recv", "network")], sinks=[SinkRule("system", labels=["environment"])])
    assert rules.label("network") == NET and rules.label("missing") is None
    assert rules.label_names == ("network", "environment")
    assert rules.priority(NET) == 0 and rules.priority(ENV) == 1 and rules.priority(Label("other")) == 2
    for kwargs in (
        {"labels": [NET, Label("network", "blue")]},
        {"labels": [NET], "sources": [SourceRule("getenv", "environment")]},
        {"labels": [NET], "sinks": [SinkRule("system", labels=["environment"])]},
        {"labels": ["network"]},
        {"labels": [NET], "sources": "recv"},
        {"labels": [NET], "propagators": [SinkRule("x")]},
        {"labels": [NET], "sinks": [PropagatorRule("x", to_return=True)]},
        {"labels": [Label(f"l{i}") for i in range(257)]},
    ):
        with pytest.raises(ModelError):
            RuleSet(**kwargs)


# ------------------------------------------------------------------ parsing


FULL_DOCUMENT = {
    "format": "dataflow-labels-rules",
    "version": 1,
    "comment": "test rules\nwith two lines",
    "labels": [{"name": "network", "color": "red", "comment": "sockets"}, {"name": "environment"}],
    "sources": [
        {"function": "recv", "label": "network", "target": "args", "indices": [1]},
        {"function": "getenv", "label": "environment"},
    ],
    "propagators": [{"function": "strcpy", "from": [1], "to": [0], "return": True}, {"function": "strdup", "return": True}],
    "sinks": [
        {"function": "system", "params": [0], "severity": "critical", "labels": ["network"], "name": "command"},
        {"function": "printf"},
    ],
}


def test_parse_full_document_with_defaults():
    rules = parse_rules(json.dumps(FULL_DOCUMENT))
    assert rules.labels == (Label("network", "red"), Label("environment", "red"))
    assert rules.sources[1] == SourceRule("getenv", "environment", "return", ())
    assert rules.propagators == (PropagatorRule("strcpy", (1,), (0,), True), PropagatorRule("strdup", (), (), True))
    assert rules.sinks[0] == SinkRule("system", (0,), "critical", ("network",), "command")
    assert rules.sinks[1] == SinkRule("printf", (), "medium", (), "")
    assert parse_rules('{"version": 1}') == RuleSet()
    assert parse_rules(json.dumps(FULL_DOCUMENT).encode("utf-8")) == rules
    assert parse_rules(b"\xef\xbb\xbf" + json.dumps(FULL_DOCUMENT).encode("utf-8")) == rules


def test_round_trip_is_exact_and_canonical():
    for rules in (default_rules(), parse_rules(json.dumps(FULL_DOCUMENT)), RuleSet()):
        text = dump_rules(rules)
        assert parse_rules(text) == rules
        assert dump_rules(parse_rules(text)) == text
        assert rules_from_dict(rules_to_dict(rules)) == rules
        assert text.endswith("\n") and text.isascii()


def test_random_rule_sets_round_trip():
    rng = random.Random(42)
    names = ["net", "env", "file", "argv", "db", "cli"]
    colors = ["red", "blue", "green", "#a0b1c2", "orange"]
    for _ in range(300):
        labels = [Label(name, rng.choice(colors)) for name in rng.sample(names, rng.randint(1, len(names)))]
        label_names = [label.name for label in labels]
        sources = []
        for _ in range(rng.randint(0, 4)):
            target = rng.choice(["return", "args", "params"])
            indices = [] if target == "return" else rng.sample(range(6), rng.randint(0, 3))
            sources.append(SourceRule(rng.choice(["recv", "read|fread", "get*env", "main"]), rng.choice(label_names), target, indices))
        propagators = [
            PropagatorRule(rng.choice(["strcpy", "mem*", "sprintf|snprintf"]), rng.sample(range(5), rng.randint(0, 2)), rng.sample(range(5), rng.randint(1, 2)), rng.random() < 0.5)
            for _ in range(rng.randint(0, 3))
        ]
        sinks = [
            SinkRule(rng.choice(["system", "exec*", "printf|fprintf"]), rng.sample(range(5), rng.randint(0, 2)), rng.choice(["info", "low", "medium", "high", "critical"]), rng.sample(label_names, rng.randint(0, min(2, len(label_names)))), rng.choice(["", "sink name"]))
            for _ in range(rng.randint(0, 4))
        ]
        rules = RuleSet(tuple(labels), tuple(sources), tuple(propagators), tuple(sinks))
        text = dump_rules(rules)
        assert parse_rules(text) == rules
        assert dump_rules(parse_rules(text)) == text


@pytest.mark.parametrize(
    ("document", "path"),
    [
        ([], "$"),
        ({}, "$"),
        ({"version": 2}, "$.version"),
        ({"version": True}, "$.version"),
        ({"version": 1, "format": "other"}, "$.format"),
        ({"version": 1, "extra": 1}, "$"),
        ({"version": 1, "labels": {}}, "$.labels"),
        ({"version": 1, "labels": [{"name": "a b c ", "color": "red"}]}, "$.labels[0]"),
        ({"version": 1, "labels": [{"color": "red"}]}, "$.labels[0]"),
        ({"version": 1, "labels": [{"name": "x", "colour": "red"}]}, "$.labels[0]"),
        ({"version": 1, "labels": [{"name": "x", "color": "mauve"}]}, "$.labels[0]"),
        ({"version": 1, "labels": [{"name": "x"}, {"name": "x"}]}, "$"),
        ({"version": 1, "sources": [{"function": "recv"}]}, "$.sources[0]"),
        ({"version": 1, "labels": [{"name": "x"}], "sources": [{"function": "recv", "label": "y"}]}, "$"),
        ({"version": 1, "labels": [{"name": "x"}], "sources": [{"function": "recv", "label": "x", "indices": [-1]}]}, "$.sources[0].indices[0]"),
        ({"version": 1, "labels": [{"name": "x"}], "sources": [{"function": "recv", "label": "x", "indices": "1"}]}, "$.sources[0].indices"),
        ({"version": 1, "labels": [{"name": "x"}], "sources": [{"function": "", "label": "x"}]}, "$.sources[0].function"),
        ({"version": 1, "propagators": [{"function": "strcpy"}]}, "$.propagators[0]"),
        ({"version": 1, "propagators": [{"function": "strcpy", "return": "yes"}]}, "$.propagators[0].return"),
        ({"version": 1, "sinks": [{"function": "system", "severity": "urgent"}]}, "$.sinks[0]"),
        ({"version": 1, "sinks": [{"function": "system", "params": [0, 1.5]}]}, ""),
        ({"version": 1, "sinks": [{"function": "system", "labels": [5]}]}, "$.sinks[0].labels[0]"),
        ({"version": 1, "sinks": [{"function": "system", "name": 5}]}, "$.sinks[0].name"),
        ({"version": 1, "sinks": [{"function": "system", "comment": "a\x00b"}]}, "$.sinks[0].comment"),
        ({"version": 1, "sinks": [{"function": "system|"}]}, "$.sinks[0]"),
    ],
)
def test_parse_errors_name_the_location(document, path):
    with pytest.raises(ParseError) as info:
        parse_rules(json.dumps(document))
    assert info.value.path == path or info.value.path.startswith(path), (info.value.path, str(info.value))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        '{"version": 1, "version": 1}',
        '{"version": 1.0}',
        '{"version": NaN}',
        '{"version": 1, "labels": [' * 40 + "]" * 40 + "}",
        "\ufeff",
        "[1, 2",
    ],
)
def test_parse_rejects_malformed_json(text):
    with pytest.raises(ParseError):
        parse_rules(text)


def test_parse_rejects_oversized_and_foreign_encodings():
    with pytest.raises(ParseError):
        parse_rules(" " * (MAX_RULES_BYTES + 1))
    with pytest.raises(ParseError):
        parse_rules('{"version": 1}'.encode("utf-16"))
    with pytest.raises(ParseError):
        parse_rules(b'{"version": 1, "comment": "\xff"}')
    with pytest.raises(ParseError):
        parse_rules(None)


def test_parse_rules_fuzz():
    """Mutated rule documents only ever raise ParseError."""
    rng = random.Random(42)
    seeds = [json.dumps(FULL_DOCUMENT).encode("utf-8"), DEFAULT_RULES_TEXT.encode("utf-8")[:4000], dump_rules(RuleSet()).encode()]
    fragments = [b"{", b"}", b"[", b"]", b'"', b",", b":", b"null", b"1e9", b"-0", b"true", b"\\u0000", b"\xff", b"\x00", b"99999999999999999999999999"]
    accepted = 0
    for _ in range(2500):
        data = bytearray(rng.choice(seeds))
        for _ in range(rng.randint(1, 4)):
            mode = rng.randrange(4)
            position = rng.randrange(len(data) + 1)
            if mode == 0 and data:
                data[rng.randrange(len(data))] = rng.randrange(256)
            elif mode == 1:
                data[position:position] = rng.choice(fragments)
            elif mode == 2:
                del data[position : position + rng.randint(1, 30)]
            else:
                data = data[:position]
        try:
            parse_rules(bytes(data))
            accepted += 1
        except ParseError:
            pass
    assert accepted < 2500


def test_parse_rules_fuzz_with_random_structures():
    rng = random.Random(42)

    def junk(depth: int = 0):
        kind = rng.randrange(7 if depth < 3 else 4)
        if kind == 0:
            return rng.choice([None, True, False])
        if kind == 1:
            return rng.choice([0, 1, -1, 2**40, 1023, 1024])
        if kind == 2:
            return rng.choice(["", "recv", "network", "args", "return", "params", "x" * 300, "a\nb", "red", "high"])
        if kind == 3:
            return rng.choice([[], {}, [0, 1]])
        if kind == 4:
            return [junk(depth + 1) for _ in range(rng.randint(0, 3))]
        keys = ["version", "format", "labels", "sources", "propagators", "sinks", "name", "color", "function", "label", "target", "indices", "from", "to", "return", "params", "severity", "comment", "extra"]
        return {rng.choice(keys): junk(depth + 1) for _ in range(rng.randint(0, 4))}

    for _ in range(2000):
        document = junk()
        if isinstance(document, dict) and rng.random() < 0.7:
            document["version"] = 1
        try:
            parse_rules(json.dumps(document))
        except ParseError:
            pass


# ----------------------------------------------------------------- defaults


def test_default_rules_are_consistent():
    rules = default_rules()
    assert rules == parse_rules(DEFAULT_RULES_TEXT)
    assert set(rules.label_names) == {"network", "argv", "environment", "console", "file"}
    assert any(rule.matches("recv") and rule.target == "args" and rule.indices == (1,) for rule in rules.sources)
    assert any(rule.matches("getenv") and rule.target == "return" for rule in rules.sources)
    assert any(rule.matches("main") and rule.target == "params" for rule in rules.sources)
    command = [rule for rule in rules.sinks if rule.matches("system")]
    assert command and command[0].severity == "critical" and command[0].param_indices == (0,)
    assert any(rule.matches("__imp_CreateProcessW") for rule in rules.sinks)
    assert any(rule.matches("strcpy") and rule.to_args == (0,) for rule in rules.propagators)


# ------------------------------------------------------------------- seeding


def _program() -> Program:
    """main(argc, argv): n = recv(fd, buf); strcpy(dst, buf); r = getenv(name); system(dst)."""
    argc, argv = v("argc", 0), v("argv", 0)
    fd, buf, n, dst, name, r, copy = v("fd", 0), v("buf"), v("n"), v("dst"), v("name"), v("r"), v("copy")
    defs = [
        SSADef(argc, Kind.PARAM, index=0),
        SSADef(argv, Kind.PARAM, index=1),
        SSADef(n, Kind.CALL, [fd, buf], callee=0x9000, address=0x401004),
        SSADef(copy, Kind.CALL, [dst, buf], callee=0x9008, address=0x401008),
        SSADef(r, Kind.CALL, [name], callee=0x9010, address=0x40100C),
    ]
    sites = [
        CallSite(F, 0x401004, 0x9000, "__imp_recv", [[fd], [buf]], [n], memory_var(F, 2)),
        CallSite(F, 0x401008, 0x9008, "strcpy", [[dst], [buf]], [copy]),
        CallSite(F, 0x40100C, 0x9010, "getenv", [[name]], [r]),
        CallSite(F, 0x401010, 0x9018, "system", [[dst]]),
        CallSite(F, 0x401014, None, "", [[buf]]),
    ]
    return Program(defs, [FunctionInfo(F, "_main"), FunctionInfo(G, "")], sites)


def test_seed_sources_propagators_and_params():
    program = _program()
    rules = RuleSet(
        labels=(NET, ENV, Label("argv", "magenta")),
        sources=(
            SourceRule("recv", "network", "args", [1]),
            SourceRule("recv", "network", "return"),
            SourceRule("getenv", "environment"),
            SourceRule("main", "argv", "params", [1]),
            SourceRule("helper", "argv", "params"),
        ),
        propagators=(PropagatorRule("strcpy", [1], [0], True), PropagatorRule("strcpy", [], [1])),
    )
    seeds = seed(program, rules)
    initial = dict(seeds.initial_labels)
    assert initial == {
        v("argv", 0): LabelSet([Label("argv", "magenta")]),
        v("buf"): LabelSet([NET]),
        v("n"): LabelSet([NET]),
        v("r"): LabelSet([ENV]),
        memory_var(F, 2): LabelSet([NET]),
    }
    assert list(seeds.initial_labels) == sorted(seeds.initial_labels)
    assert seeds.flows == tuple(sorted({Flow(v("buf"), v("dst")), Flow(v("buf"), v("copy")), Flow(v("dst"), v("buf"))}))
    assert not seeds.flows_truncated and seeds.unknown_manual_labels == () and seeds.unmatched_manual_addresses == ()


def test_seed_flow_limit():
    program = _program()
    rules = RuleSet(labels=(NET,), propagators=(PropagatorRule("strcpy", [], [0, 1], True),))
    seeds = seed(program, rules, max_flows=1)
    assert len(seeds.flows) == 1 and seeds.flows_truncated
    assert len(seed(program, rules).flows) == 4


def test_seed_manual_sources():
    program = _program()
    rules = RuleSet(labels=(NET, ENV))
    manual = [ManualSource(0x401008, "environment"), ManualSource(0x401008, "unknown"), ManualSource(0x999, "network")]
    seeds = seed(program, rules, manual)
    assert dict(seeds.initial_labels) == {v("copy"): LabelSet([ENV])}
    assert seeds.unknown_manual_labels == ("unknown",)
    assert seeds.unmatched_manual_addresses == (0x999,)


def test_seed_validation():
    program = _program()
    with pytest.raises(ModelError):
        seed("program", RuleSet())  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        seed(program, "rules")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        seed(program, RuleSet(), ["0x1"])
    with pytest.raises(ModelError):
        seed(program, RuleSet(), max_flows=-1)
    assert dict(seed(program, RuleSet()).initial_labels) == {}


# ------------------------------------------------------------ manual sources


def test_manual_sources_round_trip():
    sources = [ManualSource(0x401000, "network"), ManualSource(0x400000, "file"), ManualSource(0x401000, "network")]
    text = dump_manual_sources(sources)
    assert parse_manual_sources(text) == (ManualSource(0x400000, "file"), ManualSource(0x401000, "network"))
    assert dump_manual_sources(parse_manual_sources(text)) == text
    assert parse_manual_sources(dump_manual_sources([])) == ()
    with pytest.raises(ModelError):
        dump_manual_sources(["0x1"])


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"format": "dataflow-labels-manual-sources", "version": 1},
        {"format": "other", "version": 1, "sources": []},
        {"format": "dataflow-labels-manual-sources", "version": 2, "sources": []},
        {"format": "dataflow-labels-manual-sources", "version": 1, "sources": {}},
        {"format": "dataflow-labels-manual-sources", "version": 1, "sources": [{"address": 4096, "label": "x"}]},
        {"format": "dataflow-labels-manual-sources", "version": 1, "sources": [{"address": "0x1000"}]},
        {"format": "dataflow-labels-manual-sources", "version": 1, "sources": [{"address": "0x1000", "label": "a|b"}]},
        {"format": "dataflow-labels-manual-sources", "version": 1, "sources": [{"address": "0x1000", "label": "x", "x": 1}]},
    ],
)
def test_manual_sources_errors(document):
    with pytest.raises(ParseError):
        parse_manual_sources(json.dumps(document))


def test_manual_sources_fuzz():
    rng = random.Random(42)
    base = dump_manual_sources([ManualSource(0x401000 + i, "network") for i in range(5)]).encode()
    for _ in range(2000):
        data = bytearray(base)
        for _ in range(rng.randint(1, 3)):
            position = rng.randrange(len(data))
            if rng.random() < 0.5:
                data[position] = rng.randrange(256)
            else:
                del data[position : position + rng.randint(1, 8)]
        try:
            result = parse_manual_sources(bytes(data))
            assert all(isinstance(item, ManualSource) for item in result)
        except ParseError:
            pass


def test_seed_merges_repeated_matches():
    """Two rules labeling one variable, repeated callee names and duplicate flows."""
    buf, other, dst = v("buf"), v("other"), v("dst")
    sites = [
        CallSite(F, 0x401004, None, "recv", [[v("fd", 0)], [buf]]),
        CallSite(F, 0x401008, None, "recv", [[v("fd", 0)], [other]]),
        CallSite(F, 0x40100C, None, "strcpy", [[dst], [buf]]),
    ]
    rules = RuleSet(
        labels=(NET, ENV),
        sources=(SourceRule("recv", "network", "args", [1]), SourceRule("recv", "environment", "args", [1])),
        propagators=(PropagatorRule("strcpy", [1], [0]), PropagatorRule("str*", [1], [0])),
    )
    seeds = seed(Program(call_sites=sites), rules)
    assert seeds.initial_labels[buf] == {NET, ENV} and seeds.initial_labels[other] == {NET, ENV}
    assert seeds.flows == (Flow(buf, dst),)


def test_rules_to_dict_validates():
    with pytest.raises(ModelError):
        rules_to_dict("rules")  # type: ignore[arg-type]
