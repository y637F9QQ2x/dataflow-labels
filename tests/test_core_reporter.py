"""Markdown and JSON reports of alerts."""

from __future__ import annotations

import json
import random
import re

import pytest

from dataflow_labels.core import reporter
from dataflow_labels.core.errors import ModelError, ParseError
from dataflow_labels.core.models import CallSite, Label, LabelSet, SSAVar, memory_var
from dataflow_labels.core.reporter import (
    escape_markdown,
    from_json,
    label_from_dict,
    labels_from_list,
    render_location,
    to_json,
    to_markdown,
)
from dataflow_labels.core.sinks import SinkAlert, SinkRule

F = 0x401000
NET = Label("network", "red")
ENV = Label("environment", "#c0ffee")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def make_alert(name: str = "system", address: int = 0x401010, severity: str = "critical", rule_name: str = "command execution") -> SinkAlert:
    call = CallSite(F, address, 0x9000, name, [[v("buf")], [v("n"), v("m", 2)]], [v("ret")], memory_var(F, 3))
    rule = SinkRule(name, [0, 1], severity, name=rule_name)
    return SinkAlert(call, rule, LabelSet([NET, ENV]), ((0, LabelSet([NET])), (1, LabelSet([ENV, NET]))))


# ------------------------------------------------------------------ escaping


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain text", "plain text"),
        ("a|b", "a\\|b"),
        ("`code`", "\\`code\\`"),
        ("*bold* _it_", "\\*bold\\* \\_it\\_"),
        ("[link](http://x)", "\\[link\\](http\\://x)"),
        ("{braces} (parens)", "{braces} (parens)"),
        ("<script>", "\\<script\\>"),
        ("# head", "# head"),
        ("a\nb\tc\x00d", "a b c d"),
        ("a b", "a b"),
        ("&amp; & !", "&amp;amp; &amp; \\!"),
        ("back\\slash", "back\\\\slash"),
        (12, "12"),
    ],
)
def test_escape_markdown(text, expected):
    assert escape_markdown(text) == expected


def test_escape_markdown_truncates():
    assert escape_markdown("x" * 300) == "x" * 197 + "..."
    assert escape_markdown("abcdef", limit=5) == "ab..."
    assert escape_markdown("abc", limit=3) == "abc"


def test_escape_markdown_breaks_autolinks():
    """Bare URLs, www. hosts and e-mail addresses in symbol names must not become clickable links."""
    url = escape_markdown("https://evil.example/x")
    assert re.search(r"(?<!\\)://", url) is None and url == "https\\://evil.example/x"
    assert escape_markdown("www.a.b") == "www\\.a.b" and escape_markdown("WWW.A.B") == "WWW\\.A.B"
    assert escape_markdown("a@b.c") == "a\\@b.c"
    assert escape_markdown("std::string") == "std\\:\\:string"
    assert escape_markdown("www\\.x") == "www\\\\.x"  # an escaped backslash stays escaped
    for hostile in ("ftp://h/p", "mailto:x@y.z", "xmpp:a@b.c", "see www.example.com/a"):
        escaped = escape_markdown(hostile)
        assert re.search(r"(?<!\\)[:@]", escaped) is None and re.search(r"(?i)www\.", escaped) is None, escaped
    line_separators = "a" + chr(0x2028) + "b" + chr(0x2029) + "c"
    assert escape_markdown(line_separators) == "a b c"


# ------------------------------------------------------------------ Markdown


def test_markdown_golden_report():
    alert = SinkAlert(
        CallSite(F, 0x401010, 0x9000, "system", [[v("buf")]]),
        SinkRule("system", [0], "critical", name="command execution"),
        LabelSet([NET]),
        ((0, LabelSet([NET])),),
    )
    report = to_markdown([alert], names={F: "main"}, summary=[("Rules", "built-in rules")], label_counts=[(NET, 3), (ENV, 0)])
    assert report == (
        "# Dataflow Labels\n"
        "\n"
        "- **Rules:** built-in rules\n"
        "\n"
        "## Alerts\n"
        "\n"
        "1 alert: 1 critical.\n"
        "\n"
        "| # | Severity | Sink | Call site | Caller | Labeled arguments |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 1 | critical | system (command execution) | 0x401010 | main (0x401000) | arg 0: network |\n"
        "\n"
        "## Labels\n"
        "\n"
        "| Label | Color | Labeled variables |\n"
        "| --- | --- | --- |\n"
        "| network | red | 3 |\n"
        "| environment | #c0ffee | 0 |\n"
    )


def test_markdown_without_alerts_and_counts():
    assert to_markdown([]) == "# Dataflow Labels\n\n## Alerts\n\nNo sink received labeled data.\n"
    report = to_markdown([make_alert(), make_alert("printf", 0x401020, "high", ""), make_alert("popen", 0x401030)], title="T")
    assert report.startswith("# T\n")
    assert "3 alerts: 2 critical, 1 high." in report
    # Most severe first: both critical alerts (by address), then the high one.
    assert "| 1 | critical | system (command execution) | 0x401010 |" in report
    assert "| 2 | critical | popen (command execution) | 0x401030 |" in report
    assert "| 3 | high | printf | 0x401020 | 0x401000 | arg 0: network; arg 1: environment, network |" in report


def test_markdown_rows_cannot_be_broken_by_hostile_names():
    hostile = make_alert(name="ev*il|`x`<b>[a](b) # h", rule_name="r|n")
    alert = SinkAlert(
        CallSite(F, 0x401010, None, "", [[v("a")]]),
        SinkRule("*"),
        LabelSet([NET]),
    )
    report = to_markdown([hostile, alert], names={F: "<img src=x>|"}, summary=[("k\nk", "line1\nline2|")])
    rows = [line for line in report.splitlines() if line.startswith("| 1 ") or line.startswith("| 2 ")]
    assert len(rows) == 2
    for row in rows:
        assert len(re.split(r"(?<!\\)\|", row)) == 8
        assert re.search(r"(?<!\\)[<>`*_\[\]]", row) is None
    assert "(indirect)" in rows[1] and rows[1].endswith("| network |")
    assert "- **k k:** line1 line2\\|" in report.splitlines()


def test_markdown_validates_input():
    with pytest.raises(ModelError):
        to_markdown("alerts")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        to_markdown([object()])  # type: ignore[list-item]
    with pytest.raises(ModelError):
        to_markdown([], label_counts=[("network", 1)])  # type: ignore[list-item]


def test_render_location():
    report = render_location(0x401010, [(v("buf"), LabelSet([NET, ENV]))], [make_alert()], names={F: "main"})
    assert report.startswith("# Dataflow Labels at 0x401010\n")
    assert "| main (0x401000) | buf#1 | environment, network |" in report
    assert "## Alerts" in report and "system (command execution)" in report
    empty = render_location(0x10, [], [])
    assert "No labeled variable is defined or used at this address in the last run." in empty and "## Alerts" not in empty


# ---------------------------------------------------------------------- JSON


def test_json_round_trip_of_a_known_alert():
    alerts = [make_alert(), make_alert("printf", 0x401020, "high", "")]
    text = to_json(alerts)
    document = json.loads(text)
    assert document["format"] == "dataflow-labels-alerts" and document["version"] == 1
    first = document["alerts"][0]
    assert first["site"] == {
        "function": "0x401000",
        "address": "0x401010",
        "callee": "0x9000",
        "callee_name": "system",
        "args": [[["buf", 1]], [["n", 1], ["m", 2]]],
        "outputs": [["ret", 1]],
        "memory_out": ["<mem>", 3],
    }
    assert first["rule"] == {"function": "system", "params": [0, 1], "severity": "critical", "labels": [], "name": "command execution"}
    assert first["labels"] == [{"name": "environment", "color": "#c0ffee"}, {"name": "network", "color": "red"}]
    assert first["params"][1] == {"index": 1, "labels": [{"name": "environment", "color": "#c0ffee"}, {"name": "network", "color": "red"}]}
    assert from_json(text) == alerts
    assert from_json(text.encode("utf-8")) == alerts
    assert to_json(from_json(text)) == text
    assert from_json(to_json([])) == []


def _random_alert(rng: random.Random) -> SinkAlert:
    func = rng.choice([0, F, 2**64 - 1])
    names = ["a", "rax_1", "<mem>", "var_10", "ünï"]
    args = [[SSAVar(func, rng.choice(names), rng.randrange(5)) for _ in range(rng.randint(0, 2))] for _ in range(rng.randint(1, 4))]
    labels_pool = [NET, ENV, Label("file", "blue"), Label("x.y:z", "#000000")]
    pairs = []
    for position in sorted(rng.sample(range(len(args)), rng.randint(0, len(args)))):
        pairs.append((position, LabelSet(rng.sample(labels_pool, rng.randint(1, 3)))))
    union = LabelSet().join(*(group for _, group in pairs)) if pairs else LabelSet(rng.sample(labels_pool, rng.randint(0, 2)))
    call = CallSite(
        func,
        rng.randrange(2**64),
        rng.choice([None, 0, 2**64 - 1, 0x1234]),
        rng.choice(["", "system", "__imp_recv@16", "a b", "\u540d\u524d"]),
        args,
        [SSAVar(func, "out", 1)] if rng.random() < 0.5 else [],
        memory_var(func, rng.randrange(9)) if rng.random() < 0.5 else None,
    )
    rule = SinkRule(rng.choice(["system", "a*|b?"]), rng.sample(range(5), rng.randint(0, 2)), rng.choice(["info", "low", "medium", "high", "critical"]), rng.sample(["network", "file"], rng.randint(0, 2)), rng.choice(["", "n"]))
    return SinkAlert(call, rule, union, tuple(pairs))


def test_json_round_trip_of_random_alerts():
    rng = random.Random(42)
    for _ in range(300):
        alerts = [_random_alert(rng) for _ in range(rng.randint(0, 4))]
        text = to_json(alerts)
        assert text.isascii()
        assert from_json(text) == alerts
        assert to_json(from_json(text)) == text


def _document() -> dict:
    return json.loads(to_json([make_alert()]))


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda d: d.update(format="other"), "$.format"),
        (lambda d: d.update(version=2), "$.version"),
        (lambda d: d.pop("alerts"), "$"),
        (lambda d: d.update(extra=1), "$"),
        (lambda d: d["alerts"][0].pop("rule"), "$.alerts[0]"),
        (lambda d: d["alerts"][0]["site"].update(address=4198400), "$.alerts[0].site.address"),
        (lambda d: d["alerts"][0]["site"].update(address="0x" + "f" * 17), "$.alerts[0].site.address"),
        (lambda d: d["alerts"][0]["site"].update(callee=5), "$.alerts[0].site.callee"),
        (lambda d: d["alerts"][0]["site"].update(callee_name="a\nb"), "$.alerts[0].site.callee_name"),
        (lambda d: d["alerts"][0]["site"]["args"][0].append(["x"]), "$.alerts[0].site.args[0][1]"),
        (lambda d: d["alerts"][0]["site"]["args"][0].append(["x", -1]), "$.alerts[0].site.args[0][1][1]"),
        (lambda d: d["alerts"][0]["site"]["args"][0].append(["", 1]), "$.alerts[0].site.args[0][1][0]"),
        (lambda d: d["alerts"][0]["site"].update(outputs={}), "$.alerts[0].site.outputs"),
        (lambda d: d["alerts"][0]["site"].update(memory_out=["m"]), "$.alerts[0].site.memory_out"),
        (lambda d: d["alerts"][0]["rule"].update(severity="urgent"), "$.alerts[0].rule"),
        (lambda d: d["alerts"][0]["rule"].update(params=[-1]), "$.alerts[0].rule.params[0]"),
        (lambda d: d["alerts"][0]["rule"].update(labels=[1]), "$.alerts[0].rule.labels[0]"),
        (lambda d: d["alerts"][0]["labels"][0].update(color="mauve"), "$.alerts[0].labels[0]"),
        (lambda d: d["alerts"][0]["labels"].append({"name": "x"}), "$.alerts[0].labels[2]"),
        (lambda d: d["alerts"][0]["labels"].pop(), "$.alerts[0]"),
        (lambda d: d["alerts"][0]["params"][0].update(index=9), "$.alerts[0]"),
        (lambda d: d["alerts"][0]["params"][0].update(index=-1), "$.alerts[0].params[0].index"),
        (lambda d: d["alerts"][0]["params"].reverse(), "$.alerts[0]"),
        (lambda d: d["alerts"][0]["params"][0].update(labels=[]), "$.alerts[0]"),
        (lambda d: d["alerts"][0].update(params="x"), "$.alerts[0].params"),
        (lambda d: d.update(alerts=[1]), "$.alerts[0]"),
    ],
)
def test_json_errors_name_the_location(mutate, path):
    document = _document()
    mutate(document)
    with pytest.raises(ParseError) as info:
        from_json(json.dumps(document))
    assert info.value.path == path, (info.value.path, str(info.value))


def test_json_limits(monkeypatch):
    monkeypatch.setattr(reporter, "MAX_ALERTS", 1)
    with pytest.raises(ModelError):
        to_json([make_alert(), make_alert()])
    text = json.dumps({"format": "dataflow-labels-alerts", "version": 1, "alerts": [_document()["alerts"][0]] * 2})
    with pytest.raises(ParseError):
        from_json(text)
    with pytest.raises(ModelError):
        to_json("alerts")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        reporter.alert_to_dict("alert")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        from_json(None)


def test_to_json_accepts_only_what_from_json_reads():
    for binary in ({"name": "a\nb"}, {"path": "x" * 4097}, {"sha256": "\x7f"}):
        with pytest.raises(ModelError):
            to_json([make_alert()], binary=binary)
    for rules in ("x" * 4097, "a\x00b"):
        with pytest.raises(ModelError):
            to_json([make_alert()], rules=rules)
    rng = random.Random(3)
    for _ in range(200):
        binary = {key: "".join(rng.choice("ab/\\. é") for _ in range(rng.randrange(0, 20))) for key in rng.sample(["name", "path", "sha256"], rng.randint(0, 3))}
        rules = rng.choice([None, "", "built-in rules", "x" * 4096])
        text = to_json([make_alert()], binary=binary, rules=rules)
        assert from_json(text) == [make_alert()]
        document = json.loads(text)
        assert document.get("binary", {}) == binary and document.get("rules") == rules


def test_label_helpers():
    assert label_from_dict({"name": "network", "color": "RED"}, "$") == NET
    assert labels_from_list([{"name": "network", "color": "red"}] * 2, "$") == LabelSet([NET])
    with pytest.raises(ParseError):
        label_from_dict({"name": "network"}, "$")
    with pytest.raises(ParseError):
        labels_from_list({}, "$")


def test_from_json_fuzz():
    """Mutated alert documents only ever raise ParseError."""
    rng = random.Random(42)
    base = to_json([make_alert(), make_alert("printf", 0x401020, "high", "")]).encode()
    fragments = [b"{", b"}", b"[", b"]", b'"', b",", b"null", b"1.5", b"-1", b'"0x"', b"\\ud800", b"true", b"\xc3"]
    for _ in range(2500):
        data = bytearray(base)
        for _ in range(rng.randint(1, 4)):
            mode = rng.randrange(4)
            position = rng.randrange(len(data) + 1)
            if mode == 0 and data:
                data[rng.randrange(len(data))] = rng.randrange(256)
            elif mode == 1:
                data[position:position] = rng.choice(fragments)
            elif mode == 2:
                del data[position : position + rng.randint(1, 40)]
            else:
                data = data[: max(position, 1)]
        try:
            alerts = from_json(bytes(data))
            assert all(isinstance(alert, SinkAlert) for alert in alerts)
        except ParseError:
            pass
