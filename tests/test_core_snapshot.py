"""The stored snapshot: validation, round trips and malformed input."""

from __future__ import annotations

import json
import random

import pytest

from dataflow_labels.core import snapshot as snapshot_module
from dataflow_labels.core.errors import ModelError, NewerFormatError, ParseError
from dataflow_labels.core.jsonutil import format_address
from dataflow_labels.core.models import CallSite, Label, LabelSet, SSAVar, memory_var
from dataflow_labels.core.reporter import alert_to_dict, label_to_dict
from dataflow_labels.core.sinks import SinkAlert, SinkRule, Trace, TraceStep, severity_rank
from dataflow_labels.core.snapshot import (
    MAX_ANNOTATION_BYTES,
    MAX_COMMENT_LENGTH,
    Annotation,
    HighlightSpec,
    LabeledVar,
    Snapshot,
    annotation_size,
    decode_snapshot,
    encode_snapshot,
    fit_snapshot,
)

F = 0x401000
NET = Label("network", "red")
ENV = Label("environment", "#123456")
FILE = Label("file", "orange")


def v(name: str, version: int = 1, func: int = F) -> SSAVar:
    return SSAVar(func, name, version)


def sample_snapshot() -> Snapshot:
    alert = SinkAlert(
        CallSite(F, 0x401010, 0x9000, "system", [[v("buf")]]),
        SinkRule("system", [0], "critical", name="command"),
        LabelSet([NET]),
        ((0, LabelSet([NET])),),
    )
    return Snapshot(
        labels=(NET, ENV, FILE),
        variables=(
            LabeledVar(v("buf"), 0x401004, LabelSet([NET])),
            LabeledVar(v("env", 2), None, LabelSet([ENV, NET])),
            LabeledVar(memory_var(F, 3), 0x401008, [FILE]),
        ),
        alerts=(alert,),
        annotations=(
            Annotation(0x401010, F, "old\nDataflow Labels: ...", "old", HighlightSpec("standard", "red"), HighlightSpec()),
            Annotation(0x401004, F, None, "", HighlightSpec("custom", red=1, green=2, blue=3), HighlightSpec("mixed", "blue", "green", 128, alpha=200)),
            Annotation(0x500000, None, "view comment\twith tab\r\n"),
        ),
        stats=(("iterations", 12), ("complete", True), ("rules", "built-in rules"), ("reason", "")),
        variables_truncated=True,
    )


# ---------------------------------------------------------------- HighlightSpec


def test_highlight_spec():
    assert HighlightSpec().is_none and not HighlightSpec("standard", "red").is_none
    assert not HighlightSpec("custom").is_none
    spec = HighlightSpec("mixed", "blue", "green", 7, 1, 2, 3, 4)
    assert HighlightSpec.from_dict(spec.to_dict(), "$") == spec
    for kwargs in (
        {"style": "fancy"},
        {"color": "purple"},
        {"mix_color": "#ff0000"},
        {"mix": 256},
        {"red": -1},
        {"alpha": True},
        {"style": None},
    ):
        with pytest.raises(ModelError):
            HighlightSpec(**kwargs)
    with pytest.raises(ParseError):
        HighlightSpec.from_dict({"style": "standard"}, "$")
    with pytest.raises(ParseError):
        HighlightSpec.from_dict({**HighlightSpec().to_dict(), "color": "purple"}, "$.h")


# ------------------------------------------------------------------ Annotation


def test_annotation_validation():
    assert Annotation(1, None, "c").previous_comment == ""
    assert Annotation(1, 2, None, "", HighlightSpec(), HighlightSpec()).function == 2
    for kwargs in (
        {"address": -1, "comment": "c"},
        {"address": 1},
        {"address": 1, "highlight": HighlightSpec(), "previous_highlight": HighlightSpec()},
        {"address": 1, "function": 2, "highlight": HighlightSpec()},
        {"address": 1, "function": 2, "comment": "c", "previous_highlight": HighlightSpec()},
        {"address": 1, "function": 2, "highlight": "red", "previous_highlight": HighlightSpec()},
        {"address": 1, "comment": "x" * (MAX_COMMENT_LENGTH + 1)},
        {"address": 1, "comment": "bad\x00"},
        {"address": 1, "comment": 5},
        {"address": 1, "comment": "c", "previous_comment": None},
        {"address": 1, "function": "f", "comment": "c"},
    ):
        with pytest.raises(ModelError):
            Annotation(**kwargs)


# ------------------------------------------------------------------- LabeledVar


def test_labeled_var_validation():
    assert LabeledVar(v("a"), None, [NET]).labels == {NET}
    for args in (("a", None, [NET]), (v("a"), -1, [NET]), (v("a"), None, []), (v("a"), None, "network")):
        with pytest.raises(ModelError):
            LabeledVar(*args)


# --------------------------------------------------------------------- Snapshot


def test_snapshot_helpers():
    snap = sample_snapshot()
    assert snap.stat("iterations") == 12 and snap.stat("missing", "x") == "x"
    assert snap.stats == (("complete", True), ("iterations", 12), ("reason", ""), ("rules", "built-in rules"))
    assert [item.var for item in snap.variables_at(0x401004)] == [v("buf")]
    assert snap.variables_at(0x999) == ()
    assert len(snap.alerts_at(0x401010)) == 1 and snap.alerts_at(0x401004) == ()
    assert snap.label_counts() == [(NET, 2), (ENV, 1), (FILE, 1)]
    assert Snapshot(stats={"a": 1}).stats == (("a", 1),)
    assert Snapshot() == Snapshot()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"labels": (NET, Label("network", "blue"))},
        {"labels": ("network",)},
        {"labels": (NET,), "variables": (LabeledVar(v("a"), None, [ENV]),)},
        {"labels": (NET,), "variables": (LabeledVar(v("a"), None, [NET]), LabeledVar(v("a"), 1, [NET]))},
        {"variables": ("a",)},
        {"alerts": ("alert",)},
        {"annotations": ("annotation",)},
        {"stats": (("Bad Key", 1),)},
        {"stats": (("a", 1), ("a", 2))},
        {"stats": (("a", 1.5),)},
        {"stats": (("a", -1),)},
        {"stats": (("a", "x\ny"),)},
        {"stats": (("a",),)},
        {"stats": "stats"},
        {"stats": tuple((f"k{i}", i) for i in range(65))},
        {"variables_truncated": 1},
        {"labels": "labels"},
    ],
)
def test_snapshot_validation(kwargs):
    with pytest.raises(ModelError):
        Snapshot(**kwargs)


# --------------------------------------------------------------------- encoding


def test_round_trip():
    snap = sample_snapshot()
    text = encode_snapshot(snap)
    assert text.isascii() and "\n" not in text
    assert decode_snapshot(text) == snap
    assert decode_snapshot(text.encode("utf-8")) == snap
    assert encode_snapshot(decode_snapshot(text)) == text
    document = json.loads(text)
    assert document["variables"][0] == ["0x401000", "buf", 1, "0x401004", [0]]
    assert document["variables"][1] == ["0x401000", "env", 2, None, [0, 1]]
    assert decode_snapshot(encode_snapshot(Snapshot())) == Snapshot()
    with pytest.raises(ModelError):
        encode_snapshot("snapshot")  # type: ignore[arg-type]


def _random_snapshot(rng: random.Random) -> Snapshot:
    labels = tuple(rng.sample([NET, ENV, FILE, Label("argv", "magenta")], rng.randint(1, 4)))
    variables = []
    used = set()
    for _ in range(rng.randint(0, 6)):
        var = SSAVar(rng.choice([0, F, 2**64 - 1]), rng.choice(["a", "b", "<mem>", "ä"]), rng.randrange(4))
        if var in used:
            continue
        used.add(var)
        variables.append(LabeledVar(var, rng.choice([None, 0, 0x401000, 2**64 - 1]), LabelSet(rng.sample(labels, rng.randint(1, len(labels))))))
    colors = ["none", "red", "blue", "black"]
    annotations = []
    for _ in range(rng.randint(0, 4)):
        highlight = None
        previous = None
        if rng.random() < 0.6:
            highlight = HighlightSpec(rng.choice(["standard", "mixed", "custom"]), rng.choice(colors), rng.choice(colors), rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(256))
            previous = HighlightSpec(rng.choice(["standard", "custom"]), rng.choice(colors))
        comment = rng.choice([None, "", "c", "multi\nline\tcomment\r"]) if highlight else rng.choice(["c", "d\ne"])
        annotations.append(Annotation(rng.randrange(2**64), rng.choice([F, 0]) if highlight else rng.choice([None, F]), comment, rng.choice(["", "old"]), highlight, previous))
    stats = tuple((f"s{i}", rng.choice([0, 2**63 - 1, True, False, "", "text"])) for i in range(rng.randint(0, 5)))
    alert = SinkAlert(CallSite(F, 1, None, "x", [[v("a")]]), SinkRule("x"), LabelSet([NET]))
    return Snapshot(labels, tuple(variables), (alert,) * rng.randint(0, 2), tuple(annotations), stats, rng.random() < 0.5)


def test_random_round_trips():
    rng = random.Random(42)
    for _ in range(300):
        snap = _random_snapshot(rng)
        text = encode_snapshot(snap)
        assert decode_snapshot(text) == snap
        assert encode_snapshot(decode_snapshot(text)) == text


def _document() -> dict:
    return json.loads(encode_snapshot(sample_snapshot()))


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda d: d.update(format="x"), "$.format"),
        (lambda d: d.update(version=0), "$.version"),
        (lambda d: d.pop("stats"), "$"),
        (lambda d: d.update(more=1), "$"),
        (lambda d: d["labels"].append({"name": "network", "color": "red"}), "$"),
        (lambda d: d["labels"].append({"name": "x"}), "$.labels[3]"),
        (lambda d: d["variables"].append(["0x1", "a", 1, None]), "$.variables[3]"),
        (lambda d: d["variables"].append(["1", "a", 1, None, [0]]), "$.variables[3][0]"),
        (lambda d: d["variables"].append(["0x1", "", 1, None, [0]]), "$.variables[3][1]"),
        (lambda d: d["variables"].append(["0x1", "a", -1, None, [0]]), "$.variables[3][2]"),
        (lambda d: d["variables"].append(["0x1", "a", 1, 5, [0]]), "$.variables[3][3]"),
        (lambda d: d["variables"].append(["0x1", "a", 1, None, []]), "$.variables[3][4]"),
        (lambda d: d["variables"].append(["0x1", "a", 1, None, [3]]), "$.variables[3][4][0]"),
        (lambda d: d["variables"].append(["0x1", "a", 1, None, ["0"]]), "$.variables[3][4][0]"),
        (lambda d: d["variables"].append(d["variables"][0]), "$"),
        (lambda d: d.update(variables_truncated="yes"), "$.variables_truncated"),
        (lambda d: d["alerts"].append({}), "$.alerts[1]"),
        (lambda d: d["annotations"].append({}), "$.annotations[3]"),
        (lambda d: d["annotations"][0].update(address="0x"), "$.annotations[0].address"),
        (lambda d: d["annotations"][0].update(function=1), "$.annotations[0].function"),
        (lambda d: d["annotations"][0].update(comment=5), "$.annotations[0].comment"),
        (lambda d: d["annotations"][0].update(previous_comment=None), "$.annotations[0].previous_comment"),
        (lambda d: d["annotations"][0].update(highlight={"style": "standard"}), "$.annotations[0].highlight"),
        (lambda d: d["annotations"][0].update(previous_highlight=None), "$.annotations[0]"),
        (lambda d: d["annotations"][2].update(comment=None), "$.annotations[2]"),
        (lambda d: d["stats"].update({"Bad": 1}), "$.stats.Bad"),
        (lambda d: d["stats"].update(nested={}), "$.stats.nested"),
        (lambda d: d["stats"].update(neg=-5), "$.stats.neg"),
        (lambda d: d["stats"].update(text="a\nb"), "$.stats.text"),
        (lambda d: d.update(stats={f"k{i}": i for i in range(65)}), "$.stats"),
        (lambda d: d.update(stats=[]), "$.stats"),
    ],
)
def test_decode_errors_name_the_location(mutate, path):
    document = _document()
    mutate(document)
    with pytest.raises(ParseError) as info:
        decode_snapshot(json.dumps(document))
    assert info.value.path == path, (info.value.path, str(info.value))


def test_decode_rejects_bad_documents(monkeypatch):
    for data in (None, 5, "", "[]", "{", b"\xff\xfe{}", '{"format": 1.5}'):
        with pytest.raises(ParseError):
            decode_snapshot(data)
    monkeypatch.setattr(snapshot_module, "MAX_SNAPSHOT_BYTES", 64)
    with pytest.raises(ParseError):
        decode_snapshot(encode_snapshot(sample_snapshot()))


def test_decode_fuzz():
    """Mutated snapshots only ever raise ParseError."""
    rng = random.Random(42)
    base = encode_snapshot(sample_snapshot()).encode()
    fragments = [b"{", b"}", b"[", b"]", b'"', b",", b"null", b"0", b"-1", b'"0x1"', b"true", b"[0]", b"\x80"]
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
            decoded = decode_snapshot(bytes(data))
            assert isinstance(decoded, Snapshot)
        except ParseError:
            pass


def test_snapshot_limits_and_defensive_paths(monkeypatch):
    with pytest.raises(ModelError):
        Snapshot(labels=tuple(Label(f"l{i}") for i in range(257)))
    document = json.loads(encode_snapshot(Snapshot()))
    document["variables"] = [["0x1", "a", 1, None, [0]]]
    with pytest.raises(ParseError) as info:
        decode_snapshot(json.dumps(document))
    assert info.value.path == "$.variables[0][4][0]"

    def broken(*args, **kwargs):
        raise ModelError("boom")

    text = encode_snapshot(sample_snapshot())
    monkeypatch.setattr(snapshot_module, "LabeledVar", broken)
    with pytest.raises(ParseError) as info:
        decode_snapshot(text)
    assert info.value.path == "$.variables[0]"


# ------------------------------------------------------- fitting and encoding


def _old_encode(snap: Snapshot) -> str:
    """The encoder of 1.0.0 (one json.dumps of the whole document): the oracle for the fragment encoding."""
    position = {label: index for index, label in enumerate(snap.labels)}
    document = {
        "format": snapshot_module.SNAPSHOT_FORMAT,
        "version": snapshot_module.FORMAT_VERSION,
        "labels": [label_to_dict(label) for label in snap.labels],
        "variables": [
            [
                format_address(item.var.func),
                item.var.name,
                item.var.version,
                None if item.address is None else format_address(item.address),
                sorted(position[label] for label in item.labels),
            ]
            for item in snap.variables
        ],
        "variables_truncated": snap.variables_truncated,
        "alerts": [alert_to_dict(alert) for alert in snap.alerts],
        "annotations": [snapshot_module._annotation_to_dict(item) for item in snap.annotations],
        "stats": dict(snap.stats),
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _old_replace(snap: Snapshot, alerts, variables, truncated, reduced) -> Snapshot:
    stats = dict(snap.stats)
    if reduced:
        stats["snapshot_reduced"] = ", ".join(reduced)
    return Snapshot(snap.labels, tuple(variables), tuple(alerts), snap.annotations, tuple(stats.items()), truncated)


def _old_fit(snap: Snapshot, max_bytes: int) -> tuple[Snapshot, str]:
    """fit_snapshot of 1.0.0 (re-encoding the whole document per step): the oracle for its decisions."""
    text = _old_encode(snap)
    if len(text) <= max_bytes:
        return snap, text
    alerts = list(snap.alerts)
    variables = list(snap.variables)
    reduced: list[str] = []
    keep = len(alerts)
    while len(text) > max_bytes and any(alert.traces for alert in alerts):
        keep //= 2
        alerts = [
            alert if index < keep else SinkAlert(alert.site, alert.rule, alert.labels_at_site, alert.param_labels)
            for index, alert in enumerate(snap.alerts)
        ]
        if "traces" not in reduced:
            reduced.append("traces")
        text = _old_encode(_old_replace(snap, alerts, variables, snap.variables_truncated, reduced))
    truncated = snap.variables_truncated
    while len(text) > max_bytes and variables:
        variables = variables[: len(variables) // 2]
        truncated = True
        if "variables" not in reduced:
            reduced.append("variables")
        text = _old_encode(_old_replace(snap, alerts, variables, truncated, reduced))
    if len(text) > max_bytes:
        ranked = sorted(range(len(alerts)), key=lambda index: (-severity_rank(alerts[index].rule.severity), index))
        keep = len(ranked)
        while len(text) > max_bytes and keep:
            keep //= 2
            chosen = sorted(ranked[:keep])
            if "alerts" not in reduced:
                reduced.append("alerts")
            text = _old_encode(_old_replace(snap, [alerts[index] for index in chosen], variables, truncated, reduced))
        alerts = [alerts[index] for index in sorted(ranked[:keep])]
    result = _old_replace(snap, alerts, variables, truncated, reduced)
    return result, _old_encode(result)


def _traced_alert(rng: random.Random, address: int) -> SinkAlert:
    steps = tuple(TraceStep(F, rng.choice([None, address]), "step " * rng.randint(1, 4)) for _ in range(rng.randint(1, 3)))
    site = CallSite(F, address, 0x9000, "system", [[v("a")]])
    rule = SinkRule("system", [0], rng.choice(["info", "low", "medium", "high", "critical"]))
    traces = (Trace("network", steps),) if rng.random() < 0.6 else ()
    return SinkAlert(site, rule, LabelSet([NET]), ((0, LabelSet([NET])),), traces)


def test_the_fragment_encoding_is_byte_identical_to_one_document_dump():
    rng = random.Random(7)
    assert encode_snapshot(sample_snapshot()) == _old_encode(sample_snapshot())
    for _ in range(300):
        snap = _random_snapshot(rng)
        assert encode_snapshot(snap) == _old_encode(snap)


def test_fit_snapshot_makes_the_same_reductions_as_before():
    """Sizes come from fragment lengths, but every decision and every byte match re-encoding at each step."""
    rng = random.Random(11)
    checked = 0
    for _ in range(200):
        base = _random_snapshot(rng)
        labels = base.labels if NET in base.labels else base.labels + (NET,)
        alerts = tuple(_traced_alert(rng, 0x1000 + i) for i in range(rng.randint(0, 10)))
        snap = Snapshot(labels, base.variables, alerts, base.annotations, base.stats, base.variables_truncated)
        full = len(_old_encode(snap))
        for max_bytes in sorted({full, full - 1, full // 2, full // 3, full // 5, 400}):
            expected = _old_fit(snap, max_bytes)
            if len(expected[1]) > max_bytes:
                # 1.0.0 returned text that could not be read back; that is an error now.
                with pytest.raises(ModelError):
                    fit_snapshot(snap, max_bytes)
                continue
            assert fit_snapshot(snap, max_bytes) == expected
            checked += 1
    assert checked > 500


def test_annotation_size_is_what_an_annotation_adds_to_the_encoding():
    snap = sample_snapshot()
    without = Snapshot(snap.labels, snap.variables, snap.alerts, (), snap.stats, snap.variables_truncated)
    total = sum(annotation_size(item) for item in snap.annotations)
    assert len(encode_snapshot(snap)) - len(encode_snapshot(without)) == total - 1  # n items, n - 1 commas
    with pytest.raises(ModelError):
        annotation_size("annotation")  # type: ignore[arg-type]
    assert MAX_ANNOTATION_BYTES == snapshot_module.MAX_SNAPSHOT_BYTES // 2
    with pytest.raises(ModelError):
        fit_snapshot("snapshot")  # type: ignore[arg-type]


def _annotated(count: int, comment: str = "Dataflow Labels: x") -> Snapshot:
    annotations = tuple(
        Annotation(0x401000 + i, F, comment, "", HighlightSpec("standard", "red"), HighlightSpec()) for i in range(count)
    )
    variables = tuple(LabeledVar(v(f"x{i}"), None, LabelSet([NET])) for i in range(50))
    alert = SinkAlert(CallSite(F, 0x10, 0x9000, "system", [[v("a")]]), SinkRule("system"), LabelSet([NET]))
    return Snapshot(labels=(NET,), variables=variables, alerts=(alert,) * 3, annotations=annotations)


def test_fit_snapshot_never_returns_text_that_cannot_be_read_back():
    snap = _annotated(200)
    annotations = sum(annotation_size(item) for item in snap.annotations)
    with pytest.raises(ModelError, match="annotations alone"):
        fit_snapshot(snap, max_bytes=annotations // 2)
    # Variables (and if need be alerts) are dropped to make room; the annotations are always kept.
    bare = Snapshot(labels=snap.labels, alerts=snap.alerts, annotations=snap.annotations, variables_truncated=True)
    limit = len(encode_snapshot(bare)) + 200
    reduced, text = fit_snapshot(snap, max_bytes=limit)
    assert len(text) <= limit and reduced.annotations == snap.annotations
    assert reduced.stat("snapshot_reduced") == "variables" and 0 < len(reduced.variables) < 50
    assert decode_snapshot(text) == reduced
    tight = len(encode_snapshot(Snapshot(labels=snap.labels, annotations=snap.annotations, variables_truncated=True))) + 60
    reduced, text = fit_snapshot(snap, max_bytes=tight)
    assert len(text) <= tight and reduced.annotations == snap.annotations and reduced.alerts == ()
    assert reduced.stat("snapshot_reduced") == "variables, alerts" and decode_snapshot(text) == reduced


def test_fit_snapshot_postcondition_on_random_sizes():
    rng = random.Random(5)
    for _ in range(150):
        snap = _annotated(rng.randint(0, 40), "c" * rng.randint(1, 300))
        annotations = sum(annotation_size(item) for item in snap.annotations)
        max_bytes = rng.randint(2_000, 30_000)  # far above the labels, statistics and framing (about 300 bytes)
        try:
            reduced, text = fit_snapshot(snap, max_bytes)
        except ModelError:
            assert annotations > max_bytes // 2  # only when the annotations take more than their share
            continue
        assert len(text) <= max_bytes and decode_snapshot(text) == reduced
        assert reduced.annotations == snap.annotations


def test_results_of_a_newer_format_are_recognized():
    document = _document()
    document["version"] = 2
    document["added_in_version_2"] = []
    with pytest.raises(NewerFormatError) as info:
        decode_snapshot(json.dumps(document))
    assert info.value.path == "$.version" and isinstance(info.value, ParseError)
    for version in (0, True, "2"):
        document = _document()
        document["version"] = version
        with pytest.raises(ParseError) as info:
            decode_snapshot(json.dumps(document))
        assert not isinstance(info.value, NewerFormatError)
    other = _document()
    other.update(format="something else", version=2)
    with pytest.raises(ParseError) as info:
        decode_snapshot(json.dumps(other))
    assert not isinstance(info.value, NewerFormatError)
