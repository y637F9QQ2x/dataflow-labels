"""The results of one run, as stored in the analysis database.

A :class:`Snapshot` holds the labeled variables, the alerts, the annotations
(comments and highlights) the plugin added together with what was there
before, and run statistics.  :func:`encode_snapshot` writes it as compact JSON
and :func:`decode_snapshot` reads it back strictly:
``decode_snapshot(encode_snapshot(s)) == s``.

The encoding is built from one JSON fragment per item (label, variable, alert,
annotation), so :func:`fit_snapshot` can size reduced versions arithmetically
and encode each item only once.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .errors import DataflowError, ModelError, NewerFormatError, ParseError
from .jsonutil import (
    child,
    expect_bool,
    expect_int,
    expect_list,
    expect_object,
    expect_optional_address,
    expect_address,
    expect_str,
    format_address,
    load_json,
)
from .models import (
    COLOR_NAMES,
    MAX_NAME_LENGTH,
    MAX_VERSION,
    Label,
    LabelSet,
    SSAVar,
    check_int,
    check_text,
    short_repr,
)
from .reporter import alert_from_dict, alert_to_dict, label_from_dict, label_to_dict
from .sinks import SinkAlert, severity_rank

__all__ = [
    "HIGHLIGHT_STYLES",
    "MAX_ANNOTATION_BYTES",
    "MAX_COMMENT_LENGTH",
    "MAX_SNAPSHOT_ALERTS",
    "MAX_SNAPSHOT_ANNOTATIONS",
    "MAX_SNAPSHOT_BYTES",
    "MAX_SNAPSHOT_VARIABLES",
    "STANDARD_COLORS",
    "Annotation",
    "HighlightSpec",
    "LabeledVar",
    "Snapshot",
    "annotation_size",
    "decode_snapshot",
    "encode_snapshot",
    "fit_snapshot",
]

SNAPSHOT_FORMAT = "dataflow-labels-snapshot"
FORMAT_VERSION = 1
MAX_SNAPSHOT_BYTES = 48 << 20
MAX_ANNOTATION_BYTES = MAX_SNAPSHOT_BYTES // 2
"""The annotations of a run are kept within this many encoded bytes (:func:`annotation_size`).

The rest of a snapshot (labels, statistics) is small, so :func:`fit_snapshot`
can always fit such a snapshot by dropping labeled variables and alerts.
"""
MAX_SNAPSHOT_VARIABLES = 250_000
MAX_SNAPSHOT_ALERTS = 100_000
MAX_SNAPSHOT_ANNOTATIONS = 250_000
MAX_SNAPSHOT_LABELS = 256
MAX_COMMENT_LENGTH = 65_536
MAX_TAG_LENGTH = 4096
MAX_STATS = 64
MAX_STAT_TEXT = 1024

STANDARD_COLORS = ("none",) + COLOR_NAMES
HIGHLIGHT_STYLES = ("standard", "mixed", "custom")
_STAT_KEY = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CONTROL_MULTILINE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


def _check_comment(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ModelError(f"{what} must be a string, not {type(value).__name__}")
    if len(value) > MAX_COMMENT_LENGTH:
        raise ModelError(f"{what} is longer than {MAX_COMMENT_LENGTH} characters")
    if _CONTROL_MULTILINE.search(value):
        raise ModelError(f"{what} contains control characters")
    return value


def _byte(value: Any, what: str) -> int:
    return check_int(value, what, maximum=255)


@dataclass(frozen=True)
class HighlightSpec:
    """A Binary Ninja instruction highlight, described without Binary Ninja types.

    ``standard``: ``color`` is a standard color name (``none`` for no highlight);
    ``mixed``: ``color`` and ``mix_color`` blended by ``mix`` (0-255);
    ``custom``: ``red``/``green``/``blue``.
    """

    style: str = "standard"
    color: str = "none"
    mix_color: str = "none"
    mix: int = 0
    red: int = 0
    green: int = 0
    blue: int = 0
    alpha: int = 255

    def __post_init__(self) -> None:
        if self.style not in HIGHLIGHT_STYLES:
            raise ModelError(f"unknown highlight style {short_repr(self.style)}")
        for name in ("color", "mix_color"):
            value = getattr(self, name)
            if value not in STANDARD_COLORS:
                raise ModelError(f"unknown standard color {short_repr(value)}")
        for name in ("mix", "red", "green", "blue", "alpha"):
            object.__setattr__(self, name, _byte(getattr(self, name), f"highlight {name}"))

    @property
    def is_none(self) -> bool:
        return self.style == "standard" and self.color == "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "style": self.style,
            "color": self.color,
            "mix_color": self.mix_color,
            "mix": self.mix,
            "red": self.red,
            "green": self.green,
            "blue": self.blue,
            "alpha": self.alpha,
        }

    @classmethod
    def from_dict(cls, value: Any, path: str) -> HighlightSpec:
        obj = expect_object(value, path, required=("style", "color", "mix_color", "mix", "red", "green", "blue", "alpha"))
        fields = {}
        for key in ("style", "color", "mix_color"):
            fields[key] = expect_str(obj[key], child(path, key), max_length=16)
        for key in ("mix", "red", "green", "blue", "alpha"):
            fields[key] = expect_int(obj[key], child(path, key), minimum=0, maximum=255)
        try:
            return cls(**fields)
        except DataflowError as exc:
            raise ParseError(str(exc), path) from None


NO_HIGHLIGHT = HighlightSpec()


@dataclass(frozen=True)
class Annotation:
    """A comment, highlight and/or tag the plugin set at ``address``, with what it replaced.

    ``function`` is the start of the function the comment/highlight belongs to,
    or None for a view-level comment.  ``tag`` is the text of the tag the plugin
    added there (tags are added, never replaced, so there is nothing to restore).
    """

    address: int
    function: int | None = None
    comment: str | None = None
    previous_comment: str = ""
    highlight: HighlightSpec | None = None
    previous_highlight: HighlightSpec | None = None
    tag: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "address", check_int(self.address, "annotation address"))
        if self.function is not None:
            object.__setattr__(self, "function", check_int(self.function, "annotation function"))
        if self.comment is not None:
            _check_comment(self.comment, "annotation comment")
        _check_comment(self.previous_comment, "previous comment")
        for name in ("highlight", "previous_highlight"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, HighlightSpec):
                raise ModelError(f"annotation {name} must be a HighlightSpec, not {type(value).__name__}")
        if self.tag is not None:
            _check_comment(self.tag, "annotation tag")
            if len(self.tag) > MAX_TAG_LENGTH or not self.tag:
                raise ModelError(f"an annotation tag has 1..{MAX_TAG_LENGTH} characters")
        if self.comment is None and self.highlight is None and self.tag is None:
            raise ModelError("an annotation needs a comment, a highlight or a tag")
        if self.highlight is not None and self.function is None:
            raise ModelError("a highlight belongs to a function")
        if (self.highlight is None) != (self.previous_highlight is None):
            raise ModelError("highlight and previous_highlight go together")


@dataclass(frozen=True)
class LabeledVar:
    """A variable that ended up with labels, and the address of its definition."""

    var: SSAVar
    address: int | None
    labels: LabelSet

    def __post_init__(self) -> None:
        if not isinstance(self.var, SSAVar):
            raise ModelError(f"LabeledVar.var must be an SSAVar, not {type(self.var).__name__}")
        if self.address is not None:
            object.__setattr__(self, "address", check_int(self.address, "LabeledVar.address"))
        labels = self.labels if isinstance(self.labels, LabelSet) else LabelSet(self.labels)
        if not labels:
            raise ModelError(f"{self.var} has no labels")
        object.__setattr__(self, "labels", labels)


StatValue = Any


@dataclass(frozen=True)
class Snapshot:
    """Everything a run produced that the plugin keeps (see the module documentation)."""

    labels: tuple[Label, ...] = ()
    variables: tuple[LabeledVar, ...] = ()
    alerts: tuple[SinkAlert, ...] = ()
    annotations: tuple[Annotation, ...] = ()
    stats: tuple[tuple[str, StatValue], ...] = ()
    variables_truncated: bool = False

    def __post_init__(self) -> None:
        labels = _tuple_of(self.labels, Label, "snapshot labels", MAX_SNAPSHOT_LABELS)
        names = set()
        for label in labels:
            if label.name in names:
                raise ModelError(f"snapshot label {label.name!r} is listed twice")
            names.add(label.name)
        variables = _tuple_of(self.variables, LabeledVar, "snapshot variables", MAX_SNAPSHOT_VARIABLES)
        known = set(labels)
        seen = set()
        for item in variables:
            if item.var in seen:
                raise ModelError(f"{item.var} is listed twice")
            seen.add(item.var)
            if not item.labels.leq(known):
                raise ModelError(f"{item.var} uses a label missing from the snapshot label table")
        alerts = _tuple_of(self.alerts, SinkAlert, "snapshot alerts", MAX_SNAPSHOT_ALERTS)
        annotations = _tuple_of(self.annotations, Annotation, "snapshot annotations", MAX_SNAPSHOT_ANNOTATIONS)
        stats = _check_stats(self.stats)
        if not isinstance(self.variables_truncated, bool):
            raise ModelError("variables_truncated must be true or false")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "alerts", alerts)
        object.__setattr__(self, "annotations", annotations)
        object.__setattr__(self, "stats", stats)

    def stat(self, key: str, default: Any = None) -> Any:
        for name, value in self.stats:
            if name == key:
                return value
        return default

    def variables_at(self, address: int) -> tuple[LabeledVar, ...]:
        return tuple(item for item in self.variables if item.address == address)

    def labels_of(self, var: SSAVar) -> LabelSet | None:
        """The labels ``var`` carried in this run (None when it carried none or was not stored)."""
        index = self.__dict__.get("_by_var")
        if index is None:
            index = {item.var: item.labels for item in self.variables}
            object.__setattr__(self, "_by_var", index)
        return index.get(var)

    def alerts_at(self, address: int) -> tuple[SinkAlert, ...]:
        return tuple(alert for alert in self.alerts if alert.site.address == address)

    def label_counts(self) -> list[tuple[Label, int]]:
        """How many variables carry each label, in label-table order."""
        counts = {label: 0 for label in self.labels}
        for item in self.variables:
            for label in item.labels:
                counts[label] += 1
        return [(label, counts[label]) for label in self.labels]


def _tuple_of(values: Any, kind: type, what: str, limit: int) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise ModelError(f"{what} must be a list, not {type(values).__name__}")
    items = []
    for item in values:
        if not isinstance(item, kind):
            raise ModelError(f"{what} must contain {kind.__name__} objects, not {type(item).__name__}")
        items.append(item)
        if len(items) > limit:
            raise ModelError(f"more than {limit} {what}")
    return tuple(items)


def _check_stats(stats: Any) -> tuple[tuple[str, StatValue], ...]:
    if isinstance(stats, dict):
        stats = tuple(stats.items())
    if isinstance(stats, (str, bytes)) or not isinstance(stats, Iterable):
        raise ModelError("snapshot stats must be (key, value) pairs")
    result: dict[str, StatValue] = {}
    for item in stats:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ModelError("snapshot stats must be (key, value) pairs")
        key, value = item
        if not isinstance(key, str) or not _STAT_KEY.fullmatch(key):
            raise ModelError(f"invalid stat key {short_repr(key)}")
        if key in result:
            raise ModelError(f"stat {key!r} is listed twice")
        if isinstance(value, bool):
            pass
        elif isinstance(value, int):
            check_int(value, f"stat {key}", maximum=(1 << 63) - 1)
        elif isinstance(value, str):
            check_text(value, f"stat {key}", max_length=MAX_STAT_TEXT, allow_empty=True)
        else:
            raise ModelError(f"stat {key!r} must be an integer, boolean or string")
        result[key] = value
        if len(result) > MAX_STATS:
            raise ModelError(f"more than {MAX_STATS} stats")
    return tuple(sorted(result.items()))


# ----------------------------------------------------------------- encoding


def _annotation_to_dict(item: Annotation) -> dict[str, Any]:
    return {
        "address": format_address(item.address),
        "function": None if item.function is None else format_address(item.function),
        "comment": item.comment,
        "previous_comment": item.previous_comment,
        "highlight": None if item.highlight is None else item.highlight.to_dict(),
        "previous_highlight": None if item.previous_highlight is None else item.previous_highlight.to_dict(),
        **({} if item.tag is None else {"tag": item.tag}),
    }


def _annotation_from_dict(value: Any, path: str) -> Annotation:
    obj = expect_object(
        value,
        path,
        required=("address", "function", "comment", "previous_comment", "highlight", "previous_highlight"),
        optional=("tag",),
    )
    address = expect_address(obj["address"], child(path, "address"))
    function = expect_optional_address(obj["function"], child(path, "function"))
    comment = obj["comment"]
    if comment is not None:
        comment = expect_str(comment, child(path, "comment"), max_length=MAX_COMMENT_LENGTH, allow_empty=True, multiline=True)
    previous = expect_str(
        obj["previous_comment"], child(path, "previous_comment"), max_length=MAX_COMMENT_LENGTH, allow_empty=True, multiline=True
    )
    highlight = None
    if obj["highlight"] is not None:
        highlight = HighlightSpec.from_dict(obj["highlight"], child(path, "highlight"))
    previous_highlight = None
    if obj["previous_highlight"] is not None:
        previous_highlight = HighlightSpec.from_dict(obj["previous_highlight"], child(path, "previous_highlight"))
    tag = obj.get("tag")
    if tag is not None:
        tag = expect_str(tag, child(path, "tag"), max_length=MAX_TAG_LENGTH, multiline=True)
    try:
        return Annotation(address, function, comment, previous, highlight, previous_highlight, tag)
    except DataflowError as exc:
        raise ParseError(str(exc), path) from None


def _dumps(value: Any) -> str:
    """Compact JSON text with the options every snapshot fragment uses (sorted keys, ASCII only)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def annotation_size(item: Annotation) -> int:
    """The bytes ``item`` adds to an encoded snapshot: its JSON text and a separating comma."""
    if not isinstance(item, Annotation):
        raise ModelError(f"expected an Annotation, not {type(item).__name__}")
    return len(_dumps(_annotation_to_dict(item))) + 1


def _strip_traces(alert: SinkAlert) -> SinkAlert:
    if not alert.traces:
        return alert
    return SinkAlert(alert.site, alert.rule, alert.labels_at_site, alert.param_labels)


class _Fragments:
    """The JSON text of each item of a snapshot, encoded once.

    ``traced[i]`` is alert ``i`` as it is, ``bare[i]`` the same alert
    without traces (only computed with ``bare=True``).
    """

    __slots__ = ("labels", "variables", "traced", "bare", "annotations")

    def __init__(self, snapshot: Snapshot, *, bare: bool = True) -> None:
        position = {label: index for index, label in enumerate(snapshot.labels)}
        self.labels = [_dumps(label_to_dict(label)) for label in snapshot.labels]
        self.variables = [
            _dumps(
                [
                    format_address(item.var.func),
                    item.var.name,
                    item.var.version,
                    None if item.address is None else format_address(item.address),
                    sorted(position[label] for label in item.labels),
                ]
            )
            for item in snapshot.variables
        ]
        self.traced = [_dumps(alert_to_dict(alert)) for alert in snapshot.alerts]
        self.bare = (
            [_dumps(alert_to_dict(_strip_traces(alert))) if alert.traces else text for alert, text in zip(snapshot.alerts, self.traced)]
            if bare
            else []
        )
        self.annotations = [_dumps(_annotation_to_dict(item)) for item in snapshot.annotations]


def _document_text(
    alerts: list[str], annotations: list[str], labels: list[str], stats: str, variables: list[str], truncated: bool
) -> str:
    """The snapshot document from its fragments, byte for byte what ``json.dumps(document, sort_keys=True, ...)`` writes."""
    return "".join(
        (
            '{"alerts":[',
            ",".join(alerts),
            '],"annotations":[',
            ",".join(annotations),
            '],"format":',
            _dumps(SNAPSHOT_FORMAT),
            ',"labels":[',
            ",".join(labels),
            '],"stats":',
            stats,
            ',"variables":[',
            ",".join(variables),
            '],"variables_truncated":',
            "true" if truncated else "false",
            ',"version":',
            _dumps(FORMAT_VERSION),
            "}",
        )
    )


def _joined(total: int, count: int) -> int:
    """The length of ``count`` fragments of ``total`` characters joined with commas."""
    return total + max(count - 1, 0)


def _prefix_sums(texts: list[str]) -> list[int]:
    sums = [0]
    for text in texts:
        sums.append(sums[-1] + len(text))
    return sums


def encode_snapshot(snapshot: Snapshot) -> str:
    """Compact JSON text of ``snapshot`` (one line, sorted keys)."""
    if not isinstance(snapshot, Snapshot):
        raise ModelError(f"expected a Snapshot, not {type(snapshot).__name__}")
    parts = _Fragments(snapshot, bare=False)
    return _document_text(
        parts.traced, parts.annotations, parts.labels, _dumps(dict(snapshot.stats)), parts.variables, snapshot.variables_truncated
    )


def fit_snapshot(snapshot: Snapshot, max_bytes: int = MAX_SNAPSHOT_BYTES) -> tuple[Snapshot, str]:
    """``snapshot`` and its encoding, made small enough to be read back (at most ``max_bytes``).

    Traces go first (kept for the first alerts as long as possible), then
    labeled variables (``variables_truncated``), and as a last resort the
    least severe alerts.  The statistic ``snapshot_reduced`` records what was
    dropped.  Annotations are never dropped (they record what the plugin
    changed in the view): when they alone do not fit, :class:`ModelError` is
    raised instead of returning text that could not be read back.

    Every item is encoded once; the size of each reduced version is computed
    from the lengths of the fragments.
    """
    if not isinstance(snapshot, Snapshot):
        raise ModelError(f"expected a Snapshot, not {type(snapshot).__name__}")
    parts = _Fragments(snapshot)
    stats_texts: dict[tuple[str, ...], str] = {}

    def stats_text(reduced: list[str]) -> str:
        key = tuple(reduced)
        text = stats_texts.get(key)
        if text is None:
            text = stats_texts[key] = _dumps(dict(_check_stats(_reduced_stats(snapshot, reduced))))
        return text

    count = len(snapshot.alerts)
    traced_sums, bare_sums, variable_sums = _prefix_sums(parts.traced), _prefix_sums(parts.bare), _prefix_sums(parts.variables)
    fixed = (
        len(_document_text([], [], [], "", [], True))
        - len("true")
        + _joined(sum(len(text) for text in parts.annotations), len(parts.annotations))
        + _joined(sum(len(text) for text in parts.labels), len(parts.labels))
    )

    def size(alerts_total: int, alerts_count: int, variables_count: int, truncated: bool, reduced: list[str]) -> int:
        return (
            fixed
            + _joined(alerts_total, alerts_count)
            + len(stats_text(reduced))
            + _joined(variable_sums[variables_count], variables_count)
            + len("true" if truncated else "false")
        )

    def with_traces(keep: int) -> int:
        """The length of every alert when the first ``keep`` keep their traces."""
        return traced_sums[keep] + bare_sums[count] - bare_sums[keep]

    reduced: list[str] = []
    variables_count = len(snapshot.variables)
    truncated = snapshot.variables_truncated
    current = size(traced_sums[count], count, variables_count, truncated, reduced)
    if current <= max_bytes:
        return snapshot, _document_text(parts.traced, parts.annotations, parts.labels, stats_text(reduced), parts.variables, truncated)
    first_traced = next((index for index, alert in enumerate(snapshot.alerts) if alert.traces), count)
    keep = count
    while current > max_bytes and keep > first_traced:
        keep //= 2
        if "traces" not in reduced:
            reduced.append("traces")
        current = size(with_traces(keep), count, variables_count, truncated, reduced)
    while current > max_bytes and variables_count:
        variables_count //= 2
        truncated = True
        if "variables" not in reduced:
            reduced.append("variables")
        current = size(with_traces(keep), count, variables_count, truncated, reduced)
    chosen = list(range(count))
    if current > max_bytes:
        lengths = [len(parts.traced[index] if index < keep else parts.bare[index]) for index in range(count)]
        ranked = sorted(range(count), key=lambda index: (-severity_rank(snapshot.alerts[index].rule.severity), index))
        kept = len(ranked)
        while current > max_bytes and kept:
            kept //= 2
            if "alerts" not in reduced:
                reduced.append("alerts")
            current = size(sum(lengths[index] for index in ranked[:kept]), kept, variables_count, truncated, reduced)
        chosen = sorted(ranked[:kept])
    text = _document_text(
        [parts.traced[index] if index < keep else parts.bare[index] for index in chosen],
        parts.annotations,
        parts.labels,
        stats_text(reduced),
        parts.variables[:variables_count],
        truncated,
    )
    if len(text) > max_bytes:
        raise ModelError("the annotations alone exceed the snapshot limit")
    alerts = [snapshot.alerts[index] if index < keep else _strip_traces(snapshot.alerts[index]) for index in chosen]
    return _replace(snapshot, alerts, list(snapshot.variables[:variables_count]), truncated, reduced), text


def _reduced_stats(snapshot: Snapshot, reduced: list[str]) -> tuple[tuple[str, StatValue], ...]:
    stats = dict(snapshot.stats)
    if reduced:
        stats["snapshot_reduced"] = ", ".join(reduced)
    return tuple(stats.items())


def _replace(snapshot: Snapshot, alerts: list[SinkAlert], variables: list[LabeledVar], truncated: bool, reduced: list[str]) -> Snapshot:
    return Snapshot(snapshot.labels, tuple(variables), tuple(alerts), snapshot.annotations, _reduced_stats(snapshot, reduced), truncated)


def decode_snapshot(data: Any) -> Snapshot:
    """Read text written by :func:`encode_snapshot`; every problem is a :class:`ParseError`.

    A snapshot of a format version newer than this one raises
    :class:`~.errors.NewerFormatError` (a :class:`ParseError`), so callers can
    keep it instead of treating it as corrupt.
    """
    document = load_json(data, max_bytes=MAX_SNAPSHOT_BYTES, what="snapshot")
    if isinstance(document, dict) and document.get("format") == SNAPSHOT_FORMAT:
        version = document.get("version")
        if isinstance(version, int) and not isinstance(version, bool) and version > FORMAT_VERSION:
            raise NewerFormatError("the stored results were written by a newer version of Dataflow Labels", "$.version")
    obj = expect_object(
        document,
        "$",
        required=("format", "version", "labels", "variables", "variables_truncated", "alerts", "annotations", "stats"),
    )
    if obj["format"] != SNAPSHOT_FORMAT:
        raise ParseError(f"expected format {SNAPSHOT_FORMAT!r}", "$.format")
    expect_int(obj["version"], "$.version", minimum=FORMAT_VERSION, maximum=FORMAT_VERSION)
    labels = tuple(
        label_from_dict(item, child("$.labels", i))
        for i, item in enumerate(expect_list(obj["labels"], "$.labels", max_items=MAX_SNAPSHOT_LABELS))
    )
    variables = []
    for i, item in enumerate(expect_list(obj["variables"], "$.variables", max_items=MAX_SNAPSHOT_VARIABLES)):
        path = child("$.variables", i)
        fields = expect_list(item, path, max_items=5, min_items=5)
        func = expect_address(fields[0], child(path, 0))
        name = expect_str(fields[1], child(path, 1), max_length=MAX_NAME_LENGTH)
        version = expect_int(fields[2], child(path, 2), minimum=0, maximum=MAX_VERSION)
        address = expect_optional_address(fields[3], child(path, 3))
        indices_path = child(path, 4)
        indices = expect_list(fields[4], indices_path, max_items=MAX_SNAPSHOT_LABELS, min_items=1)
        chosen = []
        for j, index in enumerate(indices):
            index = expect_int(index, child(indices_path, j), minimum=0, maximum=max(len(labels) - 1, 0))
            if index >= len(labels):
                raise ParseError("label index without a label table entry", child(indices_path, j))
            chosen.append(labels[index])
        try:
            variables.append(LabeledVar(SSAVar(func, name, version), address, LabelSet(chosen)))
        except DataflowError as exc:
            raise ParseError(str(exc), path) from None
    truncated = expect_bool(obj["variables_truncated"], "$.variables_truncated")
    alerts = tuple(
        alert_from_dict(item, child("$.alerts", i))
        for i, item in enumerate(expect_list(obj["alerts"], "$.alerts", max_items=MAX_SNAPSHOT_ALERTS))
    )
    annotations = tuple(
        _annotation_from_dict(item, child("$.annotations", i))
        for i, item in enumerate(expect_list(obj["annotations"], "$.annotations", max_items=MAX_SNAPSHOT_ANNOTATIONS))
    )
    stats_obj = expect_object(obj["stats"], "$.stats", optional=_stat_keys(obj["stats"]))
    stats = []
    for key, value in stats_obj.items():
        path = child("$.stats", key)
        if not _STAT_KEY.fullmatch(key):
            raise ParseError("invalid stat key", path)
        if isinstance(value, bool):
            stats.append((key, value))
        elif isinstance(value, int):
            stats.append((key, expect_int(value, path, minimum=0, maximum=(1 << 63) - 1)))
        elif isinstance(value, str):
            stats.append((key, expect_str(value, path, max_length=MAX_STAT_TEXT, allow_empty=True)))
        else:
            raise ParseError("a stat must be an integer, boolean or string", path)
    try:
        return Snapshot(labels, tuple(variables), alerts, annotations, tuple(stats), truncated)
    except DataflowError as exc:
        raise ParseError(str(exc), "$") from None


def _stat_keys(value: Any) -> tuple[str, ...]:
    if isinstance(value, dict):
        if len(value) > MAX_STATS:
            raise ParseError(f"more than {MAX_STATS} stats", "$.stats")
        return tuple(value)
    return ()
