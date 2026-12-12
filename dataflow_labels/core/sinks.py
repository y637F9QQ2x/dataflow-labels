"""Sink rules and the check that turns labeled call arguments into alerts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import re

from .errors import DataflowError, ModelError, ParseError
from .jsonutil import child, expect_int, expect_list
from .models import (
    EMPTY,
    MAX_ADDRESS,
    MAX_INDEX,
    SITE_KINDS,
    CallSite,
    LabelSet,
    SSAVar,
    article,
    check_int,
    check_label_name,
    check_text,
    short_repr,
)
from .patterns import MAX_PATTERN_LENGTH, NamePattern, name_candidates

__all__ = [
    "MAX_PATTERN_LENGTH",
    "MAX_RULE_INDICES",
    "MAX_TRACE_STEPS",
    "SEVERITIES",
    "SINK_KINDS",
    "SinkAlert",
    "SinkRule",
    "Trace",
    "TraceStep",
    "check_indices",
    "check_open_from",
    "check_sinks",
    "compile_rule_pattern",
    "format_positions",
    "positions_from_json",
    "selects_position",
    "severity_rank",
]

SEVERITIES = ("info", "low", "medium", "high", "critical")
"""Severities from least to most severe."""

SINK_KINDS = SITE_KINDS
"""``call``: arguments of calls to matching functions.  ``indirect-call`` /
``indirect-jump``: the target of a call or jump the analysis could not
resolve.  ``store-address`` / ``load-address``: the address of a memory store
or load (a labeled index or pointer)."""

MAX_RULE_INDICES = 64
MAX_RULE_NAME_LENGTH = 128
MAX_RULE_LABELS = 256
MAX_TRACE_STEPS = 64
MAX_TRACES = 16
MAX_TRACE_TEXT = 256
_OPEN_RANGE = re.compile(r"(0|[1-9][0-9]{0,3})\.\.")


def severity_rank(severity: str) -> int:
    """0 for ``info`` ... 4 for ``critical``; -1 for anything else."""
    try:
        return SEVERITIES.index(severity)
    except ValueError:
        return -1


def check_indices(values: Any, what: str) -> tuple[int, ...]:
    """Sorted, duplicate-free argument positions."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise ModelError(f"{what} must be a list of integers, not {type(values).__name__}")
    result = set()
    for item in values:
        result.add(check_int(item, what, maximum=MAX_INDEX))
        if len(result) > MAX_RULE_INDICES:
            raise ModelError(f"{what} lists more than {MAX_RULE_INDICES} positions")
    return tuple(sorted(result))


def check_open_from(value: Any, what: str) -> int | None:
    """An optional "this position and every later one" bound."""
    if value is None:
        return None
    return check_int(value, what, maximum=MAX_INDEX)


def selects_position(position: int, fixed: tuple[int, ...], open_from: int | None, *, empty_means_all: bool = True) -> bool:
    """``position`` is listed in ``fixed`` or at or beyond ``open_from``.

    With ``empty_means_all`` an empty selection (no positions, no bound) selects everything.
    """
    if empty_means_all and not fixed and open_from is None:
        return True
    return position in fixed or (open_from is not None and position >= open_from)


def format_positions(fixed: tuple[int, ...], open_from: int | None) -> list[Any]:
    """The rules-file spelling of a position selection: ``[0, 2, "4.."]``."""
    items: list[Any] = [position for position in fixed if open_from is None or position < open_from]
    if open_from is not None:
        items.append(f"{open_from}..")
    return items


def positions_from_json(value: object, path: str) -> tuple[tuple[int, ...], int | None]:
    """Positions from JSON: integers, plus at most one ``"N.."`` (N and every later position)."""
    items = expect_list(value, path, max_items=MAX_RULE_INDICES)
    fixed = []
    open_from = None
    for i, item in enumerate(items):
        item_path = child(path, i)
        if isinstance(item, str):
            match = _OPEN_RANGE.fullmatch(item)
            if match is None:
                raise ParseError('expected a position or a range such as "3.."', item_path)
            bound = int(match.group(1))
            if bound > MAX_INDEX:
                raise ParseError(f"{bound} is outside 0..{MAX_INDEX}", item_path)
            if open_from is not None:
                raise ParseError('only one "N.." range is allowed', item_path)
            open_from = bound
        else:
            fixed.append(expect_int(item, item_path, minimum=0, maximum=MAX_INDEX))
    return tuple(fixed), open_from


def compile_rule_pattern(text: Any, what: str) -> NamePattern:
    if not isinstance(text, str):
        raise ModelError(f"{what} must be a string, not {type(text).__name__}")
    try:
        return NamePattern(text)
    except DataflowError as exc:
        raise ModelError(f"{what}: {exc}") from None


@dataclass(frozen=True)
class SinkRule:
    """Calls to functions matching ``func_name_pattern`` must not receive labeled data.

    ``param_indices`` (and every position from ``params_from`` on) lists the
    argument positions to check (empty: every argument).  ``labels`` restricts
    the rule to those label names (empty: any label).  ``name`` is shown in
    reports (defaults to the pattern).

    ``kind`` other than ``"call"`` checks a pseudo site instead (see
    :data:`SINK_KINDS`); the pattern is then ignored.  ``address`` makes a
    *manual sink*: it matches the calls at that address, whatever their target.
    """

    func_name_pattern: str
    param_indices: tuple[int, ...] = ()
    severity: str = "medium"
    labels: tuple[str, ...] = ()
    name: str = ""
    kind: str = "call"
    params_from: int | None = None
    address: int | None = None
    _pattern: NamePattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pattern = compile_rule_pattern(self.func_name_pattern, "sink function pattern")
        indices = check_indices(self.param_indices, "sink param_indices")
        severity = self.severity.strip().lower() if isinstance(self.severity, str) else self.severity
        if severity not in SEVERITIES:
            raise ModelError(f"unknown severity {short_repr(self.severity)}: use one of {', '.join(SEVERITIES)}")
        if isinstance(self.labels, (str, bytes, bytearray)) or not isinstance(self.labels, Iterable):
            raise ModelError(f"sink labels must be a list of label names, not {type(self.labels).__name__}")
        labels = set()
        for item in self.labels:
            labels.add(check_label_name(item, "sink label"))
            if len(labels) > MAX_RULE_LABELS:
                raise ModelError(f"a sink lists more than {MAX_RULE_LABELS} labels")
        name = check_text(self.name, "sink name", max_length=MAX_RULE_NAME_LENGTH, allow_empty=True).strip()
        if self.kind not in SINK_KINDS:
            raise ModelError(f"unknown sink kind {short_repr(self.kind)}: use one of {', '.join(SINK_KINDS)}")
        params_from = check_open_from(self.params_from, "sink params_from")
        if self.kind != "call" and (indices or params_from is not None):
            raise ModelError(f"{article(self.kind)} sink checks one value and takes no params")
        address = None
        if self.address is not None:
            address = check_int(self.address, "sink address", maximum=MAX_ADDRESS)
            if self.kind != "call":
                raise ModelError("only call sinks can be tied to an address")
        object.__setattr__(self, "func_name_pattern", pattern.text)
        object.__setattr__(self, "param_indices", indices)
        object.__setattr__(self, "severity", severity)
        object.__setattr__(self, "labels", tuple(sorted(labels)))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "params_from", params_from)
        object.__setattr__(self, "address", address)
        object.__setattr__(self, "_pattern", pattern)

    @property
    def pattern(self) -> NamePattern:
        return self._pattern

    @property
    def display_name(self) -> str:
        if self.name:
            return self.name
        if self.address is not None:
            return f"manual sink at {self.address:#x}"
        if self.kind != "call":
            return self.kind
        return self.func_name_pattern

    def matches(self, callee_name: str) -> bool:
        return self._pattern.matches(callee_name)

    def matches_site(self, site: CallSite, candidates: tuple[str, ...]) -> bool:
        """This rule applies to ``site`` (whose callee name candidates are ``candidates``)."""
        if site.kind != self.kind:
            return False
        if self.kind != "call":
            return True
        if self.address is not None:
            return site.address == self.address
        return bool(candidates) and self._pattern.matches_any(candidates)

    def selects(self, position: int) -> bool:
        return selects_position(position, self.param_indices, self.params_from)

    def accepts(self, labels: LabelSet) -> LabelSet:
        """The part of ``labels`` this rule cares about."""
        if not self.labels:
            return labels
        return LabelSet(label for label in labels if label.name in self.labels)


@dataclass(frozen=True)
class TraceStep:
    """One step of a source-to-sink path: a variable of a function, where it is defined, and how."""

    func: int
    address: int | None
    text: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "func", check_int(self.func, "trace step function"))
        if self.address is not None:
            object.__setattr__(self, "address", check_int(self.address, "trace step address"))
        object.__setattr__(self, "text", check_text(self.text, "trace step text", max_length=MAX_TRACE_TEXT))


@dataclass(frozen=True)
class Trace:
    """How one label reached the sink: steps from the source (first) to the sink argument (last)."""

    label: str
    steps: tuple[TraceStep, ...]
    truncated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", check_label_name(self.label, "trace label"))
        if isinstance(self.steps, (str, bytes)) or not isinstance(self.steps, Iterable):
            raise ModelError("trace steps must be a list of TraceStep")
        steps = tuple(self.steps)
        if not steps or len(steps) > MAX_TRACE_STEPS:
            raise ModelError(f"a trace has 1..{MAX_TRACE_STEPS} steps")
        for step in steps:
            if not isinstance(step, TraceStep):
                raise ModelError(f"trace steps must be TraceStep objects, not {type(step).__name__}")
        if not isinstance(self.truncated, bool):
            raise ModelError("trace truncated must be true or false")
        object.__setattr__(self, "steps", steps)

    @property
    def origin(self) -> TraceStep:
        return self.steps[0]


@dataclass(frozen=True)
class SinkAlert:
    """Labeled data reaches argument(s) of a call matched by a sink rule.

    ``labels_at_site`` is the union of ``param_labels``, which lists the labels
    of each offending argument position.  ``traces`` holds one witness path per
    label (when the analysis recorded provenance).
    """

    site: CallSite
    rule: SinkRule
    labels_at_site: LabelSet
    param_labels: tuple[tuple[int, LabelSet], ...] = ()
    traces: tuple[Trace, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.site, CallSite):
            raise ModelError(f"SinkAlert.site must be a CallSite, not {type(self.site).__name__}")
        if not isinstance(self.rule, SinkRule):
            raise ModelError(f"SinkAlert.rule must be a SinkRule, not {type(self.rule).__name__}")
        labels = self.labels_at_site if isinstance(self.labels_at_site, LabelSet) else LabelSet(self.labels_at_site)
        if isinstance(self.param_labels, (str, bytes)) or not isinstance(self.param_labels, Iterable):
            raise ModelError("SinkAlert.param_labels must be a list of (position, labels) pairs")
        pairs = []
        last = -1
        for item in self.param_labels:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ModelError("SinkAlert.param_labels must contain (position, labels) pairs")
            position = check_int(item[0], "alert argument position", maximum=len(self.site.args) - 1 if self.site.args else -1)
            if position <= last:
                raise ModelError("alert argument positions must be unique and increasing")
            last = position
            group = item[1] if isinstance(item[1], LabelSet) else LabelSet(item[1])
            if not group:
                raise ModelError(f"alert argument {position} has no labels")
            pairs.append((position, group))
        if pairs:
            union = EMPTY.join(*(group for _, group in pairs))
            if union != labels:
                raise ModelError("labels_at_site must be the union of param_labels")
        if isinstance(self.traces, (str, bytes)) or not isinstance(self.traces, Iterable):
            raise ModelError("SinkAlert.traces must be a list of Trace")
        traces = tuple(self.traces)
        if len(traces) > MAX_TRACES:
            raise ModelError(f"an alert has at most {MAX_TRACES} traces")
        for trace in traces:
            if not isinstance(trace, Trace):
                raise ModelError(f"SinkAlert.traces must contain Trace objects, not {type(trace).__name__}")
        object.__setattr__(self, "labels_at_site", labels)
        object.__setattr__(self, "param_labels", tuple(pairs))
        object.__setattr__(self, "traces", traces)

    def sort_key(self) -> tuple[Any, ...]:
        return self.site.sort_key()

    def origins(self) -> tuple[TraceStep, ...]:
        """The first step of every trace, without duplicates (same address and text)."""
        seen: dict[tuple[Any, ...], TraceStep] = {}
        for trace in self.traces:
            step = trace.origin
            seen.setdefault((step.func, step.address, step.text), step)
        return tuple(seen.values())


def check_sinks(labels: Mapping[SSAVar, LabelSet], call_sites: Iterable[CallSite], rules: Iterable[SinkRule]) -> list[SinkAlert]:
    """One alert per (call site, rule) whose selected arguments carry labels.

    Call sites are visited in sorted order and rules in the given order, so the
    result is deterministic.
    """
    if not isinstance(labels, Mapping):
        raise ModelError(f"labels must be a mapping, not {type(labels).__name__}")
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise ModelError("rules must be an iterable of SinkRule")
    rule_list = list(rules)
    for rule in rule_list:
        if not isinstance(rule, SinkRule):
            raise ModelError(f"rules must contain SinkRule objects, not {type(rule).__name__}")
    if isinstance(call_sites, (str, bytes)) or not isinstance(call_sites, Iterable):
        raise ModelError("call_sites must be an iterable of CallSite")
    unique: dict[CallSite, None] = {}
    for site in call_sites:
        if not isinstance(site, CallSite):
            raise ModelError(f"call_sites must contain CallSite objects, not {type(site).__name__}")
        unique.setdefault(site, None)
    if not rule_list:
        return []

    def labels_of(var: SSAVar) -> LabelSet:
        value = labels.get(var)
        if value is None:
            return EMPTY
        return value if isinstance(value, LabelSet) else LabelSet(value)

    # Rules that can apply to a site, found once per (kind, callee name) or per address.
    by_address: dict[int, list[SinkRule]] = {}
    by_kind: dict[str, list[SinkRule]] = {}
    for rule in rule_list:
        if rule.address is not None:
            by_address.setdefault(rule.address, []).append(rule)
        else:
            by_kind.setdefault(rule.kind, []).append(rule)
    order = {id(rule): position for position, rule in enumerate(rule_list)}
    named: dict[str, list[SinkRule]] = {}
    alerts: list[SinkAlert] = []
    # An indirect call resolved to several targets is one call site per target, all with the same
    # arguments: a rule bound to the address is checked at the first of them only (one alert, not one per target).
    done: set[tuple[int, int, int]] = set()
    for site in sorted(unique, key=CallSite.sort_key):
        if not site.args:
            continue
        if site.kind != "call":
            applicable = by_kind.get(site.kind, [])
        else:
            applicable = named.get(site.callee_name) if site.callee_name else []
            if applicable is None:
                candidates = name_candidates(site.callee_name)
                applicable = named[site.callee_name] = [rule for rule in by_kind.get("call", []) if rule.matches_site(site, candidates)]
            manual = [rule for rule in by_address.get(site.address, ()) if (site.func, site.address, id(rule)) not in done]
            done.update((site.func, site.address, id(rule)) for rule in manual)
            if manual:
                applicable = sorted(applicable + manual, key=lambda rule: order[id(rule)])
        argument_labels: list[LabelSet] | None = None
        for rule in applicable:
            if argument_labels is None:
                argument_labels = [EMPTY.join(*(labels_of(var) for var in group)) for group in site.args]
            pairs = []
            for position, group_labels in enumerate(argument_labels):
                if not rule.selects(position):
                    continue
                selected = rule.accepts(group_labels)
                if selected:
                    pairs.append((position, selected))
            if pairs:
                union = EMPTY.join(*(group for _, group in pairs))
                alerts.append(SinkAlert(site, rule, union, tuple(pairs)))
    return alerts
