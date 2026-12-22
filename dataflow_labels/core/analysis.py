"""The whole pipeline on core models: seed, propagate, check sinks, trace, plan annotations.

The Binary Ninja adapter only extracts a :class:`~.models.Program` and carries
out the :class:`PlannedAnnotation` list; every decision is made here.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Callable

from .engine import Budget, PropagationEngine, PropagationStats
from .errors import ModelError
from .models import Label, LabelSet, Program, SSAVar, check_int
from .rules import ManualSink, ManualSource, RuleSet, Seeds, seed
from .sinks import MAX_TRACE_STEPS, MAX_TRACE_TEXT, SinkAlert, SinkRule, Trace, TraceStep, check_sinks, severity_rank
from .snapshot import (
    MAX_COMMENT_LENGTH,
    MAX_SNAPSHOT_ALERTS,
    MAX_SNAPSHOT_ANNOTATIONS,
    MAX_STAT_TEXT,
    Annotation,
    HighlightSpec,
    LabeledVar,
    Snapshot,
)

__all__ = [
    "COMMENT_PREFIX",
    "MAX_COMMENT_LENGTH",
    "Analysis",
    "PlannedAnnotation",
    "analyze",
    "build_snapshot",
    "cap_alerts",
    "comment_for_alerts",
    "label_highlight",
    "labeled_variables",
    "list_text",
    "plan_annotations",
    "preferred_label",
]

COMMENT_PREFIX = "Dataflow Labels:"
MAX_ALERT_COMMENT = 4096
MAX_TRACED_ALERTS = 5000
MAX_TRACES_PER_ALERT = 4

_VIA_TEXT = types.MappingProxyType(
    {
        "flow": "",
        "parameter": "parameter ",
        "return": "returned ",
        "call": "through an unanalyzed call: ",
        "write": "written by the callee: ",
        "memory": "stored by the callee: ",
        "global": "global ",
        "unknown": "",
    }
)


@dataclass(frozen=True, eq=False)
class Analysis:
    """Everything one run computed."""

    program: Program
    rules: RuleSet
    seeds: Seeds
    labels: Mapping[SSAVar, LabelSet]
    alerts: tuple[SinkAlert, ...]
    stats: PropagationStats
    # Alerts past MAX_TRACED_ALERTS (left without traces) and labels past MAX_TRACES_PER_ALERT (left untraced).
    untraced_alerts: int = 0
    untraced_labels: int = 0


def _site_target(alert: SinkAlert) -> str:
    site = alert.site
    if site.kind != "call":
        return site.kind
    return site.callee_name or "indirect call"


def _trace(
    engine: PropagationEngine,
    program: Program,
    seeds: Seeds,
    alert: SinkAlert,
    label: Label,
    labels: Mapping[SSAVar, LabelSet],
) -> Trace | None:
    for position, group_labels in alert.param_labels:
        if label not in group_labels:
            continue
        for var in alert.site.args[position]:
            if label not in labels.get(var, ()):
                continue
            path = engine.witness(var, label)
            if not path:
                continue
            steps = []
            cut = path[0][1] != "source"
            for index, (step_var, via) in enumerate(path):
                definition = program.defs.get(step_var)
                address = definition.address if definition is not None else None
                if index == 0 and not cut:
                    origin = dict(seeds.origins.get(step_var, ())).get(label.name)
                    if origin is not None:
                        steps.append(TraceStep(origin.func, origin.address, origin.text[:MAX_TRACE_TEXT]))
                        if step_var.display not in origin.text:
                            steps.append(TraceStep(step_var.func, address, step_var.display[:MAX_TRACE_TEXT]))
                        continue
                    text = f"source {step_var.display}"
                elif index == 0:
                    text = step_var.display
                else:
                    text = f"{_VIA_TEXT.get(via, '')}{step_var.display}"
                steps.append(TraceStep(step_var.func, address, text[:MAX_TRACE_TEXT]))
            sink = f"{_site_target(alert)} argument {position}" if alert.site.kind == "call" else f"{alert.site.kind}"
            steps.append(TraceStep(alert.site.func, alert.site.address, sink[:MAX_TRACE_TEXT]))
            truncated = cut
            if len(steps) > MAX_TRACE_STEPS:
                steps = steps[:1] + steps[-(MAX_TRACE_STEPS - 1) :]
                truncated = True
            return Trace(label.name, tuple(steps), truncated)
    return None


def analyze(
    program: Program,
    rules: RuleSet,
    manual_sources: Iterable[ManualSource] = (),
    *,
    manual_sinks: Iterable[ManualSink] = (),
    budget: Budget | None = None,
    unknown_calls: str = "propagate",
    cancel: Callable[[], bool] | None = None,
    priority: Iterable[int] = (),
    traces: bool = True,
    unknown_writes: bool = False,
) -> Analysis:
    """Seed ``program`` with ``rules``, propagate, check the sinks and trace each alert back to its sources.

    ``unknown_writes``: calls to unanalysed code pass the labels of all their
    arguments to the memory they write (see :func:`~.rules.seed`).
    """
    seeds = seed(program, rules, manual_sources, unknown_writes=unknown_writes)
    sinks: list[SinkRule] = list(rules.sinks)
    for item in manual_sinks:
        if not isinstance(item, ManualSink):
            raise ModelError(f"manual sinks must be ManualSink objects, not {type(item).__name__}")
        sinks.append(item.rule())
    engine = PropagationEngine(
        program.defs,
        seeds.initial_labels,
        functions=program.functions,
        call_sites=program.call_sites,
        flows=seeds.flows,
        filters=seeds.filters,
        opaque=seeds.opaque,
        priority=priority,
        contents=program.contents,
        budget=budget,
        unknown_calls=unknown_calls,
        cancel=cancel,
        trace=traces,
    )
    labels = engine.propagate()
    alerts = check_sinks(labels, program.call_sites, sinks)
    stats = engine.stats
    untraced_alerts = untraced_labels = 0
    if traces and stats.reason != "cancelled":
        traced = []
        for number, alert in enumerate(alerts):
            if stats.reason != "cancelled" and number < MAX_TRACED_ALERTS and cancel is not None and cancel():
                # A Cancel while tracing: the result is marked cancelled (and incomplete), never passed off as whole.
                stats = dataclasses.replace(stats, complete=False, reason="cancelled")
            if number >= MAX_TRACED_ALERTS or stats.reason == "cancelled":
                if stats.reason != "cancelled":
                    untraced_alerts += 1
                traced.append(alert)
                continue
            untraced_labels += max(0, len(alert.labels_at_site) - MAX_TRACES_PER_ALERT)
            found = []
            for label in alert.labels_at_site.sorted()[:MAX_TRACES_PER_ALERT]:
                trace = _trace(engine, program, seeds, alert, label, labels)
                if trace is not None:
                    found.append(trace)
            traced.append(SinkAlert(alert.site, alert.rule, alert.labels_at_site, alert.param_labels, tuple(found)))
        alerts = traced
    return Analysis(
        program, rules, seeds, types.MappingProxyType(labels), tuple(alerts), stats, untraced_alerts, untraced_labels
    )


def cap_alerts(alerts: Iterable[SinkAlert], limit: int | None = None) -> tuple[tuple[SinkAlert, ...], int]:
    """At most ``limit`` alerts (default :data:`~.snapshot.MAX_SNAPSHOT_ALERTS`), and how many were dropped.

    The most severe alerts are kept (earlier ones first among equals, as
    :func:`~.snapshot.fit_snapshot` ranks them), in their original order.
    """
    limit = check_int(MAX_SNAPSHOT_ALERTS if limit is None else limit, "limit", maximum=10**9)
    items = list(alerts)
    for item in items:
        if not isinstance(item, SinkAlert):
            raise ModelError(f"alerts must contain SinkAlert objects, not {type(item).__name__}")
    if len(items) <= limit:
        return tuple(items), 0
    ranked = sorted(range(len(items)), key=lambda index: (-severity_rank(items[index].rule.severity), index))
    return tuple(items[index] for index in sorted(ranked[:limit])), len(items) - limit


def labeled_variables(analysis: Analysis, *, limit: int) -> tuple[tuple[LabeledVar, ...], bool]:
    """Variables with at least one label (sorted), at most ``limit``; and whether some were cut."""
    limit = check_int(limit, "limit", maximum=10**9)
    result = []
    for var, labels in analysis.labels.items():
        if not labels:
            continue
        if len(result) >= limit:
            return tuple(result), True
        definition = analysis.program.defs.get(var)
        result.append(LabeledVar(var, None if definition is None else definition.address, labels))
    return tuple(result), False


def preferred_label(labels: Iterable[Label], rules: RuleSet) -> Label | None:
    """The label whose color is shown when several meet: the earliest in the rule set."""
    best = None
    best_key: tuple[Any, ...] | None = None
    for label in labels:
        key = (rules.priority(label), label.name, label.color)
        if best_key is None or key < best_key:
            best, best_key = label, key
    return best


def label_highlight(label: Label) -> HighlightSpec:
    if label.color.startswith("#"):
        red, green, blue = (int(label.color[i : i + 2], 16) for i in (1, 3, 5))
        return HighlightSpec(style="custom", red=red, green=green, blue=blue)
    return HighlightSpec(style="standard", color=label.color)


def comment_for_alerts(alerts: Iterable[SinkAlert]) -> str:
    """One line per alert, for the comment at the call site: severity, sink, labeled arguments, origin."""
    lines = []
    for alert in alerts:
        target = _site_target(alert)
        sink = f"{target} ({alert.rule.name})" if alert.rule.name else target
        parts = "; ".join(f"arg {position} <- {', '.join(labels.names())}" for position, labels in alert.param_labels)
        if not parts or alert.site.kind != "call":
            parts = ", ".join(alert.labels_at_site.names())
        origins = alert.origins()
        origin = ""
        if origins:
            shown = []
            for step in origins[:2]:
                shown.append(f"{step.text} @ {step.address:#x}" if step.address is not None else step.text)
            more = f" and {len(origins) - 2} more" if len(origins) > 2 else ""
            origin = f" [from {'; '.join(shown)}{more}]"
        lines.append(f"{COMMENT_PREFIX} {alert.rule.severity} sink {sink}: {parts}{origin}")
    text = "\n".join(lines)
    if len(text) > MAX_ALERT_COMMENT:
        text = text[: MAX_ALERT_COMMENT - 3] + "..."
    return text


@dataclass(frozen=True)
class PlannedAnnotation:
    """What the plugin wants at one instruction of one function."""

    address: int
    function: int
    comment: str | None = None
    highlight: HighlightSpec | None = None
    tag: str | None = None


def plan_annotations(
    analysis: Analysis,
    variables: Iterable[LabeledVar],
    *,
    comments: bool = True,
    highlights: bool = True,
    tags: bool = False,
    max_annotations: int = MAX_SNAPSHOT_ANNOTATIONS,
) -> tuple[tuple[PlannedAnnotation, ...], bool]:
    """Comments (and tags) at alert sites and highlights where labeled variables are defined.

    A highlight uses the color of the preferred label among the labels defined
    at that instruction (and, at an alert site, the alert's labels).  Returns
    the plan sorted by (function, address) and whether ``max_annotations`` cut it.
    """
    max_annotations = check_int(max_annotations, "max_annotations", maximum=MAX_SNAPSHOT_ANNOTATIONS)
    colors: dict[tuple[int, int], set[Label]] = {}
    site_alerts: dict[tuple[int, int], list[SinkAlert]] = {}
    if highlights:
        for item in variables:
            if not isinstance(item, LabeledVar):
                raise ModelError(f"variables must contain LabeledVar objects, not {type(item).__name__}")
            if item.address is not None:
                colors.setdefault((item.var.func, item.address), set()).update(item.labels)
    for alert in analysis.alerts:
        key = (alert.site.func, alert.site.address)
        if comments or tags:
            site_alerts.setdefault(key, []).append(alert)
        if highlights:
            colors.setdefault(key, set()).update(alert.labels_at_site)
    planned = []
    truncated = False
    for key in sorted(set(colors) | set(site_alerts)):
        text = comment_for_alerts(site_alerts[key]) if key in site_alerts else None
        comment = text if comments else None
        tag = text if tags else None
        label = preferred_label(colors.get(key, ()), analysis.rules)
        highlight = label_highlight(label) if label is not None else None
        if comment is None and highlight is None and tag is None:
            continue
        if len(planned) >= max_annotations:
            truncated = True
            break
        planned.append(PlannedAnnotation(key[1], key[0], comment, highlight, tag))
    return tuple(planned), truncated


def list_text(items: Iterable[str], *, limit: int = 10) -> str:
    """``a, b, c and 4 more`` (at most ``limit`` items, capped to fit a snapshot statistic)."""
    values = list(items)
    shown = ", ".join(values[:limit])
    if len(values) > limit:
        shown += f" and {len(values) - limit} more"
    return shown[:MAX_STAT_TEXT]


def build_snapshot(
    analysis: Analysis,
    variables: tuple[LabeledVar, ...],
    variables_truncated: bool,
    annotations: Iterable[Annotation],
    extra_stats: Mapping[str, Any] | None = None,
) -> Snapshot:
    """The :class:`~.snapshot.Snapshot` of a run, with ``extra_stats`` merged into the statistics."""
    labels = list(analysis.rules.labels)
    known = set(labels)
    extra = sorted({label for item in variables for label in item.labels} - known)
    stats: dict[str, Any] = dict(analysis.stats.as_dict())
    stats["alerts"] = len(analysis.alerts)
    stats["labeled_variables"] = len(variables)
    stats["flows"] = len(analysis.seeds.flows)
    stats["flows_truncated"] = analysis.seeds.flows_truncated
    stats["grown_contexts"] = analysis.stats.grown_contexts
    if analysis.untraced_alerts:
        stats["untraced_alerts"] = analysis.untraced_alerts
    if analysis.untraced_labels:
        stats["untraced_labels"] = analysis.untraced_labels
    if analysis.stats.dropped_provenance:
        stats["dropped_provenance"] = analysis.stats.dropped_provenance
    stats["unmatched_manual_sources"] = len(analysis.seeds.unmatched_manual)
    stats["unknown_manual_labels"] = len(analysis.seeds.unknown_manual_labels)
    if analysis.seeds.unmatched_manual:
        stats["unmatched_manual_detail"] = list_text(
            f"{source.address:#x} ({source.label}, {source.target}{'' if source.index is None else ' ' + str(source.index)})"
            for source in analysis.seeds.unmatched_manual
        )
    if analysis.seeds.unknown_manual_labels:
        stats["unknown_manual_label_names"] = list_text(analysis.seeds.unknown_manual_labels)
    if extra_stats:
        stats.update(extra_stats)
    return Snapshot(
        labels=tuple(labels + extra),
        variables=tuple(variables),
        alerts=analysis.alerts,
        annotations=tuple(annotations),
        stats=tuple(stats.items()),
        variables_truncated=bool(variables_truncated),
    )
