"""Markdown and JSON reports of sink alerts (and reading the JSON back).

``from_json(to_json(alerts)) == alerts`` for every list of alerts.  Text that
comes from the binary (symbol and variable names) is escaped before it is put
into Markdown, so a hostile symbol name cannot inject markup.  With
``links=True`` addresses become ``binaryninja://?expr=`` links, which navigate
when clicked in a Binary Ninja report view.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from .errors import DataflowError, ModelError, ParseError
from .jsonutil import (
    child,
    dump_json,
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
    MAX_ARG_VARS,
    MAX_ARGS,
    MAX_INDEX,
    MAX_NAME_LENGTH,
    MAX_OUTPUTS,
    MAX_VERSION,
    SITE_KINDS,
    CallSite,
    Label,
    LabelSet,
    SSAVar,
    check_int,
    check_text,
    short_repr,
)
from .patterns import MAX_PATTERN_LENGTH
from .sinks import (
    MAX_TRACE_STEPS,
    MAX_TRACE_TEXT,
    MAX_TRACES,
    SEVERITIES,
    SinkAlert,
    SinkRule,
    Trace,
    TraceStep,
    format_positions,
    positions_from_json,
    severity_rank,
)

__all__ = [
    "ALERTS_FORMAT",
    "LINK_PREFIX",
    "MAX_ALERTS",
    "MAX_ALERTS_BYTES",
    "alert_from_dict",
    "alert_to_dict",
    "escape_markdown",
    "from_json",
    "label_from_dict",
    "label_to_dict",
    "labels_from_list",
    "render_location",
    "severity_order",
    "to_json",
    "to_markdown",
    "trace_text",
]

ALERTS_FORMAT = "dataflow-labels-alerts"
FORMAT_VERSION = 1
MAX_ALERTS = 100_000
MAX_ALERTS_BYTES = 64 << 20
MAX_LABELS_PER_ALERT = 256
LINK_PREFIX = "binaryninja://?expr="
MAX_ORIGINS_SHOWN = 3
MAX_CONTEXT_TEXT = 4096
"""Longest ``binary`` field and ``rules`` text of an alerts document."""
MAX_REPORT_TRACE_CHARS = 2 << 20
"""With ``max_rows`` (the in-app report) the traces section stops after this many characters."""

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u2028\u2029]")
# Escaped text never starts a line (line breaks become spaces), so ``#``, ``-``,
# ``+`` and digits cannot open headings or lists and are left alone; with ``[``
# and ``]`` escaped, parentheses and braces cannot form links either.  ``:``
# and ``@`` are escaped too (an escaped ASCII punctuation character is literal
# text), which breaks the triggers of URL and e-mail autolinks
# (``https://...``, ``user@host``), and so is the dot after ``www``.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>!|~^$:@])")
_WWW = re.compile(r"(?i)(www)\\?\.")


def escape_markdown(text: Any, *, limit: int = 200) -> str:
    """``text`` as inert Markdown: control characters removed, markup and autolink triggers escaped, length capped."""
    value = str(text)
    if len(value) > limit:
        value = value[: max(limit - 3, 0)] + "..."
    value = _CONTROL.sub(" ", value)
    value = value.replace("&", "&amp;")
    value = _MARKDOWN_SPECIAL.sub(r"\\\1", value)
    return _WWW.sub(r"\1\\.", value)


def _address(value: int, links: bool) -> str:
    text = f"{int(value):#x}"
    return f"[{text}]({LINK_PREFIX}{text})" if links else text


# ------------------------------------------------------------- dictionaries


def label_to_dict(label: Label) -> dict[str, str]:
    return {"name": label.name, "color": label.color}


def label_from_dict(value: Any, path: str) -> Label:
    obj = expect_object(value, path, required=("name", "color"))
    name = expect_str(obj["name"], child(path, "name"), max_length=64)
    color = expect_str(obj["color"], child(path, "color"), max_length=16)
    return _build(Label, path, name, color)


def labels_from_list(value: Any, path: str) -> LabelSet:
    items = expect_list(value, path, max_items=MAX_LABELS_PER_ALERT)
    return _build(LabelSet, path, [label_from_dict(item, child(path, i)) for i, item in enumerate(items)])


def _build(factory: Any, path: str, *args: Any, **kwargs: Any) -> Any:
    try:
        return factory(*args, **kwargs)
    except DataflowError as exc:
        raise ParseError(str(exc), path) from None


def _var_to_list(var: SSAVar) -> list[Any]:
    return [var.name, var.version]


def _var_from_list(value: Any, path: str, func: int) -> SSAVar:
    items = expect_list(value, path, max_items=2, min_items=2)
    name = expect_str(items[0], child(path, 0), max_length=MAX_NAME_LENGTH)
    version = expect_int(items[1], child(path, 1), minimum=0, maximum=MAX_VERSION)
    return _build(SSAVar, path, func, name, version)


def _groups_from(value: Any, path: str, func: int) -> tuple[tuple[SSAVar, ...], ...]:
    groups = []
    for i, group in enumerate(expect_list(value, path, max_items=MAX_ARGS)):
        group_path = child(path, i)
        items = expect_list(group, group_path, max_items=MAX_ARG_VARS)
        groups.append(tuple(_var_from_list(item, child(group_path, j), func) for j, item in enumerate(items)))
    return tuple(groups)


def _site_to_dict(site: CallSite) -> dict[str, Any]:
    result = {
        "function": format_address(site.func),
        "address": format_address(site.address),
        "callee": None if site.callee is None else format_address(site.callee),
        "callee_name": site.callee_name,
        "args": [[_var_to_list(var) for var in group] for group in site.args],
        "outputs": [_var_to_list(var) for var in site.outputs],
        "memory_out": None if site.memory_out is None else _var_to_list(site.memory_out),
    }
    if site.writes:
        result["writes"] = [[_var_to_list(var) for var in group] for group in site.writes]
    if site.kind != "call":
        result["kind"] = site.kind
    return result


def _site_from_dict(value: Any, path: str) -> CallSite:
    obj = expect_object(
        value,
        path,
        required=("function", "address", "callee", "callee_name", "args", "outputs", "memory_out"),
        optional=("writes", "kind"),
    )
    func = expect_address(obj["function"], child(path, "function"))
    address = expect_address(obj["address"], child(path, "address"))
    callee = expect_optional_address(obj["callee"], child(path, "callee"))
    name = expect_str(obj["callee_name"], child(path, "callee_name"), max_length=MAX_NAME_LENGTH, allow_empty=True)
    args = _groups_from(obj["args"], child(path, "args"), func)
    outputs_path = child(path, "outputs")
    outputs = tuple(
        _var_from_list(item, child(outputs_path, i), func)
        for i, item in enumerate(expect_list(obj["outputs"], outputs_path, max_items=MAX_OUTPUTS))
    )
    memory = obj["memory_out"]
    memory_out = None if memory is None else _var_from_list(memory, child(path, "memory_out"), func)
    writes = _groups_from(obj.get("writes", []), child(path, "writes"), func)
    kind = expect_str(obj.get("kind", "call"), child(path, "kind"), max_length=32)
    if kind not in SITE_KINDS:
        raise ParseError(f"unknown call site kind {kind!r}", child(path, "kind"))
    return _build(CallSite, path, func, address, callee, name, args, outputs, memory_out, writes, kind)


def _rule_to_dict(rule: SinkRule) -> dict[str, Any]:
    result: dict[str, Any] = {
        "function": rule.func_name_pattern,
        "params": format_positions(rule.param_indices, rule.params_from),
        "severity": rule.severity,
        "labels": list(rule.labels),
        "name": rule.name,
    }
    if rule.kind != "call":
        result["kind"] = rule.kind
    if rule.address is not None:
        result["address"] = format_address(rule.address)
    return result


def _rule_from_dict(value: Any, path: str) -> SinkRule:
    obj = expect_object(value, path, required=("function", "params", "severity", "labels", "name"), optional=("kind", "address"))
    function = expect_str(obj["function"], child(path, "function"), max_length=MAX_PATTERN_LENGTH)
    params, params_from = positions_from_json(obj["params"], child(path, "params"))
    severity = expect_str(obj["severity"], child(path, "severity"), max_length=16)
    labels_path = child(path, "labels")
    labels = tuple(
        expect_str(item, child(labels_path, i), max_length=64)
        for i, item in enumerate(expect_list(obj["labels"], labels_path, max_items=MAX_LABELS_PER_ALERT))
    )
    name = expect_str(obj["name"], child(path, "name"), max_length=128, allow_empty=True)
    kind = expect_str(obj.get("kind", "call"), child(path, "kind"), max_length=32)
    address = expect_optional_address(obj.get("address"), child(path, "address"))
    return _build(SinkRule, path, function, params, severity, labels, name, kind, params_from, address)


def _trace_to_dict(trace: Trace) -> dict[str, Any]:
    return {
        "label": trace.label,
        "truncated": trace.truncated,
        "steps": [
            {
                "function": format_address(step.func),
                "address": None if step.address is None else format_address(step.address),
                "text": step.text,
            }
            for step in trace.steps
        ],
    }


def _trace_from_dict(value: Any, path: str) -> Trace:
    obj = expect_object(value, path, required=("label", "truncated", "steps"))
    label = expect_str(obj["label"], child(path, "label"), max_length=64)
    truncated = expect_bool(obj["truncated"], child(path, "truncated"))
    steps_path = child(path, "steps")
    steps = []
    for i, item in enumerate(expect_list(obj["steps"], steps_path, max_items=MAX_TRACE_STEPS, min_items=1)):
        step_path = child(steps_path, i)
        entry = expect_object(item, step_path, required=("function", "address", "text"))
        func = expect_address(entry["function"], child(step_path, "function"))
        address = expect_optional_address(entry["address"], child(step_path, "address"))
        text = expect_str(entry["text"], child(step_path, "text"), max_length=MAX_TRACE_TEXT)
        steps.append(_build(TraceStep, step_path, func, address, text))
    return _build(Trace, path, label, tuple(steps), truncated)


def alert_to_dict(alert: SinkAlert) -> dict[str, Any]:
    if not isinstance(alert, SinkAlert):
        raise ModelError(f"expected a SinkAlert, not {type(alert).__name__}")
    result = {
        "site": _site_to_dict(alert.site),
        "rule": _rule_to_dict(alert.rule),
        "labels": [label_to_dict(label) for label in alert.labels_at_site.sorted()],
        "params": [
            {"index": position, "labels": [label_to_dict(label) for label in labels.sorted()]}
            for position, labels in alert.param_labels
        ],
    }
    if alert.traces:
        result["trace"] = [_trace_to_dict(trace) for trace in alert.traces]
    return result


def alert_from_dict(value: Any, path: str = "$") -> SinkAlert:
    obj = expect_object(value, path, required=("site", "rule", "labels", "params"), optional=("trace", "function_name"))
    site = _site_from_dict(obj["site"], child(path, "site"))
    rule = _rule_from_dict(obj["rule"], child(path, "rule"))
    labels = labels_from_list(obj["labels"], child(path, "labels"))
    params_path = child(path, "params")
    pairs = []
    for i, item in enumerate(expect_list(obj["params"], params_path, max_items=MAX_ARGS)):
        item_path = child(params_path, i)
        entry = expect_object(item, item_path, required=("index", "labels"))
        position = expect_int(entry["index"], child(item_path, "index"), minimum=0, maximum=MAX_INDEX)
        pairs.append((position, labels_from_list(entry["labels"], child(item_path, "labels"))))
    traces_path = child(path, "trace")
    traces = tuple(
        _trace_from_dict(item, child(traces_path, i))
        for i, item in enumerate(expect_list(obj.get("trace", []), traces_path, max_items=MAX_TRACES))
    )
    if "function_name" in obj:
        expect_str(obj["function_name"], child(path, "function_name"), max_length=MAX_NAME_LENGTH, allow_empty=True)
    return _build(SinkAlert, path, site, rule, labels, tuple(pairs), traces)


def _check_alerts(alerts: Any) -> list[SinkAlert]:
    if isinstance(alerts, (str, bytes)) or not isinstance(alerts, Iterable):
        raise ModelError(f"alerts must be an iterable of SinkAlert, not {type(alerts).__name__}")
    result = []
    for alert in alerts:
        if not isinstance(alert, SinkAlert):
            raise ModelError(f"alerts must contain SinkAlert objects, not {type(alert).__name__}")
        result.append(alert)
    return result


# --------------------------------------------------------------------- JSON


def _context(binary: Mapping[str, Any] | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in (binary or {}).items():
        if key not in ("name", "sha256", "path") or not isinstance(value, str):
            raise ModelError("binary context takes text 'name', 'path' and 'sha256' fields")
        # The limits from_json applies, so every document to_json writes can be read back.
        result[key] = check_text(value, f"binary {key}", max_length=MAX_CONTEXT_TEXT, allow_empty=True)
    return result


_SETTING_KEY = re.compile(r"[a-z][a-z0-9_]{0,63}")
MAX_SETTINGS = 64
MAX_SETTING_TEXT = 4096


def _settings(settings: Mapping[str, Any] | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if settings is None:
        return result
    if not isinstance(settings, Mapping) or len(settings) > MAX_SETTINGS:
        raise ModelError(f"settings must be a mapping of at most {MAX_SETTINGS} entries")
    for key, value in settings.items():
        if not isinstance(key, str) or not _SETTING_KEY.fullmatch(key):
            raise ModelError(f"invalid setting name {short_repr(key)}")
        if isinstance(value, bool):
            result[key] = value
        elif isinstance(value, int):
            result[key] = check_int(value, f"setting {key}", maximum=(1 << 63) - 1)
        elif isinstance(value, str):
            result[key] = check_text(value, f"setting {key}", max_length=MAX_SETTING_TEXT, allow_empty=True)
        else:
            raise ModelError(f"setting {key} must be a boolean, an integer or a string")
    return result


def to_json(
    alerts: Iterable[SinkAlert],
    *,
    binary: Mapping[str, Any] | None = None,
    rules: str | None = None,
    names: Mapping[int, str] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> str:
    """Canonical JSON document listing ``alerts`` in the given order.

    ``binary`` (``name``/``path``/``sha256``), ``rules`` (where the rules
    came from) and ``settings`` (the analysis settings of the run: names
    such as ``track_memory`` with boolean, integer or text values) identify
    the run; ``names`` adds the caller's ``function_name`` to each alert.
    :func:`from_json` reads these fields but returns only the alerts.
    """
    items = _check_alerts(alerts)
    if len(items) > MAX_ALERTS:
        raise ModelError(f"more than {MAX_ALERTS} alerts")
    document: dict[str, Any] = {"format": ALERTS_FORMAT, "version": FORMAT_VERSION}
    context = _context(binary)
    if context:
        document["binary"] = context
    if rules is not None:
        document["rules"] = check_text(str(rules), "rules", max_length=MAX_CONTEXT_TEXT, allow_empty=True)
    recorded = _settings(settings)
    if recorded:
        document["settings"] = recorded
    entries = []
    for alert in items:
        entry = alert_to_dict(alert)
        name = names.get(alert.site.func) if names else None
        if isinstance(name, str) and name:
            entry["function_name"] = name
        entries.append(entry)
    document["alerts"] = entries
    return dump_json(document)


def from_json(data: Any) -> list[SinkAlert]:
    """Read a document written by :func:`to_json`; every problem is a :class:`ParseError`."""
    document = load_json(data, max_bytes=MAX_ALERTS_BYTES, what="alerts")
    obj = expect_object(document, "$", required=("format", "version", "alerts"), optional=("binary", "rules", "settings"))
    if obj["format"] != ALERTS_FORMAT:
        raise ParseError(f"expected format {ALERTS_FORMAT!r}", "$.format")
    expect_int(obj["version"], "$.version", minimum=FORMAT_VERSION, maximum=FORMAT_VERSION)
    if "binary" in obj:
        binary = expect_object(obj["binary"], "$.binary", optional=("name", "path", "sha256"))
        for key, value in binary.items():
            expect_str(value, child("$.binary", key), max_length=MAX_CONTEXT_TEXT, allow_empty=True)
    if "rules" in obj:
        expect_str(obj["rules"], "$.rules", max_length=MAX_CONTEXT_TEXT, allow_empty=True)
    if "settings" in obj:
        settings = obj["settings"]
        if not isinstance(settings, dict):
            raise ParseError("expected an object", "$.settings")
        if len(settings) > MAX_SETTINGS:
            raise ParseError(f"more than {MAX_SETTINGS} settings", "$.settings")
        for key, value in settings.items():
            path = child("$.settings", key)
            if not _SETTING_KEY.fullmatch(key):
                raise ParseError("invalid setting name", path)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                expect_int(value, path, minimum=0, maximum=(1 << 63) - 1)
            else:
                expect_str(value, path, max_length=MAX_SETTING_TEXT, allow_empty=True)
    items = expect_list(obj["alerts"], "$.alerts", max_items=MAX_ALERTS)
    return [alert_from_dict(item, child("$.alerts", i)) for i, item in enumerate(items)]


# ----------------------------------------------------------------- Markdown


def severity_order(alerts: Iterable[SinkAlert]) -> list[SinkAlert]:
    """``alerts`` most severe first, then by function and address."""
    return sorted(_check_alerts(alerts), key=lambda alert: (-severity_rank(alert.rule.severity), alert.sort_key()))


def _function_text(func: int, names: Mapping[int, str] | None, links: bool = False) -> str:
    name = names.get(func) if names else None
    if isinstance(name, str) and name:
        return f"{escape_markdown(name, limit=80)} ({_address(func, links)})"
    return _address(func, links)


def _labels_text(labels: LabelSet) -> str:
    return ", ".join(escape_markdown(label.name) for label in labels.sorted())


def _sink_text(alert: SinkAlert) -> str:
    site = alert.site
    if site.kind == "call":
        sink = escape_markdown(site.callee_name, limit=80) if site.callee_name else "(indirect)"
    else:
        sink = f"({escape_markdown(site.kind)})"
    if alert.rule.name:
        sink += f" ({escape_markdown(alert.rule.name, limit=80)})"
    return sink


def _arguments_text(alert: SinkAlert) -> str:
    if alert.site.kind != "call":
        return _labels_text(alert.labels_at_site)
    arguments = "; ".join(f"arg {position}: {_labels_text(labels)}" for position, labels in alert.param_labels)
    return arguments or _labels_text(alert.labels_at_site)


def _origin_text(alert: SinkAlert, links: bool) -> str:
    origins = alert.origins()
    if not origins:
        return "-"
    parts = []
    for step in origins[:MAX_ORIGINS_SHOWN]:
        where = f" @ {_address(step.address, links)}" if step.address is not None else ""
        parts.append(f"{escape_markdown(step.text, limit=80)}{where}")
    if len(origins) > MAX_ORIGINS_SHOWN:
        parts.append(f"{len(origins) - MAX_ORIGINS_SHOWN} more")
    return "; ".join(parts)


def _alerts_table(alerts: list[SinkAlert], names: Mapping[int, str] | None, links: bool, start: int = 1) -> list[str]:
    origins = any(alert.traces for alert in alerts)
    header = "| # | Severity | Sink | Call site | Caller | Labeled arguments |"
    rule = "| --- | --- | --- | --- | --- | --- |"
    if origins:
        header += " Origin |"
        rule += " --- |"
    lines = [header, rule]
    for number, alert in enumerate(alerts, start):
        line = (
            f"| {number} | {alert.rule.severity} | {_sink_text(alert)} | {_address(alert.site.address, links)} | "
            f"{_function_text(alert.site.func, names, links)} | {_arguments_text(alert)} |"
        )
        if origins:
            line += f" {_origin_text(alert, links)} |"
        lines.append(line)
    return lines


def trace_text(trace: Trace, *, links: bool = False) -> str:
    """One line describing ``trace``: its steps from the source to the sink."""
    parts = []
    for step in trace.steps:
        where = f" ({_address(step.address, links)})" if step.address is not None else ""
        parts.append(f"{escape_markdown(step.text, limit=120)}{where}")
    text = " → ".join(parts)
    if trace.truncated:
        text = "… → " + text
    return f"**{escape_markdown(trace.label)}:** {text}"


def _traces_section(alerts: list[SinkAlert], links: bool, start: int = 1, *, max_chars: int | None = None) -> list[str]:
    """The traces of ``alerts``; with ``max_chars`` the lines stop once that many characters are written."""
    lines: list[str] = []
    total = size = 0
    for number, alert in enumerate(alerts, start):
        for trace in alert.traces:
            total += 1
            if max_chars is not None and size >= max_chars:
                continue
            line = f"- #{number} {trace_text(trace, links=links)}"
            size += len(line) + 1
            lines.append(line)
    hidden = total - len(lines)
    if hidden:
        noun = "trace is" if hidden == 1 else "traces are"
        lines.extend(["", f"{hidden} more {noun} not listed here; the JSON export contains every trace."])
    if lines:
        lines = ["", "## Traces", "", "How each label reached the sink (source first):", ""] + lines
    return lines


def to_markdown(
    alerts: Iterable[SinkAlert],
    *,
    names: Mapping[int, str] | None = None,
    title: str = "Dataflow Labels",
    summary: Iterable[tuple[str, Any]] = (),
    label_counts: Iterable[tuple[Label, int]] = (),
    links: bool = False,
    max_rows: int | None = None,
) -> str:
    """A Markdown report: optional summary bullets, the alerts table, traces, optional label counts.

    Alerts are listed most severe first.  ``names`` maps function addresses
    to names for the "Caller" column; ``links`` makes addresses navigation
    links; ``max_rows`` caps the table (the note under it says how many
    alerts are not listed).
    """
    items = severity_order(alerts)
    lines = [f"# {escape_markdown(title, limit=120)}", ""]
    summary_items = list(summary)
    if summary_items:
        for key, value in summary_items:
            lines.append(f"- **{escape_markdown(key, limit=80)}:** {escape_markdown(value, limit=400)}")
        lines.append("")
    lines.append("## Alerts")
    lines.append("")
    if not items:
        lines.append("No sink received labeled data.")
    else:
        counts = {severity: 0 for severity in SEVERITIES}
        for alert in items:
            counts[alert.rule.severity] += 1
        parts = [f"{counts[s]} {s}" for s in reversed(SEVERITIES) if counts[s]]
        noun = "alert" if len(items) == 1 else "alerts"
        lines.append(f"{len(items)} {noun}: {', '.join(parts)}.")
        lines.append("")
        shown = items if max_rows is None else items[: max(int(max_rows), 0)]
        lines.extend(_alerts_table(shown, names, links))
        hidden = len(items) - len(shown)
        if hidden:
            noun = "alert is" if hidden == 1 else "alerts are"
            lines.extend(["", f"{hidden} more {noun} not listed here; the JSON export contains every alert."])
        if max_rows is None:
            lines.extend(_traces_section(shown, links))
        else:
            lines.extend(_traces_section(shown, links, max_chars=MAX_REPORT_TRACE_CHARS))
    counts_list = list(label_counts)
    if counts_list:
        lines.extend(["", "## Labels", "", "| Label | Color | Labeled variables |", "| --- | --- | --- |"])
        for label, count in counts_list:
            if not isinstance(label, Label):
                raise ModelError(f"label_counts must contain Label objects, not {type(label).__name__}")
            lines.append(f"| {escape_markdown(label.name)} | {escape_markdown(label.color)} | {int(count)} |")
    return "\n".join(lines) + "\n"


def _variables_table(rows: list[tuple[SSAVar, LabelSet]], names: Mapping[int, str] | None, links: bool) -> list[str]:
    lines = ["| Function | Variable | Labels |", "| --- | --- | --- |"]
    for var, labels in rows:
        lines.append(f"| {_function_text(var.func, names, links)} | {escape_markdown(var.display, limit=120)} | {_labels_text(labels)} |")
    return lines


def render_location(
    address: int,
    variables: Iterable[tuple[SSAVar, LabelSet]],
    alerts: Iterable[SinkAlert],
    *,
    names: Mapping[int, str] | None = None,
    title: str = "Dataflow Labels",
    used: Iterable[tuple[SSAVar, LabelSet]] = (),
    parameters: Iterable[tuple[SSAVar, LabelSet]] = (),
    links: bool = False,
) -> str:
    """Markdown listing the labeled variables defined and used at ``address``, its parameters and alerts."""
    items = severity_order(alerts)
    defined = list(variables)
    read = list(used)
    params = list(parameters)
    lines = [f"# {escape_markdown(title, limit=120)} at {int(address):#x}", ""]
    if not defined and not read and not params:
        lines.extend(["No labeled variable is defined or used at this address in the last run.", ""])
    for heading, rows in (("Defined here", defined), ("Used here", read), ("Parameters of this function", params)):
        if rows:
            lines.extend([f"## {heading}", ""])
            lines.extend(_variables_table(rows, names, links))
            lines.append("")
    if items:
        lines.extend(["## Alerts", ""])
        lines.extend(_alerts_table(items, names, links))
        lines.extend(_traces_section(items, links))
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
