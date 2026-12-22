"""Binary Ninja registration for Dataflow Labels: settings, commands and the background run."""

from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib
import json
import os
import stat as _stat
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Callable

import binaryninja as bn

from . import bn_adapter as adapter
from .core.analysis import (
    MAX_TRACED_ALERTS,
    MAX_TRACES_PER_ALERT,
    analyze,
    build_snapshot,
    cap_alerts,
    labeled_variables,
    plan_annotations,
)
from .core.engine import UNKNOWN_CALL_POLICIES, Budget
from .core.errors import DataflowError, NewerFormatError
from .core.reporter import escape_markdown, render_location, to_json, to_markdown
from .core.rules import (
    MAX_RULES_BYTES,
    ManualSink,
    ManualSource,
    RuleSet,
    default_rules,
    dump_manual_sinks,
    dump_manual_sources,
    dump_rules,
    parse_rules,
)
from .core.sinks import SEVERITIES
from .core.snapshot import FORMAT_VERSION as SNAPSHOT_VERSION
from .core.snapshot import MAX_SNAPSHOT_BYTES, MAX_SNAPSHOT_VARIABLES, SNAPSHOT_FORMAT, Snapshot

__all__ = ["register", "render_report", "run_propagation"]

TITLE = "Dataflow Labels"
MENU = "Dataflow Labels\\"
SETTINGS_GROUP = "dataflow_labels"
SETTING_RULES_FILE = "dataflow_labels.rulesFile"
SETTING_COMMENTS = "dataflow_labels.addComments"
SETTING_HIGHLIGHTS = "dataflow_labels.highlightInstructions"
SETTING_TAGS = "dataflow_labels.addTags"
SETTING_TRACK_MEMORY = "dataflow_labels.trackMemory"
SETTING_ADDRESS_TAINT = "dataflow_labels.addressTaint"
SETTING_UNKNOWN_CALLS = "dataflow_labels.unknownCalls"
SETTING_UNKNOWN_WRITES = "dataflow_labels.unknownCallWrites"
SETTING_MAX_FUNCTIONS = "dataflow_labels.maxFunctions"
SETTING_MAX_ITERATIONS = "dataflow_labels.maxIterations"
SETTING_MAX_VARIABLES = "dataflow_labels.maxVariables"
SETTING_MAX_CONTEXTS = "dataflow_labels.maxContexts"
REPORT_ROWS = 2000
"""The in-app report lists at most this many alerts (the exports have all of them)."""

SETTINGS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        SETTING_RULES_FILE,
        {
            "title": "Rules File",
            "type": "string",
            "default": "",
            "description": "JSON rules file used by views that have no rules of their own. "
            "Leave empty to use the built-in rules.",
            "uiSelectionAction": "file",
        },
    ),
    (
        SETTING_COMMENTS,
        {
            "title": "Comment Sink Calls",
            "type": "boolean",
            "default": True,
            "description": "Add a comment at every call where labeled data reaches a sink, "
            "naming the labels and where they came from.",
        },
    ),
    (
        SETTING_HIGHLIGHTS,
        {
            "title": "Highlight Labeled Instructions",
            "type": "boolean",
            "default": True,
            "description": "Highlight the instructions that define labeled variables (and the calls "
            "that fill labeled buffers), in the color of their label.",
        },
    ),
    (
        SETTING_TAGS,
        {
            "title": "Tag Alert Sites",
            "type": "boolean",
            "default": True,
            "description": "Add a 'Dataflow Labels' tag at every alert site, so the alerts can be "
            "browsed in the Tags sidebar. Clear Results and the next run remove them.",
        },
    ),
    (
        SETTING_TRACK_MEMORY,
        {
            "title": "Track Labels Through Aliased Memory",
            "type": "boolean",
            "default": False,
            "description": "Buffers filled by calls, address-taken locals and globals are always tracked. "
            "With this on, memory reached through pointers of unknown origin (parameters, call results, "
            "loaded pointers) is also modelled as one abstract value per MLIL SSA memory version, so data "
            "stored through one such pointer reaches loads through another. Finds more flows and reports "
            "more false positives.",
        },
    ),
    (
        SETTING_ADDRESS_TAINT,
        {
            "title": "Propagate Through Addresses",
            "type": "boolean",
            "default": True,
            "description": "A value loaded through a labeled pointer or index gets the labels "
            "of that pointer or index.",
        },
    ),
    (
        SETTING_UNKNOWN_CALLS,
        {
            "title": "Calls to Unanalyzed Code",
            "type": "string",
            "default": "propagate",
            "enum": list(UNKNOWN_CALL_POLICIES),
            "enumDescriptions": [
                "The result of a call to an import or unanalyzed function gets the labels of all its arguments.",
                "The result of such a call gets only the labels that rules give it.",
            ],
            "description": "What a call to code without MLIL (imports, unanalyzed functions) does with labels.",
        },
    ),
    (
        SETTING_UNKNOWN_WRITES,
        {
            "title": "Unanalyzed Calls Write Through Pointers",
            "type": "boolean",
            "default": False,
            "description": "A call to an import or unanalyzed function that no propagator or source rule describes "
            "writes the memory its pointer arguments point to (except parameters declared as pointers to const), "
            "with the labels of all its arguments, so custom_copy(&dst, &src) labels dst. Finds more flows and "
            "reports more false positives.",
        },
    ),
    (
        SETTING_MAX_FUNCTIONS,
        {
            "title": "Maximum Functions",
            "type": "number",
            "default": 5000,
            "minValue": 1,
            "maxValue": 1000000,
            "description": "Analyze at most this many functions. When the binary has more, the functions "
            "closest in the call graph to calls of sources and sinks are kept; the report names the "
            "source and sink callers that were left out.",
        },
    ),
    (
        SETTING_MAX_ITERATIONS,
        {
            "title": "Maximum Iterations",
            "type": "number",
            "default": 5000000,
            "minValue": 1000,
            "maxValue": 1000000000,
            "description": "Stop propagating after this many evaluations. A stopped run reports a subset "
            "of the labels a complete run would find: nothing extra, but some may be missing.",
        },
    ),
    (
        SETTING_MAX_VARIABLES,
        {
            "title": "Maximum Variables",
            "type": "number",
            "default": 2000000,
            "minValue": 1000,
            "maxValue": 100000000,
            "description": "Functions are admitted (closest to sources and sinks first) while their SSA "
            "variables fit in this budget; calls to the others are treated as calls to unanalyzed code.",
        },
    ),
    (
        SETTING_MAX_CONTEXTS,
        {
            "title": "Contexts per Function",
            "type": "number",
            "default": 8,
            "minValue": 1,
            "maxValue": 256,
            "description": "Distinct calling contexts (labels per parameter) summarized per function "
            "before further contexts are merged.",
        },
    ),
)

_REASONS = {
    "max_iterations": f"stopped at the Maximum Iterations limit ({SETTING_MAX_ITERATIONS})",
    "max_vars": f"some functions did not fit the Maximum Variables budget ({SETTING_MAX_VARIABLES})",
    "cancelled": "cancelled",
}

_REGISTERED = False
_BUSY: set[Any] = set()
_BUSY_LOCK = threading.Lock()


# ------------------------------------------------------------------- helpers


def _ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def _on_main_thread(func: Callable[[], Any]) -> None:
    runner = getattr(bn, "execute_on_main_thread", None)
    if _ui_enabled() and callable(runner):
        runner(func)
    else:
        func()


def _message(text: str, *, error: bool = False) -> None:
    """Log ``text`` and, with a UI, show it in a message box."""
    if error:
        adapter.log_error(text)
    else:
        adapter.log_info(text)
    if _ui_enabled():
        icon = bn.MessageBoxIcon.ErrorIcon if error else bn.MessageBoxIcon.InformationIcon
        _on_main_thread(lambda: bn.show_message_box(TITLE, text, bn.MessageBoxButtonSet.OKButtonSet, icon))


def _confirm(text: str, *, default: bool = False) -> bool:
    """Ask a yes/no question (headless: ``default``)."""
    if not _ui_enabled():
        adapter.log_info(f"{text} (no UI: {'yes' if default else 'no'})")
        return default
    try:
        answer = bn.show_message_box(TITLE, text, bn.MessageBoxButtonSet.YesNoButtonSet, bn.MessageBoxIcon.QuestionIcon)
    except Exception:
        return default
    return answer == bn.MessageBoxButtonResult.YesButton


def _choose(prompt: str, choices: list[str]) -> int | None:
    """``bn.get_choice_input`` with the result checked; None when cancelled."""
    safe = [choice.encode("ascii", "replace").decode("ascii") for choice in choices]
    answer = bn.get_choice_input(prompt, TITLE, safe)
    if answer is None or isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < len(choices):
        return None
    return answer


def _show_report(title: str, markdown: str, plaintext: str | None = None) -> None:
    if _ui_enabled():
        bn.show_markdown_report(title, markdown, plaintext if plaintext is not None else markdown)
    else:
        adapter.log_info(plaintext if plaintext is not None else markdown)


def _settings() -> Any:
    return bn.Settings()


def _bool_setting(view: Any, key: str, default: bool) -> bool:
    try:
        return bool(_settings().get_bool(key, view))
    except Exception:
        return default


def _int_setting(view: Any, key: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(_settings().get_integer(key, view))
    except Exception:
        value = default
    return min(max(value, minimum), maximum)


def _string_setting(view: Any, key: str, default: str) -> str:
    try:
        value = _settings().get_string(key, view)
    except Exception:
        return default
    return value if isinstance(value, str) else default


def _view_key(view: Any) -> Any:
    file = getattr(view, "file", None)
    session = getattr(file, "session_id", None)
    if isinstance(session, int) and not isinstance(session, bool):
        return ("session", session)
    return ("object", id(file if file is not None else view))


def _acquire(view: Any) -> bool:
    key = _view_key(view)
    with _BUSY_LOCK:
        if key in _BUSY:
            return False
        _BUSY.add(key)
        return True


def _release(view: Any) -> None:
    with _BUSY_LOCK:
        _BUSY.discard(_view_key(view))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _was(count: int) -> str:
    return "was" if count == 1 else "were"


def _text_path(path: Any) -> str:
    if isinstance(path, bytes):
        path = path.decode("utf-8", "replace")
    return path if isinstance(path, str) else ""


def _read_file(path: str, limit: int) -> bytes:
    """At most ``limit`` bytes of the regular file ``path``.

    The path comes from a setting or from a database someone else may have
    made: a FIFO or a terminal would block the UI thread, so the file is opened
    without blocking and must be a regular file (checked on the open handle).
    """
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise DataflowError(f"cannot read {path}: {exc.strerror or exc}") from None
    try:
        regular = _stat.S_ISREG(os.fstat(descriptor).st_mode)
    except OSError as exc:
        os.close(descriptor)
        raise DataflowError(f"cannot read {path}: {exc.strerror or exc}") from None
    if not regular:
        os.close(descriptor)
        raise DataflowError(f"{path} is not a regular file")
    try:
        with os.fdopen(descriptor, "rb") as handle:
            data = handle.read(limit + 1)
    except OSError as exc:
        raise DataflowError(f"cannot read {path}: {exc.strerror or exc}") from None
    if len(data) > limit:
        raise DataflowError(f"{path} is larger than {limit} bytes")
    return data


def _write_text(path: str, text: str) -> None:
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except OSError as exc:
        raise DataflowError(f"cannot write {path}: {exc.strerror or exc}") from None


def _link(address: int, links: bool = True) -> str:
    return f"[{address:#x}](binaryninja://?expr={address:#x})" if links else f"{address:#x}"


# --------------------------------------------------------------------- rules


@dataclass(frozen=True)
class ActiveRules:
    rules: RuleSet
    origin: str


def _stored_origin(view: Any) -> str:
    raw = adapter.load_rules_origin(view)
    if not raw:
        return "rules stored in this view"
    try:
        document = json.loads(raw)
        path, loaded = document["path"], document["loaded"]
        if isinstance(path, str) and isinstance(loaded, str):
            return f"rules loaded from {path} on {loaded} (stored copy)"
    except Exception:
        pass
    return "rules stored in this view"


def _stored_path(view: Any) -> str:
    try:
        path = json.loads(adapter.load_rules_origin(view) or "{}").get("path", "")
    except Exception:
        return ""
    return path if isinstance(path, str) else ""


def _global_rules(view: Any) -> ActiveRules:
    path = _string_setting(view, SETTING_RULES_FILE, "").strip()
    if path:
        try:
            return ActiveRules(parse_rules(_read_file(path, MAX_RULES_BYTES)), f"rules file {path}")
        except DataflowError as exc:
            raise DataflowError(f"the rules file {path} is invalid: {exc}") from None
    return ActiveRules(default_rules(), "built-in rules")


def active_rules(view: Any) -> ActiveRules:
    """The view's own rules, else the rules file from the settings, else the built-in rules."""
    try:
        text = adapter.load_view_rules(view)
        if text is not None:
            return ActiveRules(parse_rules(text), _stored_origin(view))
    except DataflowError as exc:
        raise DataflowError(f"the rules stored in this view are invalid: {exc}") from None
    return _global_rules(view)


def _manual_sources(view: Any) -> tuple[ManualSource, ...]:
    try:
        return adapter.load_manual_sources(view)
    except DataflowError as exc:
        raise DataflowError(
            f"the manual sources stored in this view are unreadable ({exc}); use 'Clear Manual Sources...'"
        ) from None


def _manual_sinks(view: Any) -> tuple[ManualSink, ...]:
    try:
        return adapter.load_manual_sinks(view)
    except DataflowError as exc:
        raise DataflowError(f"the manual sinks stored in this view are unreadable ({exc}); use 'Clear Manual Sinks...'") from None


SETTINGS_SHOWN: tuple[tuple[str, str], ...] = (
    ("track_memory", "trackMemory"),
    ("address_taint", "addressTaint"),
    ("unknown_calls", "unknownCalls"),
    ("unknown_writes", "unknownCallWrites"),
    ("max_functions", "maxFunctions"),
    ("max_iterations", "maxIterations"),
    ("max_variables", "maxVariables"),
    ("max_contexts", "maxContexts"),
)
"""The analysis settings a run records (``setting_<key>`` statistics), with the names the report shows."""


def _analysis_settings(view: Any) -> dict[str, Any]:
    """The analysis settings in effect for ``view`` (the values a run uses)."""
    unknown = _string_setting(view, SETTING_UNKNOWN_CALLS, "propagate")
    return {
        "track_memory": _bool_setting(view, SETTING_TRACK_MEMORY, False),
        "address_taint": _bool_setting(view, SETTING_ADDRESS_TAINT, True),
        "unknown_calls": unknown if unknown in UNKNOWN_CALL_POLICIES else "propagate",
        "unknown_writes": _bool_setting(view, SETTING_UNKNOWN_WRITES, False),
        "max_functions": _int_setting(view, SETTING_MAX_FUNCTIONS, 5000, 1, 1_000_000),
        "max_iterations": _int_setting(view, SETTING_MAX_ITERATIONS, 5_000_000, 1000, 1_000_000_000),
        "max_variables": _int_setting(view, SETTING_MAX_VARIABLES, 2_000_000, 1000, 100_000_000),
        "max_contexts": _int_setting(view, SETTING_MAX_CONTEXTS, 8, 1, 256),
    }


def recorded_settings(snapshot: Snapshot) -> dict[str, Any]:
    """The analysis settings a stored run recorded (empty for results of older versions)."""
    result = {}
    for key, _ in SETTINGS_SHOWN:
        value = snapshot.stat(f"setting_{key}")
        if value is not None:
            result[key] = value
    return result


def _settings_text(settings: dict[str, Any]) -> str:
    """``trackMemory off, addressTaint on, unknownCalls propagate, ...`` for the report."""
    parts = []
    for key, shown in SETTINGS_SHOWN:
        if key not in settings:
            continue
        value = settings[key]
        if isinstance(value, bool):
            value = "on" if value else "off"
        parts.append(f"{shown} {value}")
    return ", ".join(parts)


def _fingerprint(
    rules: RuleSet,
    manual: tuple[ManualSource, ...],
    sinks: tuple[ManualSink, ...],
    settings: dict[str, Any] | None = None,
) -> str:
    """Identifies the configuration of a run (rules, manual sources and sinks, analysis settings).

    A report whose recorded fingerprint differs from the current one is stale.
    """
    digest = hashlib.sha256()
    parts = [dump_rules(rules), dump_manual_sources(manual), dump_manual_sinks(sinks)]
    if settings is not None:
        parts.append(json.dumps(settings, sort_keys=True))
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:32]


def _current_fingerprint(view: Any, *, settings: bool = True) -> str | None:
    """The fingerprint a run would record now; ``settings=False`` as results of older versions recorded it."""
    try:
        return _fingerprint(
            active_rules(view).rules,
            _manual_sources(view),
            _manual_sinks(view),
            _analysis_settings(view) if settings else None,
        )
    except DataflowError:
        return None


# ----------------------------------------------------------------------- run


@dataclass(frozen=True)
class RunRequest:
    """Everything a run needs, read on the main thread before the task starts."""

    rules: RuleSet
    origin: str
    manual: tuple[ManualSource, ...]
    extract: adapter.ExtractOptions
    budget: Budget
    unknown_calls: str
    comments: bool
    highlights: bool
    tags: bool = False
    manual_sinks: tuple[ManualSink, ...] = ()
    fingerprint: str = ""
    scope: str = ""
    settings: tuple[tuple[str, Any], ...] = ()


def _extract_options(
    view: Any,
    rules: RuleSet,
    manual: tuple[ManualSource, ...],
    roots: tuple[int, ...] = (),
    settings: dict[str, Any] | None = None,
) -> adapter.ExtractOptions:
    settings = settings if settings is not None else _analysis_settings(view)
    return adapter.ExtractOptions(
        track_memory=settings["track_memory"],
        address_taint=settings["address_taint"],
        max_functions=settings["max_functions"],
        sink_kinds=frozenset(rules.sink_kinds - {"call"}),
        relevant=rules.mentions,
        roots=roots,
        writes_args=rules.writer(manual),
        deep_writes_args=rules.deep_writer(manual),
        unknown_writes=settings["unknown_writes"],
    )


def build_request(view: Any, roots: tuple[int, ...] = ()) -> RunRequest:
    active = active_rules(view)
    settings = _analysis_settings(view)
    manual = _manual_sources(view)
    sinks = _manual_sinks(view)
    scope = ""
    if roots:
        names = adapter.function_names(view, roots)
        scope = ", ".join(f"{names[root]} ({root:#x})" if root in names else f"{root:#x}" for root in roots)
    return RunRequest(
        rules=active.rules,
        origin=active.origin,
        manual=manual,
        extract=_extract_options(view, active.rules, manual, roots, settings),
        budget=Budget(
            max_iterations=settings["max_iterations"],
            max_vars=settings["max_variables"],
            max_contexts=settings["max_contexts"],
        ),
        unknown_calls=settings["unknown_calls"],
        comments=_bool_setting(view, SETTING_COMMENTS, True),
        highlights=_bool_setting(view, SETTING_HIGHLIGHTS, True),
        tags=_bool_setting(view, SETTING_TAGS, True),
        manual_sinks=sinks,
        fingerprint=_fingerprint(active.rules, manual, sinks, settings),
        scope=scope,
        settings=tuple(settings.items()),
    )


NEWER_RESULTS = (
    "The stored results were written by a newer Dataflow Labels; update the plugin, or use Clear Results to discard them."
)


def _previous_snapshot(view: Any) -> Snapshot | None:
    """The stored results (None when there are none or they are unreadable).

    Results written by a newer version stop the run (:class:`DataflowError`):
    replacing them would leave their annotations behind untracked.
    """
    try:
        return adapter.load_snapshot(view)
    except NewerFormatError:
        raise DataflowError(NEWER_RESULTS) from None
    except DataflowError as exc:
        adapter.log_warn(f"the previous results are unreadable ({exc}); their annotations stay in place")
        return None


def run_propagation(
    view: Any,
    request: RunRequest,
    *,
    progress: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Snapshot | None:
    """Extract, propagate, annotate and store the results; None when cancelled.

    The results are checked before the view is touched, and the previous
    run's annotations are removed, the new ones made and the results stored
    in one undo step: when storing fails, every edit is reverted.
    """
    report_progress = progress or (lambda text: None)
    is_cancelled = cancelled or (lambda: False)
    program, extract_stats = adapter.extract_program(
        view, request.extract, progress=lambda text: report_progress(f"{TITLE}: {text}"), cancelled=is_cancelled
    )
    if extract_stats.cancelled or is_cancelled():
        adapter.log_info("propagation cancelled")
        return None
    report_progress(f"{TITLE}: propagating labels")
    analysis = analyze(
        program,
        request.rules,
        request.manual,
        manual_sinks=request.manual_sinks,
        budget=request.budget,
        unknown_calls=request.unknown_calls,
        cancel=is_cancelled,
        priority=extract_stats.priority,
        unknown_writes=request.extract.unknown_writes,
    )
    if analysis.stats.reason == "cancelled" or is_cancelled():
        adapter.log_info("propagation cancelled")
        return None
    report_progress(f"{TITLE}: annotating")
    # The stored results hold at most MAX_SNAPSHOT_ALERTS alerts: keep the most severe (and annotate only those).
    alerts, alerts_dropped = cap_alerts(analysis.alerts)
    if alerts_dropped:
        analysis = dataclasses.replace(analysis, alerts=alerts)
    variables, variables_truncated = labeled_variables(analysis, limit=MAX_SNAPSHOT_VARIABLES)
    planned, planned_truncated = plan_annotations(
        analysis, variables, comments=request.comments, highlights=request.highlights, tags=request.tags
    )
    extra: dict[str, Any] = dict(extract_stats.as_dict())
    extra["rules"] = adapter._clean(request.origin, limit=1024)
    extra["manual_sources"] = len(request.manual)
    extra["manual_sinks"] = len(request.manual_sinks)
    extra["annotations_truncated"] = planned_truncated
    extra["alerts_truncated"] = alerts_dropped
    extra["config_fingerprint"] = request.fingerprint
    for key, value in request.settings:
        extra[f"setting_{key}"] = value
    if request.scope:
        extra["scope"] = request.scope[:1024]
    # Results that cannot be stored must fail here, before the view is touched.
    build_snapshot(analysis, variables, variables_truncated, (), extra)
    if is_cancelled():  # the last point before the view is touched: a late Cancel still keeps it unchanged
        adapter.log_info("propagation cancelled")
        return None
    previous = _previous_snapshot(view)
    stored: list[Snapshot] = []

    def store(annotations: tuple[Any, ...], truncated: bool) -> None:
        extra["annotations_truncated"] = planned_truncated or truncated
        stored.append(adapter.store_snapshot(view, build_snapshot(analysis, variables, variables_truncated, annotations, extra)))

    adapter.replace_annotations(view, previous.annotations if previous is not None else (), planned, then=store)
    snapshot = stored[0]
    for warning in _warnings(snapshot):
        adapter.log_warn(warning)
    adapter.log_info(
        f"{_plural(len(snapshot.alerts), 'alert')}, {_plural(len(snapshot.variables), 'labeled variable')} "
        f"in {_plural(_count(snapshot, 'extract_functions'), 'function')}"
    )
    return snapshot


def _count(snapshot: Snapshot, key: str) -> int:
    """A count statistic of ``snapshot``; 0 when it is missing or not an integer (a corrupt or foreign snapshot)."""
    value = snapshot.stat(key, 0)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _flag(snapshot: Snapshot, key: str, default: bool) -> bool:
    """A yes/no statistic of ``snapshot``; ``default`` when it is missing or not a bool or integer."""
    value = snapshot.stat(key, default)
    return bool(value) if isinstance(value, int) else default


def _warnings(snapshot: Snapshot, fingerprint: str | None = None) -> list[str]:
    stat = snapshot.stat
    warnings = []
    recorded = stat("config_fingerprint", "")
    if fingerprint is not None and recorded and fingerprint != recorded:
        warnings.append(
            "the rules, the manual sources and sinks or the analysis settings changed since this run; "
            "run 'Run Propagation' again"
        )
    if stat("labeled_variables", -1) == 0 and stat("extract_functions", 0):
        warnings.append(
            "no source labeled anything: no call or function matched the source rules and no manual source applied; "
            "check the rules ('Rules > Export Active Rules...') or add a source with 'Add Source Here...'"
        )
    reason = stat("reason", "")
    if not _flag(snapshot, "complete", True) and reason == "max_iterations":
        warnings.append(
            f"propagation stopped at the Maximum Iterations limit ({SETTING_MAX_ITERATIONS}); "
            "the result is a subset of what a complete run finds: nothing extra, but some labels may be missing"
        )
    elif not _flag(snapshot, "complete", True) and reason != "max_vars":
        warnings.append(f"propagation stopped early ({reason or 'unknown reason'}); some labels may be missing")
    over, relevant = _count(snapshot, "extract_over_limit"), _count(snapshot, "extract_relevant_skipped")
    without, failed, skipped = _count(snapshot, "extract_without_il"), _count(snapshot, "extract_failed"), _count(snapshot, "skipped_functions")
    if over:
        warnings.append(
            f"{_plural(over, 'function')} beyond the function limit {_was(over)} not analyzed "
            f"(Maximum Functions, {SETTING_MAX_FUNCTIONS})"
        )
    if relevant:
        warnings.append(
            f"{_plural(relevant, 'function')} that {'calls' if relevant == 1 else 'call'} sources or sinks {_was(relevant)} "
            f"left out by the function limit: {stat('extract_relevant_skipped_names', '')}"
        )
    if without:
        warnings.append(f"{_plural(without, 'function')} had no MLIL SSA and {_was(without)} not analyzed")
    if failed:
        warnings.append(f"{_plural(failed, 'function')} could not be read and {_was(failed)} not analyzed")
    if skipped:
        warnings.append(
            f"{_plural(skipped, 'function')} did not fit the variable budget; calls to {'it' if skipped == 1 else 'them'} "
            f"were treated as calls to unanalyzed code (Maximum Variables, {SETTING_MAX_VARIABLES})"
        )
    degraded = _count(snapshot, "extract_reach_degraded")
    if degraded:
        warnings.append(
            f"{_plural(degraded, 'function')} had too many control flow paths to order {'its' if degraded == 1 else 'their'} "
            "memory accesses exactly; the rest of the memory of each was treated flow-insensitively (more labels, never fewer)"
        )
    if _flag(snapshot, "flows_truncated", False):
        warnings.append("too many propagator flows; some were dropped")
    untraced = _count(snapshot, "untraced_alerts")
    if untraced:
        warnings.append(
            f"at least {_plural(untraced, 'alert')} without traces: only the first {MAX_TRACED_ALERTS} alerts of a run are traced"
        )
    untraced = _count(snapshot, "untraced_labels")
    if untraced:
        warnings.append(
            f"{_plural(untraced, 'label')} of alerts {_was(untraced)} not traced: "
            f"at most {MAX_TRACES_PER_ALERT} labels are traced per alert"
        )
    lost = _count(snapshot, "dropped_provenance")
    if lost:
        warnings.append(f"traces may be incomplete: at least {_plural(lost, 'provenance record')} {_was(lost)} not kept")
    dropped = _count(snapshot, "alerts_truncated")
    if dropped:
        warnings.append(
            f"too many alerts to store; the {dropped} least severe {'alert was' if dropped == 1 else 'alerts were'} dropped"
        )
    if snapshot.variables_truncated:
        warnings.append("too many labeled variables to store; the stored list is incomplete")
    if _flag(snapshot, "annotations_truncated", False):
        warnings.append("too many annotations; some instructions were not annotated")
    if stat("snapshot_reduced", ""):
        warnings.append(f"the stored results were too large and were reduced ({stat('snapshot_reduced')} dropped)")
    if stat("unknown_manual_labels", 0):
        names = stat("unknown_manual_label_names", "")
        detail = f": {names}" if names else ""
        warnings.append(f"some manual sources use labels the active rules do not define{detail}")
    if stat("unmatched_manual_sources", 0):
        detail = stat("unmatched_manual_detail", "")
        detail = f": {detail}" if detail else ""
        warnings.append(f"some manual sources labeled nothing (there is no SSA definition, call argument or parameter for them){detail}")
    return warnings


def _status(snapshot: Snapshot) -> str:
    stat = snapshot.stat
    if _flag(snapshot, "complete", True):
        return "complete"
    reason = str(stat("reason", ""))
    return _REASONS.get(reason, f"incomplete ({reason or 'unknown reason'})")


def _summary(snapshot: Snapshot, fingerprint: str | None = None) -> list[tuple[str, str]]:
    stat = snapshot.stat
    lines = [("Rules", str(stat("rules", "unknown")))]
    if stat("scope", ""):
        lines.append(("Scope", f"functions reachable from {stat('scope')}"))
    analyzed = f"{stat('extract_functions', 0)} of {stat('extract_total_functions', 0)}"
    if stat("extract_thunks", 0):
        analyzed += f" ({_plural(_count(snapshot, 'extract_thunks'), 'thunk')} resolved to their targets)"
    if stat("extract_out_of_scope", 0):
        analyzed += f"; {stat('extract_out_of_scope')} out of scope"
    lines.extend(
        [
            ("Functions analyzed", analyzed),
            ("Variables", f"{stat('variables', 0)} ({stat('labeled_variables', 0)} labeled)"),
            (
                "Propagation",
                f"{_status(snapshot)}; {_plural(_count(snapshot, 'iterations'), 'iteration')}, "
                f"{_plural(_count(snapshot, 'contexts'), 'context')}",
            ),
        ]
    )
    settings = recorded_settings(snapshot)
    if settings:
        lines.append(("Settings", _settings_text(settings)))
    resolved, unresolved = _count(snapshot, "extract_resolved_indirect"), _count(snapshot, "extract_unresolved_indirect")
    named = _count(snapshot, "extract_named_syscalls")
    if resolved or unresolved or named:
        lines.append(
            (
                "Calls",
                f"{_plural(resolved, 'indirect call')} resolved, {unresolved} unresolved; "
                f"{_plural(named, 'system call')} named",
            )
        )
    if stat("manual_sources", 0) or stat("manual_sinks", 0):
        lines.append(("Manual", f"{_plural(_count(snapshot, 'manual_sources'), 'source')}, {_plural(_count(snapshot, 'manual_sinks'), 'sink')}"))
    lines.append(("Annotations", str(len(snapshot.annotations))))
    for warning in _warnings(snapshot, fingerprint):
        lines.append(("Warning", warning))
    return lines


def render_report(view: Any, snapshot: Snapshot, *, links: bool = False, max_rows: int | None = None) -> str:
    names = adapter.function_names(view, {alert.site.func for alert in snapshot.alerts})
    return to_markdown(
        snapshot.alerts,
        names=names,
        title=f"{TITLE} report",
        summary=_summary(snapshot, _current_fingerprint(view, settings=bool(recorded_settings(snapshot)))),
        label_counts=snapshot.label_counts(),
        links=links,
        max_rows=max_rows,
    )


def _show_results(view: Any, snapshot: Snapshot) -> None:
    linked = render_report(view, snapshot, links=True, max_rows=REPORT_ROWS)
    plain = render_report(view, snapshot, max_rows=REPORT_ROWS)
    _show_report(f"{TITLE} report", linked, plain)


class _RunTask(bn.BackgroundTaskThread):
    """Runs :func:`run_propagation` off the UI thread and shows the report."""

    def __init__(self, view: Any, request: RunRequest) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{TITLE}: starting", True)
        self.view = view
        self.request = request
        self.snapshot: Snapshot | None = None

    def report_progress(self, text: str) -> None:
        self.progress = text

    def is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self.snapshot = run_propagation(
                self.view, self.request, progress=self.report_progress, cancelled=self.is_cancelled
            )
            if self.snapshot is not None:
                _show_results(self.view, self.snapshot)
        except DataflowError as exc:  # a reason the run stopped, written for the user
            adapter.log_error(f"propagation stopped: {exc}")
            adapter.log_debug(traceback.format_exc())
            _message(str(exc), error=True)
        except Exception:
            adapter.log_error("propagation failed:\n" + traceback.format_exc())
            _message("Propagation failed; see the log for details.", error=True)
        finally:
            _release(self.view)


def _on_main_thread_and_wait(func: Callable[[], Any]) -> Any:
    """Run ``func`` on the UI thread and return its result (directly without a UI; None when it could not run)."""
    result: list[Any] = []
    runner = getattr(bn, "execute_on_main_thread_and_wait", None)
    if _ui_enabled() and callable(runner):
        runner(lambda: result.append(func()))
    else:
        result.append(func())
    return result[0] if result else None


def _confirm_from_task(text: str, *, default: bool = False) -> bool:
    """:func:`_confirm` from a background task: the question is asked on the UI thread."""
    answer = _on_main_thread_and_wait(lambda: _confirm(text, default=default))
    return default if answer is None else bool(answer)


def _save_path_from_task(prompt: str, ext: str, default_name: str) -> str:
    """Ask for a file to write, from a background task (the dialog runs on the UI thread); "" when cancelled."""
    return _text_path(_on_main_thread_and_wait(lambda: bn.get_save_filename_input(prompt, ext, default_name)))


class _CommandTask(bn.BackgroundTaskThread):
    """Runs the slow part of a command off the UI thread: decoding the stored results, inspecting, writing files.

    Like :class:`_RunTask` it holds the view (see :func:`_acquire`) and reports
    every failure with a message instead of raising.
    """

    def __init__(self, view: Any, title: str, work: Callable[[_CommandTask], None]) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{TITLE}: {title}", True)
        self.view = view
        self.work = work

    def run(self) -> None:
        try:
            self.work(self)
        except DataflowError as exc:
            _message(str(exc), error=True)
        except Exception:
            adapter.log_error(f"{getattr(self.work, '__name__', 'command')} failed:\n{traceback.format_exc()}")
            _message("The command failed; see the log for details.", error=True)
        finally:
            _release(self.view)


def _start_command(view: Any, title: str, work: Callable[[_CommandTask], None]) -> None:
    """Run ``work(task)`` in a :class:`_CommandTask`; refused while another command or run holds the view."""
    if not _acquire(view):
        _message("Dataflow Labels is already working on this view.")
        return
    try:
        _CommandTask(view, title, work).start()
    except BaseException:
        _release(view)
        raise


# ------------------------------------------------------------------ commands


def _load_snapshot_or_explain(view: Any) -> Snapshot | None:
    try:
        snapshot = adapter.load_snapshot(view)
    except NewerFormatError:
        _message(NEWER_RESULTS, error=True)
        return None
    except DataflowError as exc:
        _message(f"The stored results are unreadable ({exc}). Use 'Clear Results' to remove them.", error=True)
        return None
    if snapshot is None:
        _message("There are no results yet: run 'Dataflow Labels > Run Propagation' first.")
    return snapshot


def _start_run(view: Any, roots: tuple[int, ...] = ()) -> None:
    if not _acquire(view):
        _message("Dataflow Labels is already working on this view.")
        return
    try:
        if not adapter.analysis_idle(view) and not _confirm(
            "Binary Ninja's initial analysis is still running, so some functions have no MLIL yet and the "
            "results will be incomplete. Run anyway?",
            default=True,
        ):
            _release(view)
            return
        request = build_request(view, roots)
        task = _RunTask(view, request)
    except BaseException:
        _release(view)
        raise
    try:
        task.start()
    except BaseException:
        _release(view)
        raise


def _cmd_run(view: Any) -> None:
    _start_run(view)


def _replaces_full_run(view: Any) -> bool:
    """The stored results come from a run over the whole binary (not limited to some functions).

    This runs on the UI thread, so the stored text is checked without decoding
    it: it must look like what a run stores (the framing every encoded
    snapshot has), and a limited run's statistics hold the key ``scope``.
    Inside JSON strings a quote is always escaped, so ``"scope":`` occurs only
    as that key.
    """
    try:
        raw = adapter._query(view, adapter.SNAPSHOT_KEY)
    except DataflowError:
        return False
    return (
        isinstance(raw, str)
        and len(raw) <= MAX_SNAPSHOT_BYTES
        and raw.startswith('{"alerts":[')
        and raw.endswith(f',"version":{SNAPSHOT_VERSION}}}')
        and f'"format":"{SNAPSHOT_FORMAT}"' in raw
        and '"scope":' not in raw
    )


def _cmd_run_function(view: Any, func: Any) -> None:
    start = adapter._start(func)
    if start is None:
        _message("This function has no usable start address.", error=True)
        return
    if _replaces_full_run(view) and not _confirm(
        "This run only covers this function and the functions it calls. It replaces the stored results of the "
        "run over the whole binary, with their comments, highlights and tags, and it does not see sources in "
        "the callers of this function (label its parameters with 'Add Source Here...' at its start). Continue?",
        default=True,
    ):
        return
    _start_run(view, (start,))


def _cmd_show_report(view: Any) -> None:
    def show_report(task: _CommandTask) -> None:
        snapshot = _load_snapshot_or_explain(view)
        if snapshot is not None and not task.cancelled:
            _show_results(view, snapshot)

    _start_command(view, "reading the results", show_report)


def _inspect(view: Any, address: int, extra: tuple[ManualSource, ...] = ()) -> list[adapter.AddressInfo]:
    """What a run with the current rules (and manual sources, plus ``extra``) sees at ``address``."""
    try:
        active = active_rules(view)
        manual = _manual_sources(view)
    except DataflowError:
        active, manual = ActiveRules(default_rules(), "built-in rules"), ()
    return adapter.inspect_address(view, address, _extract_options(view, active.rules, manual + extra))


def _cmd_labels_here(view: Any, address: int) -> None:
    def labels_here(task: _CommandTask) -> None:
        snapshot = _load_snapshot_or_explain(view)
        if snapshot is not None and not task.cancelled:
            _show_labels_here(view, address, snapshot)

    _start_command(view, f"inspecting {address:#x}", labels_here)


def _show_labels_here(view: Any, address: int, snapshot: Snapshot) -> None:
    defined = [(item.var, item.labels) for item in snapshot.variables_at(address)]
    seen = {var for var, _ in defined}
    used: list[tuple[Any, Any]] = []
    parameters: list[tuple[Any, Any]] = []
    for info in _inspect(view, address):
        for var in info.used:
            labels = snapshot.labels_of(var)
            if labels and var not in seen:
                seen.add(var)
                used.append((var, labels))
        for var in info.parameters:
            labels = snapshot.labels_of(var)
            if labels and var not in seen:
                seen.add(var)
                parameters.append((var, labels))
    alerts = snapshot.alerts_at(address)
    functions = {var.func for var, _ in defined + used + parameters} | {alert.site.func for alert in alerts}
    names = adapter.function_names(view, functions)
    title = f"{TITLE} at {address:#x}"
    linked = render_location(address, defined, alerts, names=names, title=TITLE, used=used, parameters=parameters, links=True)
    plain = render_location(address, defined, alerts, names=names, title=TITLE, used=used, parameters=parameters)
    _show_report(title, linked, plain)


def _source_targets(view: Any, address: int) -> list[tuple[str, str, int | None]]:
    """``(description, target, index)`` choices for a manual source at ``address``."""
    infos = _inspect(view, address)
    choices: list[tuple[str, str, int | None]] = []
    call = next((info for info in infos if info.call_arguments is not None), None)
    start = next((info for info in infos if info.function_start), None)
    if call is not None:
        callee = call.callee_name or "the call"
        choices.append((f"Everything the call to {callee} defines (its result and the memory it writes)", "defs", None))
        for position in range(call.call_arguments or 0):
            choices.append((f"The memory argument {position} of {callee} points to, after the call", "arg", position))
    elif any(info.defined for info in infos) or not infos:
        choices.append(("The variables defined here", "defs", None))
    if start is not None:
        func = adapter._function_at(view, address)
        params = []
        try:
            params = [adapter.variable_name(var) for var in func.parameter_vars]
        except Exception:
            params = []
        if params:
            choices.append(("Every parameter of this function", "param", None))
            for position, name in enumerate(params):
                choices.append((f"Parameter {position} ({name})", "param", position))
    if not choices:
        choices.append(("The variables defined here", "defs", None))
    return choices


def _would_label(view: Any, source: ManualSource) -> bool:
    """A run with ``source`` added would label something."""
    infos = _inspect(view, source.address, (source,))
    if source.target == "defs":
        return any(info.defined for info in infos)
    if source.target == "arg":
        return any(info.call_arguments is not None and source.index is not None and source.index < info.call_arguments for info in infos)
    return any(info.function_start and info.parameters for info in infos)


def _choose_from_task(prompt: str, choices: list[str]) -> int | None:
    """:func:`_choose` from a background task: the dialog runs on the UI thread."""
    answer = _on_main_thread_and_wait(lambda: _choose(prompt, choices))
    return answer if isinstance(answer, int) and not isinstance(answer, bool) else None


def _cmd_add_source(view: Any, address: int) -> None:
    # Inspecting extracts the containing function's MLIL SSA (and reading the rules may read a file):
    # that runs in a cancellable task holding the view, with the questions asked on the UI thread.
    _start_command(view, f"adding a source at {address:#x}", lambda task: _add_source(task, view, address))


def _add_source(task: _CommandTask, view: Any, address: int) -> None:
    active = active_rules(view)
    names = list(active.rules.label_names)
    if not names:
        _message("The active rules define no labels.")
        return
    sources = set(_manual_sources(view))
    targets = _source_targets(view, address)
    if task.cancelled:
        return
    picked = 0
    if len(targets) > 1:
        choice = _choose_from_task(f"What should get the label at {address:#x}?", [text for text, _, _ in targets])
        if choice is None:
            return
        picked = choice
    description, target, index = targets[picked]
    choice = _choose_from_task(f"Label for {description[0].lower() + description[1:]}", names)
    if choice is None:
        return
    source = ManualSource(address, names[choice], target, index)
    labels = _would_label(view, source)
    if task.cancelled:
        return
    if not labels and not _confirm_from_task(
        f"In the current analysis nothing at {address:#x} matches this source ({source.describe()}), so it "
        "would label nothing. Add it anyway?"
    ):
        return
    sources.add(source)
    adapter.store_manual_sources(view, sorted(sources))
    _message(f"Added a manual source: the label '{names[choice]}' for {source.describe()}. Run 'Run Propagation' to apply it.")


def _cmd_remove_sources(view: Any, address: int) -> None:
    sources = _manual_sources(view)
    kept = [source for source in sources if source.address != address]
    if len(kept) == len(sources):
        _message(f"There is no manual source at {address:#x}.")
        return
    adapter.store_manual_sources(view, kept)
    _message(f"Removed {_plural(len(sources) - len(kept), 'manual source')} at {address:#x}.")


def _cmd_mark_sink(view: Any, address: int) -> None:
    # Like Add Source Here: the inspection runs in a cancellable task, the questions on the UI thread.
    _start_command(view, f"marking a sink at {address:#x}", lambda task: _mark_sink(task, view, address))


def _mark_sink(task: _CommandTask, view: Any, address: int) -> None:
    infos = _inspect(view, address)
    if task.cancelled:
        return
    call = next((info for info in infos if info.call_arguments is not None), None)
    if call is None:
        _message(f"There is no call at {address:#x}; a manual sink marks the arguments of a call.")
        return
    count = call.call_arguments or 0
    if count == 0:
        _message(f"The call at {address:#x} has no arguments, so no labeled data can reach it; a manual sink needs an argument.")
        return
    callee = call.callee_name or "this call"
    options = [f"Every argument of {callee}"] + [f"Argument {position}" for position in range(count)]
    choice = _choose_from_task(f"Which argument of {callee} must not receive labeled data?", options)
    if choice is None:
        return
    severities = list(reversed(SEVERITIES))
    level = _choose_from_task("Severity of the alert", severities)
    if level is None:
        return
    params = () if choice == 0 else (choice - 1,)
    sinks = set(_manual_sinks(view))
    sinks = {sink for sink in sinks if not (sink.address == address and sink.params == params)}
    sinks.add(ManualSink(address, params, severities[level], f"manual sink ({callee})"[:128]))
    adapter.store_manual_sinks(view, sorted(sinks))
    which = "every argument" if not params else f"argument {params[0]}"
    _message(f"Labeled data reaching {which} of the call at {address:#x} is reported ({severities[level]}) from the "
             "next run on. Run 'Run Propagation' to apply it.")


def _cmd_remove_sinks(view: Any, address: int) -> None:
    sinks = _manual_sinks(view)
    kept = [sink for sink in sinks if sink.address != address]
    if len(kept) == len(sinks):
        _message(f"There is no manual sink at {address:#x}.")
        return
    adapter.store_manual_sinks(view, kept)
    _message(f"Removed {_plural(len(sinks) - len(kept), 'manual sink')} at {address:#x}.")


def _function_text(view: Any, address: int) -> str:
    funcs = adapter._functions_containing(view, address)
    if not funcs:
        return "-"
    func = funcs[0]
    start = adapter._start(func)
    name = adapter.function_name(func) or (f"{start:#x}" if start is not None else "?")
    return escape_markdown(name, limit=80)


def _manual_report(view: Any, sources: tuple[ManualSource, ...], sinks: tuple[ManualSink, ...], defined: set[str], links: bool) -> str:
    lines = [f"# {TITLE}: manual sources and sinks", ""]
    if not sources and not sinks:
        lines.append("This view has no manual sources or sinks. Right-click an address and use "
                     "'Dataflow Labels > Add Source Here...' or 'Mark Sink Here...'.")
    if sources:
        lines.extend(["## Sources", "", "| Address | Function | Label | What gets the label | Note |", "| --- | --- | --- | --- | --- |"])
        for source in sources:
            note = "the active rules do not define this label" if source.label not in defined else ""
            lines.append(
                f"| {_link(source.address, links)} | {_function_text(view, source.address)} | {escape_markdown(source.label)} | "
                f"{escape_markdown(source.describe())} | {note} |"
            )
        lines.append("")
    if sinks:
        lines.extend(["## Sinks", "", "| Address | Function | Arguments | Severity |", "| --- | --- | --- | --- |"])
        for sink in sinks:
            which = "every argument" if not sink.params else ", ".join(str(p) for p in sink.params)
            lines.append(f"| {_link(sink.address, links)} | {_function_text(view, sink.address)} | {which} | {sink.severity} |")
    return "\n".join(lines).rstrip("\n") + "\n"


def _cmd_show_manual(view: Any) -> None:
    sources = _manual_sources(view)
    sinks = _manual_sinks(view)
    try:
        defined = set(active_rules(view).rules.label_names)
    except DataflowError:
        defined = set()
    _show_report(
        f"{TITLE}: manual sources and sinks",
        _manual_report(view, sources, sinks, defined, True),
        _manual_report(view, sources, sinks, defined, False),
    )


def _cmd_clear_sources(view: Any) -> None:
    try:
        count = len(adapter.load_manual_sources(view))
    except DataflowError:
        if _confirm("The manual sources stored in this view are unreadable. Remove them?", default=True):
            adapter.remove_metadata(view, adapter.MANUAL_KEY)
            _message("Removed the unreadable manual-source data.")
        return
    if not count:
        _message("This view has no manual sources.")
        return
    if not _confirm(f"Remove {_plural(count, 'manual source')} from this view? This cannot be undone.", default=True):
        return
    adapter.store_manual_sources(view, ())
    _message(f"Removed {_plural(count, 'manual source')}.")


def _cmd_clear_sinks(view: Any) -> None:
    try:
        count = len(adapter.load_manual_sinks(view))
    except DataflowError:
        if _confirm("The manual sinks stored in this view are unreadable. Remove them?", default=True):
            adapter.remove_metadata(view, adapter.MANUAL_SINKS_KEY)
            _message("Removed the unreadable manual-sink data.")
        return
    if not count:
        _message("This view has no manual sinks.")
        return
    if not _confirm(f"Remove {_plural(count, 'manual sink')} from this view? This cannot be undone.", default=True):
        return
    adapter.store_manual_sinks(view, ())
    _message(f"Removed {_plural(count, 'manual sink')}.")


def _cmd_clear_results(view: Any) -> None:
    def clear_results(task: _CommandTask) -> None:
        unreadable = newer = False
        try:
            snapshot = adapter.load_snapshot(view)
        except NewerFormatError:
            if not _confirm_from_task(
                "The stored results were written by a newer Dataflow Labels. Remove them anyway? Their comments, "
                "highlights and tags cannot be restored by this version and stay in place."
            ):
                return
            snapshot, newer = None, True
        except DataflowError as exc:
            adapter.log_warn(f"the stored results are unreadable ({exc}); removing them without restoring annotations")
            snapshot, unreadable = None, True
        if snapshot is None and not unreadable and not newer:
            _message("There are no stored results.")
            return
        restored = adapter.clear_annotations(view, snapshot.annotations) if snapshot is not None else 0
        adapter.remove_metadata(view, adapter.SNAPSHOT_KEY)
        if newer:
            _message("Removed the results of the newer version; their comments, highlights and tags stay in place.")
        elif unreadable:
            _message("Removed the unreadable results; their comments, highlights and tags could not be restored.")
        else:
            _message(f"Removed the results and {_plural(restored, 'annotation')}.")

    _start_command(view, "clearing the results", clear_results)


def _cmd_export_json(view: Any) -> None:
    def export_json(task: _CommandTask) -> None:
        snapshot = _load_snapshot_or_explain(view)
        if snapshot is None:
            return
        path = _save_path_from_task("Export alerts as JSON", "json", "dataflow-labels-alerts.json")
        if not path or task.cancelled:
            return
        names = adapter.function_names(view, {alert.site.func for alert in snapshot.alerts})
        text = to_json(
            snapshot.alerts,
            binary=adapter.binary_context(view),
            rules=str(snapshot.stat("rules", "")),
            names=names,
            settings=recorded_settings(snapshot),
        )
        _write_text(path, text)
        _message(f"Wrote {_plural(len(snapshot.alerts), 'alert')} to {path}.")

    _start_command(view, "exporting the alerts", export_json)


def _cmd_export_markdown(view: Any) -> None:
    def export_markdown(task: _CommandTask) -> None:
        snapshot = _load_snapshot_or_explain(view)
        if snapshot is None:
            return
        path = _save_path_from_task("Export report as Markdown", "md", "dataflow-labels-report.md")
        if not path or task.cancelled:
            return
        _write_text(path, render_report(view, snapshot))
        _message(f"Wrote the report to {path}.")

    _start_command(view, "exporting the report", export_markdown)


def _store_rules_file(view: Any, path: str) -> RuleSet:
    data = _read_file(path, MAX_RULES_BYTES)
    try:
        rules = parse_rules(data)
    except DataflowError as exc:
        raise DataflowError(f"{path} is not a valid rules file: {exc}") from None
    adapter.store_view_rules(view, data.decode("utf-8-sig"))
    loaded = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    adapter.store_rules_origin(view, _origin_document(path, loaded))
    return rules


MAX_ORIGIN_TEXT = 4096
"""The length of the rules origin that :func:`bn_adapter.store_rules_origin` keeps."""


def _origin_escape(char: str) -> str:
    code = ord(char)
    # What load_rules_origin would replace with "?" (C1 controls, line separators, surrogates) stays escaped.
    if 0x7F <= code <= 0x9F or code in (0x2028, 0x2029) or 0xD800 <= code <= 0xDFFF:
        return f"\\u{code:04x}"
    return char


def _origin_document(path: str, loaded: str) -> str:
    """The rules origin as JSON that fits :data:`MAX_ORIGIN_TEXT` whole (stored text is never cut).

    Non-ASCII characters are kept as they are (an escaped CJK character takes six); a path that still does
    not fit is left out, so the view's rules cannot be reloaded instead of the origin becoming unreadable.
    """
    text = "".join(_origin_escape(char) for char in json.dumps({"path": path, "loaded": loaded}, ensure_ascii=False))
    if len(text) <= MAX_ORIGIN_TEXT:
        return text
    adapter.log_warn("the rules file path is too long to store; 'Reload Rules for This View' is not available for it")
    return json.dumps({"loaded": loaded})


def _rules_summary(rules: RuleSet) -> str:
    return (
        f"{_plural(len(rules.labels), 'label')}, {_plural(len(rules.sources), 'source')}, "
        f"{_plural(len(rules.propagators), 'propagator')}, {_plural(len(rules.sanitizers), 'sanitizer')}, "
        f"{_plural(len(rules.sinks), 'sink')}"
    )


def _cmd_load_rules(view: Any) -> None:
    path = _text_path(bn.get_open_filename_input("Rules file", "*.json"))
    if not path:
        return
    rules = _store_rules_file(view, path)
    _message(
        f"This view now uses the rules from {path} (a copy is stored in the database; use 'Reload Rules for "
        f"This View' after editing the file): {_rules_summary(rules)}. Run 'Run Propagation' to apply them."
    )


def _cmd_reload_rules(view: Any) -> None:
    path = _stored_path(view)
    if not path:
        _message("This view's rules were not loaded from a file that can be reloaded; use 'Load Rules for This View...'.")
        return

    def reload_rules(task: _CommandTask) -> None:
        # The stored path may name a network share that blocks for long: it is read off the UI thread.
        rules = _store_rules_file(view, path)
        _message(f"Reloaded the rules from {path}: {_rules_summary(rules)}. Run 'Run Propagation' to apply them.")

    _start_command(view, "reloading the rules", reload_rules)


def _cmd_forget_rules(view: Any) -> None:
    try:
        stored = adapter.load_view_rules(view)
    except DataflowError:
        stored = ""
    if stored is None:
        _message(f"This view has no rules of its own; it uses the {_global_rules(view).origin}.")
        return
    fallback = _global_rules(view).origin
    if not _confirm(
        f"Forget the rules stored in this view? The view will then use the {fallback}. This cannot be undone; "
        "export them first with 'Rules > Export Active Rules...' to keep a copy.",
        default=True,
    ):
        return
    adapter.remove_metadata(view, adapter.RULES_KEY)
    adapter.store_rules_origin(view, "")
    _message(f"This view now uses the {fallback}. Run 'Run Propagation' to apply them.")


def _cmd_export_rules(view: Any) -> None:
    active = active_rules(view)
    path = _text_path(bn.get_save_filename_input("Export active rules", "json", "dataflow-labels-rules.json"))
    if not path:
        return
    _write_text(path, dump_rules(active.rules))
    _message(f"Wrote the {active.origin} to {path}.")


def _valid_view(view: Any, *_: Any) -> bool:
    return view is not None and hasattr(view, "functions") and hasattr(view, "query_metadata")


def _valid_address(view: Any, address: Any) -> bool:
    return _valid_view(view) and isinstance(address, int) and not isinstance(address, bool)


def _valid_function(view: Any, func: Any) -> bool:
    return _valid_view(view) and func is not None and adapter._start(func) is not None


def _stored_mentions(view: Any, key: str, address: int) -> bool:
    """The stored manual sources or sinks under ``key`` mention ``address`` (checked on the raw text, not parsed).

    Menus call this every time they are built, so it must stay cheap.  A rare
    false positive only shows the menu item; the command itself checks again.
    """
    raw = adapter._query(view, key)
    return isinstance(raw, str) and f'"{address:#x}"' in raw


def _valid_source_here(view: Any, address: Any) -> bool:
    return _valid_address(view, address) and _stored_mentions(view, adapter.MANUAL_KEY, address)


def _valid_sink_here(view: Any, address: Any) -> bool:
    return _valid_address(view, address) and _stored_mentions(view, adapter.MANUAL_SINKS_KEY, address)


def _valid_reload(view: Any, *_: Any) -> bool:
    return _valid_view(view) and adapter.load_view_rules(view) is not None and bool(_stored_path(view))


def _guard(action: Callable[..., None]) -> Callable[..., None]:
    """Never let an exception escape into Binary Ninja; report it instead."""

    @functools.wraps(action)
    def wrapper(*args: Any) -> None:
        try:
            action(*args)
        except DataflowError as exc:
            _message(str(exc), error=True)
        except Exception:
            adapter.log_error(f"{action.__name__} failed:\n{traceback.format_exc()}")
            _message("The command failed; see the log for details.", error=True)

    return wrapper


def _guard_valid(check: Callable[..., bool]) -> Callable[..., bool]:
    @functools.wraps(check)
    def wrapper(*args: Any) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False

    return wrapper


COMMANDS: tuple[tuple[str, str, str, Callable[..., None], Callable[..., bool]], ...] = (
    ("global", "Run Propagation", "Propagate labels over MLIL SSA and report labeled data reaching sinks.", _cmd_run, _valid_view),
    (
        "function",
        "Run Propagation from This Function",
        "Propagate labels only through this function and its callees (replaces the stored results).",
        _cmd_run_function,
        _valid_function,
    ),
    ("global", "Show Report", "Show the report of the last run.", _cmd_show_report, _valid_view),
    ("address", "Show Labels Here", "List the labeled variables defined and used at this address in the last run.", _cmd_labels_here, _valid_address),
    ("address", "Add Source Here...", "Label what is defined here, a call argument's buffer or a parameter, from the next run on.", _cmd_add_source, _valid_address),
    ("address", "Remove Sources Here", "Remove the manual sources at this address.", _cmd_remove_sources, _valid_source_here),
    ("address", "Mark Sink Here...", "Report labeled data reaching an argument of the call at this address.", _cmd_mark_sink, _valid_address),
    ("address", "Remove Sinks Here", "Remove the manual sinks at this address.", _cmd_remove_sinks, _valid_sink_here),
    ("global", "Show Manual Sources and Sinks", "List the manual sources and sinks of this view.", _cmd_show_manual, _valid_view),
    ("global", "Clear Manual Sources...", "Remove every manual source of this view (asks first).", _cmd_clear_sources, _valid_view),
    ("global", "Clear Manual Sinks...", "Remove every manual sink of this view (asks first).", _cmd_clear_sinks, _valid_view),
    ("global", "Clear Results", "Remove the results and the comments, highlights and tags of the last run.", _cmd_clear_results, _valid_view),
    ("global", "Export Alerts as JSON...", "Save the alerts of the last run, with traces, as JSON.", _cmd_export_json, _valid_view),
    ("global", "Export Report as Markdown...", "Save the report of the last run as Markdown.", _cmd_export_markdown, _valid_view),
    ("global", "Rules\\Load Rules for This View...", "Use a JSON rules file for this view (a copy is stored in the database).", _cmd_load_rules, _valid_view),
    ("global", "Rules\\Reload Rules for This View", "Read this view's rules file again after editing it.", _cmd_reload_rules, _valid_reload),
    (
        "global",
        "Rules\\Forget This View's Rules...",
        "Forget this view's stored rules; the Rules File setting, else the built-in rules, then apply.",
        _cmd_forget_rules,
        _valid_view,
    ),
    ("global", "Rules\\Export Active Rules...", "Save the rules this view uses as JSON.", _cmd_export_rules, _valid_view),
)


def _register_settings() -> None:
    settings = _settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        if not settings.contains(key):
            settings.register_setting(key, json.dumps(properties))


def register() -> bool:
    """Register settings and commands once; later calls do nothing and return False."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    registrars = {
        "global": bn.PluginCommand.register,
        "address": bn.PluginCommand.register_for_address,
        "function": bn.PluginCommand.register_for_function,
    }
    for kind, name, description, action, is_valid in COMMANDS:
        registrars[kind](MENU + name, description, _guard(action), _guard_valid(is_valid))
    return True
