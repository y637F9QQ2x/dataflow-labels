"""plugin.py end to end against the fake API: settings, commands, the background run."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

import binaryninja as bn

from dataflow_labels import bn_adapter as adapter
from dataflow_labels import plugin as plugin_module
from dataflow_labels.core.reporter import from_json
from dataflow_labels.core.rules import ManualSink, ManualSource, default_rules, dump_rules, parse_rules
from dataflow_labels.core.snapshot import Snapshot, decode_snapshot

MAIN, HELPER = 0x401000, 0x401100

EXPECTED_COMMANDS = [
    ("global", "Dataflow Labels\\Run Propagation"),
    ("function", "Dataflow Labels\\Run Propagation from This Function"),
    ("global", "Dataflow Labels\\Show Report"),
    ("address", "Dataflow Labels\\Show Labels Here"),
    ("address", "Dataflow Labels\\Add Source Here..."),
    ("address", "Dataflow Labels\\Remove Sources Here"),
    ("address", "Dataflow Labels\\Mark Sink Here..."),
    ("address", "Dataflow Labels\\Remove Sinks Here"),
    ("global", "Dataflow Labels\\Show Manual Sources and Sinks"),
    ("global", "Dataflow Labels\\Clear Manual Sources..."),
    ("global", "Dataflow Labels\\Clear Manual Sinks..."),
    ("global", "Dataflow Labels\\Clear Results"),
    ("global", "Dataflow Labels\\Export Alerts as JSON..."),
    ("global", "Dataflow Labels\\Export Report as Markdown..."),
    ("global", "Dataflow Labels\\Rules\\Load Rules for This View..."),
    ("global", "Dataflow Labels\\Rules\\Reload Rules for This View"),
    ("global", "Dataflow Labels\\Rules\\Forget This View's Rules..."),
    ("global", "Dataflow Labels\\Rules\\Export Active Rules..."),
]


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.setattr(plugin_module, "_REGISTERED", False)
    plugin_module._BUSY.clear()
    assert plugin_module.register() is True
    yield plugin_module
    plugin_module._BUSY.clear()


def run(name: str, *args) -> None:
    bn.PluginCommand.find("Dataflow Labels\\" + name)["action"](*args)


def valid(name: str, *args) -> bool:
    return bn.PluginCommand.find("Dataflow Labels\\" + name)["is_valid"](*args)


def last_message() -> str:
    return bn.message_boxes[-1]["text"] if bn.message_boxes else ""


# ---------------------------------------------------------------- registration


def test_register_settings_and_commands(plugin):
    assert [(entry["kind"], entry["name"]) for entry in bn.PluginCommand.registered] == EXPECTED_COMMANDS
    assert all(entry["description"] for entry in bn.PluginCommand.registered)
    assert bn.Settings.groups == {"dataflow_labels": "Dataflow Labels"}
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}  # every definition passed validation
    assert bn.Settings().get_string("dataflow_labels.unknownCalls") == "propagate"
    assert bn.Settings().get_integer("dataflow_labels.maxContexts") == 8
    registered = list(bn.PluginCommand.registered)
    assert plugin.register() is False
    assert bn.PluginCommand.registered == registered
    plugin._register_settings()  # idempotent: nothing is registered twice
    assert len(bn.Settings.schema) == len(plugin.SETTINGS)


# --------------------------------------------------------------------- running


def test_run_propagation_end_to_end(plugin, sample_view):
    run("Run Propagation", sample_view)
    task = bn.BackgroundTaskThread.started[-1]
    assert task.finished and task.can_cancel
    assert task.progress_history[1:] == [
        "Dataflow Labels: extracting SSA 0/2",
        "Dataflow Labels: propagating labels",
        "Dataflow Labels: annotating",
    ]
    report = bn.reports[-1]
    assert report["title"] == "Dataflow Labels report" and report["kind"] == "markdown"
    plain = report["plaintext"]
    assert "| 1 | critical | system (command execution) | 0x401008 | main (0x401000) | arg 0: network | recv argument 1 (source rule) @ 0x401004 |" in plain
    assert "| 2 | high | printf (format string) | 0x401010 | main (0x401000) | arg 0: network | recv result (source rule) @ 0x401004 |" in plain
    assert "- **Rules:** built-in rules" in plain
    # The in-app report links every address so it can be clicked to navigate.
    assert "| [0x401008](binaryninja://?expr=0x401008) | main ([0x401000](binaryninja://?expr=0x401000)) |" in report["contents"]
    assert "## Traces" in plain and "→ system argument 0 (0x401008)" in plain
    main = sample_view.get_function_at(MAIN)
    assert main.comments[0x401008].startswith("Dataflow Labels: critical sink system")
    snapshot = adapter.load_snapshot(sample_view)
    assert len(snapshot.alerts) == 2 and snapshot.stat("extract_functions") == 2 and snapshot.stat("complete") is True
    # n, r, helper's arg1 and y, the buffer recv fills (after recv, and as system reads it), and the memory
    # n would point to (untyped, so it may be a pointer: as recv leaves it, as helper(n) passes it, at helper's entry).
    assert bn.logs("info", "2 alerts, 9 labeled variables in 2 functions")
    assert not plugin._BUSY


def test_running_again_replaces_previous_annotations(plugin, sample_view):
    run("Run Propagation", sample_view)
    first = dict(sample_view.get_function_at(MAIN).comments)
    run("Run Propagation", sample_view)
    assert sample_view.get_function_at(MAIN).comments == first
    assert len(bn.BackgroundTaskThread.started) == 2


def test_run_headless_logs_the_report(plugin, sample_view):
    bn.set_ui_enabled(False)
    run("Run Propagation", sample_view)
    assert bn.reports == [] and bn.message_boxes == []
    assert bn.logs("info", "# Dataflow Labels report")


def test_run_refuses_when_busy(plugin, sample_view):
    assert plugin._acquire(sample_view)
    run("Run Propagation", sample_view)
    assert "already working" in last_message() and not bn.BackgroundTaskThread.started
    run("Clear Results", sample_view)
    assert "already working" in last_message()
    plugin._release(sample_view)


def test_run_can_be_cancelled(plugin, sample_view):
    bn.BackgroundTaskThread.cancel_after_updates = 1
    run("Run Propagation", sample_view)
    assert adapter.load_snapshot(sample_view) is None and bn.reports == []
    assert bn.logs("info", "propagation cancelled") and not plugin._BUSY


def test_cancel_during_propagation(plugin, sample_view):
    request = plugin.build_request(sample_view)
    polls = []

    def cancelled() -> bool:
        polls.append(1)
        return len(polls) > 2

    assert plugin.run_propagation(sample_view, request, cancelled=cancelled) is None
    assert adapter.load_snapshot(sample_view) is None


def test_task_failures_are_reported(plugin, sample_view, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugin, "run_propagation", explode)
    run("Run Propagation", sample_view)
    assert bn.logs("error", "propagation failed") and "Propagation failed" in last_message()
    assert not plugin._BUSY


def test_settings_reach_the_run(plugin, sample_view):
    settings = bn.Settings()
    settings.set_bool("dataflow_labels.addComments", False)
    settings.set_bool("dataflow_labels.trackMemory", True, sample_view)
    settings.set_integer("dataflow_labels.maxIterations", 5)
    settings.set_string("dataflow_labels.unknownCalls", "nonsense")
    request = plugin.build_request(sample_view)
    assert not request.comments and request.highlights
    assert request.extract.track_memory and request.extract.address_taint
    assert request.budget.max_iterations == 1000 and request.budget.max_contexts == 8
    assert request.unknown_calls == "propagate" and request.origin == "built-in rules"
    settings.set_string("dataflow_labels.unknownCalls", "drop")
    settings.set_bool("dataflow_labels.highlightInstructions", False)
    settings.set_integer("dataflow_labels.maxFunctions", 1)
    assert plugin.build_request(sample_view).unknown_calls == "drop"
    run("Run Propagation", sample_view)
    main = sample_view.get_function_at(MAIN)
    assert not main.comments and not main.highlights
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot.stat("extract_over_limit") == 1
    assert bn.logs("warn", "beyond the function limit")
    assert "- **Warning:** 1 function beyond the function limit was not analyzed" in bn.reports[-1]["contents"]


def test_settings_fallbacks_when_settings_break(plugin, sample_view, monkeypatch):
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError("settings unavailable")

    monkeypatch.setattr(plugin, "_settings", lambda: Broken())
    request = plugin.build_request(sample_view)
    assert request.comments and request.budget.max_iterations == 5_000_000 and request.unknown_calls == "propagate"


# ----------------------------------------------------------------------- rules


def test_rules_file_setting(plugin, sample_view, tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"version": 1, "labels": [{"name": "net"}], "sources": [{"function": "recv", "label": "net", "target": "args", "indices": [1]}], "sinks": [{"function": "system", "params": [0], "severity": "low"}]}), encoding="utf-8")
    bn.Settings().set_string("dataflow_labels.rulesFile", str(path))
    request = plugin.build_request(sample_view)
    assert request.origin == f"rules file {path}" and request.rules.label_names == ("net",)
    run("Run Propagation", sample_view)
    assert "| 1 | low | system | 0x401008 |" in bn.reports[-1]["plaintext"]
    path.write_text("{broken", encoding="utf-8")
    run("Run Propagation", sample_view)
    assert "is invalid" in last_message() and bn.message_boxes[-1]["icon"] == bn.MessageBoxIcon.ErrorIcon
    assert len(bn.BackgroundTaskThread.started) == 1 and not plugin._BUSY
    bn.Settings().set_string("dataflow_labels.rulesFile", str(tmp_path / "missing.json"))
    run("Run Propagation", sample_view)
    assert "cannot read" in last_message()
    path.write_bytes(b" " * (plugin.MAX_RULES_BYTES + 1))
    bn.Settings().set_string("dataflow_labels.rulesFile", str(path))
    run("Run Propagation", sample_view)
    assert "larger than" in last_message()


def test_view_rules_commands(plugin, sample_view, tmp_path):
    rules_path = tmp_path / "view.json"
    text = '{"version": 1, "comment": "kept", "labels": [{"name": "only", "color": "blue"}]}'
    rules_path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    bn.queue_answers("get_open_filename_input", str(rules_path))
    run("Rules\\Load Rules for This View...", sample_view)
    assert sample_view.metadata[adapter.RULES_KEY] == text
    assert "1 label, 0 sources, 0 propagators, 0 sanitizers, 0 sinks" in last_message()
    assert "Run 'Run Propagation' to apply them" in last_message()
    origin = plugin.active_rules(sample_view).origin
    assert origin.startswith(f"rules loaded from {rules_path} on ") and origin.endswith("(stored copy)")
    bad = tmp_path / "bad.json"
    bad.write_text('{"version": 1, "labels": [{"name": "x", "color": "mauve"}]}', encoding="utf-8")
    bn.queue_answers("get_open_filename_input", str(bad))
    run("Rules\\Load Rules for This View...", sample_view)
    assert "is not a valid rules file" in last_message() and sample_view.metadata[adapter.RULES_KEY] == text
    bn.queue_answers("get_open_filename_input", None)
    run("Rules\\Load Rules for This View...", sample_view)
    export = tmp_path / "export.json"
    bn.queue_answers("get_save_filename_input", str(export))
    run("Rules\\Export Active Rules...", sample_view)
    assert parse_rules(export.read_text(encoding="utf-8")) == parse_rules(text)
    bn.queue_answers("get_save_filename_input", None)
    run("Rules\\Export Active Rules...", sample_view)
    bn.queue_answers("get_save_filename_input", str(tmp_path))
    run("Rules\\Export Active Rules...", sample_view)
    assert "cannot write" in last_message()
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.NoButton)
    run("Rules\\Forget This View's Rules...", sample_view)
    assert adapter.RULES_KEY in sample_view.metadata  # the user said no
    assert "will then use the built-in rules" in bn.message_boxes[-1]["text"]
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Rules\\Forget This View's Rules...", sample_view)
    assert adapter.RULES_KEY not in sample_view.metadata and adapter.RULES_ORIGIN_KEY not in sample_view.metadata
    assert "built-in rules" in last_message()
    run("Rules\\Forget This View's Rules...", sample_view)
    assert "has no rules of its own" in last_message()
    bn.queue_answers("get_save_filename_input", str(export).encode("utf-8"))
    run("Rules\\Export Active Rules...", sample_view)
    assert export.read_text(encoding="utf-8") == dump_rules(default_rules())
    sample_view.store_metadata(adapter.RULES_KEY, "garbage")
    run("Run Propagation", sample_view)
    assert "rules stored in this view are invalid" in last_message()


# --------------------------------------------------------------------- reports


def test_show_report_and_labels_here(plugin, sample_view):
    run("Show Report", sample_view)
    assert "no results yet" in last_message()
    run("Show Labels Here", sample_view, 0x401004)
    assert "no results yet" in last_message()
    run("Run Propagation", sample_view)
    bn.reports.clear()
    run("Show Report", sample_view)
    assert bn.reports[-1]["title"] == "Dataflow Labels report"
    run("Show Labels Here", sample_view, 0x401004)
    location = bn.reports[-1]
    assert location["title"] == "Dataflow Labels at 0x401004"
    assert "## Defined here" in location["plaintext"]
    assert "| main (0x401000) | n#1 | network |" in location["plaintext"]
    assert "| main (0x401000) | \\<\\*buf#1 after 0x401004\\> | network |" in location["plaintext"]
    run("Show Labels Here", sample_view, 0x401008)
    # Nothing is defined at the system call, but labeled data is used there.
    at_system = bn.reports[-1]["plaintext"]
    assert "## Defined here" not in at_system and "## Used here" in at_system
    assert "| main (0x401000) | \\<\\*buf#1 before 0x401008\\> | network |" in at_system
    assert "system (command execution)" in at_system
    run("Show Labels Here", sample_view, HELPER)
    assert "## Parameters of this function" in bn.reports[-1]["plaintext"] and "arg1#0" in bn.reports[-1]["plaintext"]
    run("Show Labels Here", sample_view, 0x10)
    assert "No labeled variable is defined or used at this address in the last run." in bn.reports[-1]["plaintext"]
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, "{}")
    run("Show Report", sample_view)
    assert "unreadable" in last_message()


def test_exports(plugin, sample_view, tmp_path):
    run("Export Alerts as JSON...", sample_view)
    assert "no results yet" in last_message() and not bn.interaction_calls  # no file dialog without results
    run("Run Propagation", sample_view)
    alerts_path = tmp_path / "alerts.json"
    bn.queue_answers("get_save_filename_input", str(alerts_path))
    run("Export Alerts as JSON...", sample_view)
    assert from_json(alerts_path.read_bytes()) == list(adapter.load_snapshot(sample_view).alerts)
    assert "Wrote 2 alerts" in last_message()
    report_path = tmp_path / "report.md"
    bn.queue_answers("get_save_filename_input", str(report_path))
    run("Export Report as Markdown...", sample_view)
    assert report_path.read_text(encoding="utf-8").startswith("# Dataflow Labels report")
    for command in ("Export Alerts as JSON...", "Export Report as Markdown..."):
        bn.queue_answers("get_save_filename_input", None)
        run(command, sample_view)
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, "{}")
    run("Export Report as Markdown...", sample_view)
    assert "unreadable" in last_message()


def test_report_lists_warnings(plugin, sample_view):
    snapshot = Snapshot(
        stats=(
            ("complete", False),
            ("reason", "max_iterations"),
            ("extract_without_il", 2),
            ("extract_failed", 1),
            ("skipped_functions", 3),
            ("flows_truncated", True),
            ("annotations_truncated", True),
            ("unknown_manual_labels", 1),
            ("unmatched_manual_sources", 1),
        ),
        variables_truncated=True,
    )
    report = plugin.render_report(sample_view, snapshot)
    assert "- **Propagation:** stopped at the Maximum Iterations limit (dataflow\\_labels.maxIterations); 0 iterations, 0 contexts" in report
    for text in (
        "propagation stopped at the Maximum Iterations limit (dataflow\\_labels.maxIterations)",
        "had no MLIL SSA",
        "could not be read",
        "did not fit the variable budget; calls to them were treated as calls to unanalyzed code",
        "propagator flows",
        "too many labeled variables",
        "too many annotations",
        "labels the active rules do not define",
        "some manual sources labeled nothing",
    ):
        assert text in report, text
    variable_budget = Snapshot(stats=(("complete", False), ("reason", "max_vars"), ("skipped_functions", 1)))
    lines = plugin.render_report(sample_view, variable_budget)
    assert "stopped" not in lines and "did not fit the variable budget" in lines
    other = Snapshot(stats=(("complete", False), ("reason", ""),))
    assert "stopped early (unknown reason)" in plugin.render_report(sample_view, other)


def test_report_and_log_warn_about_untraced_alerts_labels_and_provenance(plugin, sample_view):
    snapshot = Snapshot(stats=(("untraced_alerts", 7), ("untraced_labels", 3), ("dropped_provenance", 12)))
    report = plugin.render_report(sample_view, snapshot)
    for text in (
        "at least 7 alerts without traces\\: only the first 5000 alerts of a run are traced",
        "3 labels of alerts were not traced\\: at most 4 labels are traced per alert",
        "traces may be incomplete\\: at least 12 provenance records were not kept",
    ):
        assert text in report, text
    single = Snapshot(stats=(("untraced_alerts", 1), ("untraced_labels", 1), ("dropped_provenance", 1)))
    report = plugin.render_report(sample_view, single)
    assert "at least 1 alert without traces" in report and "1 label of alerts was not traced" in report
    assert "at least 1 provenance record was not kept" in report
    clean = plugin.render_report(sample_view, Snapshot(stats=(("untraced_alerts", 0), ("untraced_labels", True))))
    assert "without traces" not in clean and "not traced" not in clean and "provenance" not in clean


def test_run_logs_trace_caps_at_warn(plugin, sample_view, monkeypatch):
    from dataflow_labels.core import analysis as analysis_module
    from dataflow_labels.core import engine as engine_module

    monkeypatch.setattr(analysis_module, "MAX_TRACED_ALERTS", 0)
    monkeypatch.setattr(engine_module, "MAX_PROVENANCE", 0)
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot is not None and snapshot.alerts
    assert snapshot.stat("untraced_alerts") == len(snapshot.alerts) and snapshot.stat("dropped_provenance") > 0
    assert bn.logs("warn", "without traces") and bn.logs("warn", "provenance records")


# --------------------------------------------------------------- manual sources


def test_manual_source_commands(plugin, sample_view):
    names = default_rules().label_names
    # At a call: first what gets the label (everything the call defines), then the label.
    bn.queue_answers("get_choice_input", 0, names.index("environment"))
    run("Add Source Here...", sample_view, 0x40100C)
    assert adapter.load_manual_sources(sample_view) == (ManualSource(0x40100C, "environment"),)
    assert "'environment'" in last_message() and "Run 'Run Propagation' to apply it" in last_message()
    target_prompt, label_prompt = bn.interaction_calls[-2], bn.interaction_calls[-1]
    assert target_prompt[1][2][0].startswith("Everything the call to helper defines")
    assert target_prompt[1][2][1] == "The memory argument 0 of helper points to, after the call"
    assert label_prompt[0] == "get_choice_input" and label_prompt[1][2] == list(names)
    assert valid("Remove Sources Here", sample_view, 0x40100C) is True
    assert valid("Remove Sources Here", sample_view, 0x401004) is False
    for answer in (None, -1, 99, True):
        bn.queue_answers("get_choice_input", answer)
        run("Add Source Here...", sample_view, 0x401004)
    assert len(adapter.load_manual_sources(sample_view)) == 1
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    printf_alert = next(alert for alert in snapshot.alerts if alert.site.callee_name == "printf")
    assert printf_alert.labels_at_site.names() == ("environment", "network")
    run("Remove Sources Here", sample_view, 0x401004)
    assert "no manual source at 0x401004" in last_message()
    run("Remove Sources Here", sample_view, 0x40100C)
    assert adapter.load_manual_sources(sample_view) == () and "Removed 1 manual source" in last_message()
    # Addresses outside every function: nothing would be labeled, so the user is asked first.
    bn.queue_answers("get_choice_input", 0, 1)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Add Source Here...", sample_view, 0x10)
    assert "would label nothing" in bn.message_boxes[-2]["text"]
    bn.queue_answers("get_choice_input", 1)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Add Source Here...", sample_view, 0x20)
    bn.queue_answers("get_choice_input", 2)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.NoButton)
    run("Add Source Here...", sample_view, 0x30)
    assert len(adapter.load_manual_sources(sample_view)) == 2  # the third one was declined
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.NoButton)
    run("Clear Manual Sources...", sample_view)
    assert adapter.MANUAL_KEY in sample_view.metadata
    assert "Remove 2 manual sources from this view? This cannot be undone." == bn.message_boxes[-1]["text"]
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Clear Manual Sources...", sample_view)
    assert adapter.MANUAL_KEY not in sample_view.metadata and "Removed 2 manual sources" in last_message()
    run("Clear Manual Sources...", sample_view)
    assert last_message() == "This view has no manual sources."
    sample_view.store_metadata(adapter.MANUAL_KEY, "garbage")
    assert valid("Remove Sources Here", sample_view, 0x10) is False
    run("Add Source Here...", sample_view, 0x10)
    assert "unreadable" in last_message()
    run("Run Propagation", sample_view)
    assert "unreadable" in last_message()
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Clear Manual Sources...", sample_view)
    assert adapter.MANUAL_KEY not in sample_view.metadata
    assert last_message() == "Removed the unreadable manual-source data."


def test_add_source_without_labels(plugin, sample_view):
    adapter.store_view_rules(sample_view, '{"version": 1}')
    run("Add Source Here...", sample_view, 0x10)
    assert "define no labels" in last_message()


# ---------------------------------------------------------------------- clearing


def test_clear_results(plugin, sample_view):
    run("Run Propagation", sample_view)
    main = sample_view.get_function_at(MAIN)
    assert main.comments and main.highlights
    count = len(adapter.load_snapshot(sample_view).annotations)
    run("Clear Results", sample_view)
    assert not main.comments and not main.highlights and not sample_view.get_function_at(HELPER).highlights
    assert adapter.SNAPSHOT_KEY not in sample_view.metadata
    assert f"Removed the results and {count} annotations." == last_message()
    run("Clear Results", sample_view)
    assert last_message() == "There are no stored results."
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, "garbage")
    run("Clear Results", sample_view)
    assert adapter.SNAPSHOT_KEY not in sample_view.metadata and bn.logs("warn", "unreadable")
    assert last_message() == "Removed the unreadable results; their comments, highlights and tags could not be restored."
    run("Run Propagation", sample_view)
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, "garbage")
    run("Run Propagation", sample_view)
    assert bn.logs("warn", "the previous results are unreadable")


# ------------------------------------------------------------------- guarding


def test_commands_never_raise_into_binary_ninja(plugin):
    broken = object()
    for entry in bn.PluginCommand.registered:
        args = (broken, 0x10) if entry["kind"] == "address" else (broken,)
        assert entry["is_valid"](*args) is False
        assert hasattr(entry["action"], "__wrapped__")
        entry["action"](*args)
    assert bn.logs("error", "failed:")
    assert not plugin._BUSY


def test_validity_checks(plugin, sample_view):
    assert valid("Run Propagation", sample_view) is True
    assert valid("Show Labels Here", sample_view, 0x10) is True
    assert valid("Show Labels Here", sample_view, "0x10") is False
    assert valid("Show Labels Here", sample_view, True) is False
    assert valid("Run Propagation", None) is False


def test_view_keys(plugin, sample_view):
    assert plugin._view_key(sample_view) == ("session", sample_view.file.session_id)

    class Plain:
        pass

    plain = Plain()
    assert plugin._view_key(plain) == ("object", id(plain))
    assert plugin._text_path(b"/tmp/x") == "/tmp/x" and plugin._text_path(None) == ""
    assert os.path.basename(plugin._text_path("a/b.json")) == "b.json"


def test_cancel_inside_the_engine(plugin, sample_view):
    request = plugin.build_request(sample_view)
    polls = []

    def cancelled() -> bool:
        polls.append(1)
        return len(polls) > 3  # two functions + the check after extraction, then the engine's first poll

    assert plugin.run_propagation(sample_view, request, cancelled=cancelled) is None
    assert adapter.load_snapshot(sample_view) is None and bn.logs("info", "propagation cancelled")
    assert plugin.run_propagation(sample_view, request) is not None


def test_task_that_cannot_start_releases_the_view(plugin, sample_view, monkeypatch):
    def refuse(self):
        raise RuntimeError("no threads")

    monkeypatch.setattr(plugin._RunTask, "start", refuse)
    run("Run Propagation", sample_view)
    assert not plugin._BUSY and bn.logs("error", "_cmd_run failed")

    def broken_request(view):
        raise RuntimeError("settings")

    monkeypatch.setattr(plugin, "build_request", broken_request)
    run("Run Propagation", sample_view)
    assert not plugin._BUSY


def test_ui_helpers_tolerate_a_missing_or_broken_ui(plugin, monkeypatch):
    calls = []
    monkeypatch.delattr(bn, "execute_on_main_thread")
    plugin._on_main_thread(lambda: calls.append(1))
    assert calls == [1]
    assert plugin._on_main_thread_and_wait(lambda: 5) == 5
    monkeypatch.delattr(bn, "execute_on_main_thread_and_wait")
    assert plugin._on_main_thread_and_wait(lambda: 6) == 6

    def broken():
        raise RuntimeError("no UI")

    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    assert plugin._ui_enabled() is False
    plugin._message("headless")
    assert bn.message_boxes == []


# ------------------------------------------------------------ storing results


def _view_state(view) -> tuple:
    """Comments, highlights and tags of every function and the view, comparable across runs."""
    functions = []
    for func in view.functions:
        tags = {address: sorted(tag.data for tag in items) for address, items in func.tags.items() if items}
        functions.append((func.start, dict(func.comments), {k: repr(v) for k, v in func.highlights.items()}, tags))
    return tuple(functions), dict(view.comments)


def test_alerts_beyond_the_stored_limit_keep_the_most_severe(plugin, sample_view, monkeypatch):
    from dataflow_labels.core import analysis as analysis_module
    from dataflow_labels.core import snapshot as snapshot_module

    monkeypatch.setattr(analysis_module, "MAX_SNAPSHOT_ALERTS", 1)
    monkeypatch.setattr(snapshot_module, "MAX_SNAPSHOT_ALERTS", 1)
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    assert [alert.site.callee_name for alert in snapshot.alerts] == ["system"]  # critical; the high printf alert went
    assert snapshot.stat("alerts_truncated") == 1 and snapshot.stat("alerts") == 1
    assert "too many alerts to store; the 1 least severe alert was dropped" in bn.reports[-1]["plaintext"]
    main = sample_view.get_function_at(MAIN)
    assert main.comments[0x401008].startswith("Dataflow Labels: critical") and 0x401010 not in main.comments


def test_the_rules_statistic_is_cleaned(plugin, sample_view, monkeypatch):
    """A Rules File setting with a line break (or another control character) still gives storable results."""
    rules = dump_rules(default_rules()).encode("utf-8")
    monkeypatch.setattr(plugin, "_read_file", lambda path, limit: rules)
    bn.Settings().set_string("dataflow_labels.rulesFile", "rules\nfile\x7f.json")
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot.stat("rules") == "rules file rules?file?.json" and len(snapshot.alerts) == 2
    assert bn.logs("info", "2 alerts")


def test_a_failed_store_leaves_the_view_as_it_was(plugin, sample_view, monkeypatch):
    run("Run Propagation", sample_view)
    before, stored = _view_state(sample_view), sample_view.metadata[adapter.SNAPSHOT_KEY]
    assert before[0][0][1]  # the first run commented main
    events = len(sample_view.file.events)

    def fail(view, snapshot):
        raise RuntimeError("the database is read-only")

    monkeypatch.setattr(adapter, "store_snapshot", fail)
    bn.Settings().set_bool("dataflow_labels.addTags", False)
    run("Run Propagation", sample_view)
    assert "Propagation failed" in last_message() and bn.logs("error", "read-only")
    assert _view_state(sample_view) == before and sample_view.metadata[adapter.SNAPSHOT_KEY] == stored
    assert [event for event, _ in sample_view.file.events[events:]] == ["begin", "revert"]
    assert not plugin._BUSY


def test_a_run_is_one_undo_step(plugin, sample_view):
    """Removing the previous run's annotations and adding the new ones is one undo group, so one undo restores them."""
    empty = _view_state(sample_view)
    run("Run Propagation", sample_view)
    first = _view_state(sample_view)
    assert first != empty
    settings = bn.Settings()
    settings.set_bool("dataflow_labels.addTags", False)
    settings.set_bool("dataflow_labels.highlightInstructions", False)
    run("Run Propagation", sample_view)
    second = _view_state(sample_view)
    assert second not in (first, empty)
    assert [event for event, _ in sample_view.file.events] == ["begin", "commit", "begin", "commit"]
    assert sample_view.undo() and _view_state(sample_view) == first
    assert sample_view.undo() and _view_state(sample_view) == empty


def test_results_the_validation_rejects_change_nothing(plugin, sample_view, monkeypatch):
    run("Run Propagation", sample_view)
    before, stored = _view_state(sample_view), sample_view.metadata[adapter.SNAPSHOT_KEY]
    events = len(sample_view.file.events)
    request = plugin.build_request(sample_view)
    request = plugin.RunRequest(**{**request.__dict__, "scope": "x" * 2000, "settings": (("bad key", 1),)})
    with pytest.raises(plugin.DataflowError):
        plugin.run_propagation(sample_view, request)
    assert _view_state(sample_view) == before and sample_view.metadata[adapter.SNAPSHOT_KEY] == stored
    assert len(sample_view.file.events) == events  # no undo group was even opened


# --------------------------------------------------------- stored data errors


@pytest.mark.parametrize("error", [RecursionError, TypeError])
def test_metadata_binary_ninja_cannot_read_can_be_removed(plugin, sample_view, monkeypatch, error):
    run("Run Propagation", sample_view)
    sample_view.store_metadata(adapter.MANUAL_KEY, "stored")
    sample_view.store_metadata(adapter.MANUAL_SINKS_KEY, "stored")
    broken = {adapter.SNAPSHOT_KEY, adapter.MANUAL_KEY, adapter.MANUAL_SINKS_KEY}
    original = sample_view.query_metadata

    def query(key):
        if key in broken:
            raise error("cannot convert the stored value")
        return original(key)

    monkeypatch.setattr(sample_view, "query_metadata", query)
    run("Clear Results", sample_view)
    assert adapter.SNAPSHOT_KEY not in sample_view.metadata
    assert last_message() == "Removed the unreadable results; their comments, highlights and tags could not be restored."
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Clear Manual Sources...", sample_view)
    assert adapter.MANUAL_KEY not in sample_view.metadata and last_message() == "Removed the unreadable manual-source data."
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Clear Manual Sinks...", sample_view)
    assert adapter.MANUAL_SINKS_KEY not in sample_view.metadata and last_message() == "Removed the unreadable manual-sink data."
    broken.discard(adapter.MANUAL_KEY)
    broken.discard(adapter.MANUAL_SINKS_KEY)
    run("Run Propagation", sample_view)
    assert bn.logs("warn", "the previous results are unreadable")
    assert len(decode_snapshot(sample_view.metadata[adapter.SNAPSHOT_KEY]).alerts) == 2


def _as_newer_version(view) -> str:
    document = json.loads(view.metadata[adapter.SNAPSHOT_KEY])
    document["version"] = 2
    document["added_later"] = {"x": 1}
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    view.store_metadata(adapter.SNAPSHOT_KEY, text)
    return text


def test_results_of_a_newer_version_are_kept(plugin, sample_view):
    run("Run Propagation", sample_view)
    newer = _as_newer_version(sample_view)
    state = _view_state(sample_view)
    events, started = len(sample_view.file.events), len(bn.BackgroundTaskThread.started)
    run("Run Propagation", sample_view)
    assert last_message() == plugin.NEWER_RESULTS and bn.message_boxes[-1]["icon"] == bn.MessageBoxIcon.ErrorIcon
    assert sample_view.metadata[adapter.SNAPSHOT_KEY] == newer and _view_state(sample_view) == state
    assert len(sample_view.file.events) == events and len(bn.BackgroundTaskThread.started) == started + 1
    run("Show Report", sample_view)
    assert last_message() == plugin.NEWER_RESULTS
    run("Clear Results", sample_view)  # the question's default answer is no
    assert "written by a newer Dataflow Labels" in bn.message_boxes[-1]["text"]
    assert sample_view.metadata[adapter.SNAPSHOT_KEY] == newer
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    run("Clear Results", sample_view)
    assert adapter.SNAPSHOT_KEY not in sample_view.metadata and _view_state(sample_view) == state
    assert last_message() == "Removed the results of the newer version; their comments, highlights and tags stay in place."
    assert not plugin._replaces_full_run(sample_view) and not plugin._BUSY


# ------------------------------------------------------------------ menus


def test_menu_checks_match_the_stored_entries(plugin, sample_view):
    def old_source_check(address):
        return any(source.address == address for source in adapter.load_manual_sources(sample_view))

    def old_sink_check(address):
        return any(sink.address == address for sink in adapter.load_manual_sinks(sample_view))

    addresses = (0x10, 0x100, 0x1000, 0x401004, 0x40100C, 0x40100, 0x4010040)
    for sources, sinks in (
        ((), ()),
        ((ManualSource(0x10, "network"), ManualSource(0x40100C, "file", "arg", 1)), (ManualSink(0x100), ManualSink(0x401004, (0,)))),
        ((ManualSource(0x1000, "network", "param", 2),), (ManualSink(0x40100C, (), "low", "a name"),)),
    ):
        adapter.store_manual_sources(sample_view, sources)
        adapter.store_manual_sinks(sample_view, sinks)
        for address in addresses:
            assert valid("Remove Sources Here", sample_view, address) == old_source_check(address), (sources, address)
            assert valid("Remove Sinks Here", sample_view, address) == old_sink_check(address), (sinks, address)


def test_reload_check_reads_little_of_a_huge_origin(plugin, sample_view):
    adapter.store_view_rules(sample_view, '{"version": 1}')
    sample_view.store_metadata(adapter.RULES_ORIGIN_KEY, json.dumps({"path": "/x/rules.json", "loaded": "now"}) + " " * 50_000_000)
    start = time.perf_counter()
    assert valid("Rules\\Reload Rules for This View", sample_view) is True
    # Generous bound: catches a regex over the whole stored text again, not slow shared CI runners.
    if os.environ.get("DATAFLOW_LABELS_PERF"):  # timing is opt-in: shared CI runners are too slow for fixed budgets
        assert time.perf_counter() - start < 30.0


# ------------------------------------------------------------------- rules files


def test_rules_files_must_be_regular_files(plugin, tmp_path):
    with pytest.raises(plugin.DataflowError) as info:
        plugin._read_file(str(tmp_path), 100)
    # POSIX opens a directory and fstat says it is no regular file; Windows refuses to open it.
    assert "is not a regular file" in str(info.value) or "cannot read" in str(info.value)
    if os.name != "nt":
        assert "is not a regular file" in str(info.value)
    path = tmp_path / "rules.json"
    path.write_bytes(b'{"version": 1}')
    assert plugin._read_file(str(path), 100) == b'{"version": 1}'
    with pytest.raises(plugin.DataflowError, match="larger than 10 bytes"):
        plugin._read_file(str(path), 10)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX-only")
def test_a_fifo_as_the_rules_file_does_not_block(plugin, tmp_path):
    fifo = tmp_path / "rules.fifo"
    os.mkfifo(fifo)
    outcome = []

    def read() -> None:
        try:
            plugin._read_file(str(fifo), 100)
        except plugin.DataflowError as exc:
            outcome.append(str(exc))

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive() and outcome and "is not a regular file" in outcome[0]


# ---------------------------------------------------------- background commands


def test_slow_commands_run_in_background_tasks(plugin, sample_view, tmp_path):
    run("Run Propagation", sample_view)
    bn.BackgroundTaskThread.started.clear()
    bn.queue_answers("get_save_filename_input", str(tmp_path / "a.json"), str(tmp_path / "r.md"))
    for name, args in (
        ("Show Report", ()),
        ("Show Labels Here", (0x401004,)),
        ("Export Alerts as JSON...", ()),
        ("Export Report as Markdown...", ()),
        ("Clear Results", ()),
    ):
        count = len(bn.BackgroundTaskThread.started)
        run(name, sample_view, *args)
        tasks = bn.BackgroundTaskThread.started[count:]
        assert len(tasks) == 1 and type(tasks[0]).__name__ == "_CommandTask", name
        assert tasks[0].can_cancel and tasks[0].finished and not plugin._BUSY, name
    assert (tmp_path / "a.json").is_file() and (tmp_path / "r.md").is_file()
    assert adapter.SNAPSHOT_KEY not in sample_view.metadata
    assert plugin._acquire(sample_view)
    for name, args in (("Show Report", ()), ("Show Labels Here", (0x10,)), ("Export Alerts as JSON...", ())):
        count = len(bn.BackgroundTaskThread.started)
        run(name, sample_view, *args)
        assert "already working" in last_message() and len(bn.BackgroundTaskThread.started) == count, name
    plugin._release(sample_view)


def test_a_failing_command_task_is_reported(plugin, sample_view, monkeypatch):
    run("Run Propagation", sample_view)

    def explode(view, snapshot):
        raise RuntimeError("renderer broke")

    monkeypatch.setattr(plugin, "_show_results", explode)
    run("Show Report", sample_view)
    assert last_message() == "The command failed; see the log for details." and bn.logs("error", "show_report failed")
    assert not plugin._BUSY


def test_the_full_run_check_reads_the_stored_text(plugin, sample_view):
    def decoded_answer() -> bool:
        try:
            snapshot = adapter.load_snapshot(sample_view)
        except plugin.DataflowError:
            return False
        return snapshot is not None and not snapshot.stat("scope", "")

    assert plugin._replaces_full_run(sample_view) is decoded_answer() is False  # no results
    run("Run Propagation", sample_view)
    assert plugin._replaces_full_run(sample_view) is decoded_answer() is True
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)  # replace the whole-binary results
    run("Run Propagation from This Function", sample_view, sample_view.get_function_at(HELPER))
    assert adapter.load_snapshot(sample_view).stat("scope") == "helper (0x401100)"
    assert plugin._replaces_full_run(sample_view) is decoded_answer() is False
    for raw in ("garbage", "{}", 5, b"bytes"):
        sample_view.store_metadata(adapter.SNAPSHOT_KEY, raw)
        assert plugin._replaces_full_run(sample_view) is decoded_answer() is False
    # A "scope" inside any string (here a comment) is escaped, so only the statistic counts.
    run("Run Propagation", sample_view)
    text = sample_view.metadata[adapter.SNAPSHOT_KEY]
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, text.replace('"comment":"Dataflow Labels:', '"comment":"\\"scope\\": Dataflow Labels:', 1))
    assert '\\"scope\\":' in sample_view.metadata[adapter.SNAPSHOT_KEY]
    assert plugin._replaces_full_run(sample_view) is decoded_answer() is True
