"""The plugin's newer commands and UX against the fake API."""

from __future__ import annotations

import json

import pytest

import binaryninja as bn
from binaryninja import mediumlevelil as il

from dataflow_labels import bn_adapter as adapter
from dataflow_labels import plugin as plugin_module
from dataflow_labels.core.rules import ManualSink, ManualSource
from dataflow_labels.core.snapshot import Snapshot

MAIN, HELPER = 0x401000, 0x401100
YES, NO = bn.MessageBoxButtonResult.YesButton, bn.MessageBoxButtonResult.NoButton


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.setattr(plugin_module, "_REGISTERED", False)
    plugin_module._BUSY.clear()
    assert plugin_module.register() is True
    yield plugin_module
    plugin_module._BUSY.clear()


def command(name: str):
    return bn.PluginCommand.find("Dataflow Labels\\" + name)


def run(name: str, *args) -> None:
    command(name)["action"](*args)


def valid(name: str, *args) -> bool:
    return command(name)["is_valid"](*args)


def last_message() -> str:
    return bn.message_boxes[-1]["text"] if bn.message_boxes else ""


# ----------------------------------------------------------------------- runs


def test_run_from_a_function_limits_the_scope(plugin, sample_view):
    helper = sample_view.get_function_at(HELPER)
    assert valid("Run Propagation from This Function", sample_view, helper) is True
    assert valid("Run Propagation from This Function", sample_view, object()) is False
    run("Run Propagation from This Function", sample_view, helper)
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot.stat("extract_functions") == 1 and snapshot.stat("scope") == "helper (0x401100)"
    assert snapshot.stat("extract_out_of_scope") == 1 and snapshot.alerts == ()
    report = bn.reports[-1]["plaintext"]
    assert "- **Scope:** functions reachable from helper (0x401100)" in report and "1 out of scope" in report
    run("Run Propagation from This Function", sample_view, sample_view.get_function_at(MAIN))
    assert len(adapter.load_snapshot(sample_view).alerts) == 2
    run("Run Propagation from This Function", sample_view, type("NoStart", (), {"start": None})())
    assert "no usable start address" in last_message()


def test_run_asks_while_initial_analysis_is_running(plugin, sample_view):
    sample_view.analysis_progress = bn.AnalysisProgress(bn.AnalysisState.AnalyzeState)
    bn.queue_answers("show_message_box", NO)
    run("Run Propagation", sample_view)
    assert "initial analysis is still running" in bn.message_boxes[-1]["text"]
    assert not bn.BackgroundTaskThread.started and not plugin._BUSY
    bn.queue_answers("show_message_box", YES)
    run("Run Propagation", sample_view)
    assert len(bn.BackgroundTaskThread.started) == 1
    bn.set_ui_enabled(False)
    run("Run Propagation", sample_view)  # headless: runs, and says so in the log
    assert len(bn.BackgroundTaskThread.started) == 2 and bn.logs("info", "(no UI: yes)")


def test_tags_follow_the_setting(plugin, sample_view):
    run("Run Propagation", sample_view)
    main = sample_view.get_function_at(MAIN)
    (tag,) = main.get_tags_at(0x401008)
    assert tag.type.name == "Dataflow Labels" and tag.data.startswith("Dataflow Labels: critical sink system")
    run("Run Propagation", sample_view)
    assert len(main.get_tags_at(0x401008)) == 1  # the previous run's tag was removed first
    run("Clear Results", sample_view)
    assert main.get_tags_at(0x401008) == []
    bn.Settings().set_bool("dataflow_labels.addTags", False)
    run("Run Propagation", sample_view)
    assert main.get_tags_at(0x401008) == [] and main.comments[0x401008]


def test_in_app_report_is_capped(plugin, sample_view, monkeypatch, tmp_path):
    monkeypatch.setattr(plugin, "REPORT_ROWS", 1)
    run("Run Propagation", sample_view)
    assert "1 more alert is not listed here" in bn.reports[-1]["plaintext"]
    path = tmp_path / "report.md"
    bn.queue_answers("get_save_filename_input", str(path))
    run("Export Report as Markdown...", sample_view)
    exported = path.read_text(encoding="utf-8")
    assert "not listed" not in exported and "binaryninja://" not in exported and "| 2 | high |" in exported


def test_stale_results_are_flagged(plugin, sample_view):
    run("Run Propagation", sample_view)
    run("Show Report", sample_view)
    assert "changed since this run" not in bn.reports[-1]["plaintext"]
    adapter.store_manual_sources(sample_view, [ManualSource(0x401004, "file")])
    run("Show Report", sample_view)
    stale = (
        "- **Warning:** the rules, the manual sources and sinks or the analysis settings changed since this run; "
        "run 'Run Propagation' again"
    )
    assert stale in bn.reports[-1]["plaintext"]
    sample_view.store_metadata(adapter.MANUAL_KEY, "garbage")
    run("Show Report", sample_view)  # an unreadable configuration is not reported as stale
    assert "changed since this run" not in bn.reports[-1]["plaintext"]


@pytest.mark.parametrize(
    "change",
    [
        lambda settings: settings.set_bool("dataflow_labels.trackMemory", True),
        lambda settings: settings.set_bool("dataflow_labels.addressTaint", False),
        lambda settings: settings.set_string("dataflow_labels.unknownCalls", "drop"),
        lambda settings: settings.set_bool("dataflow_labels.unknownCallWrites", True),
        lambda settings: settings.set_integer("dataflow_labels.maxFunctions", 1),
        lambda settings: settings.set_integer("dataflow_labels.maxIterations", 2000),
        lambda settings: settings.set_integer("dataflow_labels.maxVariables", 5000),
        lambda settings: settings.set_integer("dataflow_labels.maxContexts", 2),
    ],
)
def test_changed_analysis_settings_make_the_report_stale(plugin, sample_view, change):
    run("Run Propagation", sample_view)
    run("Show Report", sample_view)
    assert "changed since this run" not in bn.reports[-1]["plaintext"]
    change(bn.Settings())
    run("Show Report", sample_view)
    assert "or the analysis settings changed since this run" in bn.reports[-1]["plaintext"]


def test_display_settings_do_not_make_the_report_stale(plugin, sample_view):
    run("Run Propagation", sample_view)
    settings = bn.Settings()
    settings.set_bool("dataflow_labels.addComments", False)
    settings.set_bool("dataflow_labels.highlightInstructions", False)
    settings.set_bool("dataflow_labels.addTags", False)
    run("Show Report", sample_view)
    assert "changed since this run" not in bn.reports[-1]["plaintext"]


def test_report_and_snapshot_record_the_analysis_settings(plugin, sample_view):
    settings = bn.Settings()
    settings.set_bool("dataflow_labels.trackMemory", True)
    settings.set_string("dataflow_labels.unknownCalls", "drop")
    settings.set_integer("dataflow_labels.maxContexts", 3)
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot.stat("setting_track_memory") is True and snapshot.stat("setting_address_taint") is True
    assert snapshot.stat("setting_unknown_calls") == "drop" and snapshot.stat("setting_unknown_writes") is False
    assert snapshot.stat("setting_max_contexts") == 3 and snapshot.stat("setting_max_functions") == 5000
    assert plugin.recorded_settings(snapshot)["max_iterations"] == 5_000_000
    assert (
        "- **Settings:** trackMemory on, addressTaint on, unknownCalls drop, unknownCallWrites off, maxFunctions 5000, "
        "maxIterations 5000000, maxVariables 2000000, maxContexts 3"
    ) in bn.reports[-1]["plaintext"]
    # Results stored by an older version have no settings: the report says nothing about them.
    assert plugin.recorded_settings(Snapshot()) == {}
    assert "Settings:" not in plugin.render_report(sample_view, Snapshot())


def test_export_json_identifies_the_run(plugin, sample_view, tmp_path):
    sample_view.file.filename = "/samples/sample.bin"
    run("Run Propagation", sample_view)
    path = tmp_path / "alerts.json"
    bn.queue_answers("get_save_filename_input", str(path))
    run("Export Alerts as JSON...", sample_view)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["binary"]["name"] == "sample.bin" and len(document["binary"]["sha256"]) == 64
    assert document["rules"] == "built-in rules"
    first = document["alerts"][0]
    assert first["function_name"] == "main" and first["trace"][0]["steps"][0]["text"] == "recv argument 1 (source rule)"


# ------------------------------------------------------------- manual sources


def test_add_source_offers_parameters_at_a_function_start(plugin, sample_view):
    names = plugin.active_rules(sample_view).rules.label_names
    bn.queue_answers("get_choice_input", 1, names.index("file"))
    run("Add Source Here...", sample_view, HELPER)
    choices = bn.interaction_calls[-2][1][2]
    assert choices == ["Every parameter of this function", "Parameter 0 (arg1)"]
    assert adapter.load_manual_sources(sample_view) == (ManualSource(HELPER, "file", "param", 0),)
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    assert snapshot.labels_of(next(item.var for item in snapshot.variables if item.var.name == "arg1")).names() == ("file", "network")


def test_add_source_for_a_call_argument(plugin, sample_view):
    names = plugin.active_rules(sample_view).rules.label_names
    bn.queue_answers("get_choice_input", 2, names.index("console"))  # the memory argument 1 of recv points to
    run("Add Source Here...", sample_view, 0x401004)
    assert adapter.load_manual_sources(sample_view) == (ManualSource(0x401004, "console", "arg", 1),)
    run("Run Propagation", sample_view)
    system = next(alert for alert in adapter.load_snapshot(sample_view).alerts if alert.site.callee_name == "system")
    assert system.labels_at_site.names() == ("console", "network")
    bn.queue_answers("get_choice_input", None)
    run("Add Source Here...", sample_view, 0x401004)
    assert len(adapter.load_manual_sources(sample_view)) == 1


# --------------------------------------------------------------- manual sinks


def test_mark_and_remove_sinks(plugin, sample_view):
    run("Mark Sink Here...", sample_view, 0x10)
    assert "There is no call at 0x10" in last_message()
    bn.queue_answers("get_choice_input", 1, 0)  # argument 0, critical
    run("Mark Sink Here...", sample_view, 0x40100C)
    assert adapter.load_manual_sinks(sample_view) == (ManualSink(0x40100C, (0,), "critical", "manual sink (helper)"),)
    assert "argument 0 of the call at 0x40100c is reported (critical)" in last_message()
    bn.queue_answers("get_choice_input", 0, 2)  # every argument, medium (replaces nothing: other params)
    run("Mark Sink Here...", sample_view, 0x40100C)
    assert len(adapter.load_manual_sinks(sample_view)) == 2
    bn.queue_answers("get_choice_input", 1, 4)  # argument 0 again, info: replaces the first one
    run("Mark Sink Here...", sample_view, 0x40100C)
    assert sorted(sink.severity for sink in adapter.load_manual_sinks(sample_view)) == ["info", "medium"]
    for answers in ((None,), (1, None)):
        bn.queue_answers("get_choice_input", *answers)
        run("Mark Sink Here...", sample_view, 0x40100C)
    assert len(adapter.load_manual_sinks(sample_view)) == 2
    run("Run Propagation", sample_view)
    manual = [alert for alert in adapter.load_snapshot(sample_view).alerts if alert.rule.address == 0x40100C]
    assert sorted(alert.rule.severity for alert in manual) == ["info", "medium"]
    assert valid("Remove Sinks Here", sample_view, 0x40100C) and not valid("Remove Sinks Here", sample_view, 0x401004)
    run("Remove Sinks Here", sample_view, 0x401004)
    assert "There is no manual sink at 0x401004." == last_message()
    run("Remove Sinks Here", sample_view, 0x40100C)
    assert adapter.load_manual_sinks(sample_view) == () and "Removed 2 manual sinks" in last_message()


def test_a_call_without_arguments_cannot_be_a_sink(plugin, sample_view):
    sample_view.add_function(0x401300, "caller", instructions=[il.call([], il.const_ptr(HELPER), [], address=0x401304)])
    run("Mark Sink Here...", sample_view, 0x401304)
    assert last_message() == (
        "The call at 0x401304 has no arguments, so no labeled data can reach it; a manual sink needs an argument."
    )
    assert adapter.load_manual_sinks(sample_view) == () and not bn.interaction_calls


def test_clear_manual_sinks(plugin, sample_view):
    run("Clear Manual Sinks...", sample_view)
    assert last_message() == "This view has no manual sinks."
    adapter.store_manual_sinks(sample_view, [ManualSink(1), ManualSink(2)])
    bn.queue_answers("show_message_box", NO)
    run("Clear Manual Sinks...", sample_view)
    assert len(adapter.load_manual_sinks(sample_view)) == 2
    bn.queue_answers("show_message_box", YES)
    run("Clear Manual Sinks...", sample_view)
    assert adapter.load_manual_sinks(sample_view) == () and last_message() == "Removed 2 manual sinks."
    sample_view.store_metadata(adapter.MANUAL_SINKS_KEY, "garbage")
    run("Run Propagation", sample_view)
    assert "manual sinks stored in this view are unreadable" in last_message()
    bn.queue_answers("show_message_box", NO)
    run("Clear Manual Sinks...", sample_view)
    assert adapter.MANUAL_SINKS_KEY in sample_view.metadata
    bn.queue_answers("show_message_box", YES)
    run("Clear Manual Sinks...", sample_view)
    assert adapter.MANUAL_SINKS_KEY not in sample_view.metadata and last_message() == "Removed the unreadable manual-sink data."


def test_unreadable_manual_sources_can_be_kept(plugin, sample_view):
    sample_view.store_metadata(adapter.MANUAL_KEY, "garbage")
    bn.queue_answers("show_message_box", NO)
    run("Clear Manual Sources...", sample_view)
    assert adapter.MANUAL_KEY in sample_view.metadata


def test_show_manual_sources_and_sinks(plugin, sample_view):
    run("Show Manual Sources and Sinks", sample_view)
    assert "has no manual sources or sinks" in bn.reports[-1]["contents"]
    adapter.store_manual_sources(sample_view, [ManualSource(0x401004, "network", "arg", 1), ManualSource(0x401008, "undefined label")])
    adapter.store_manual_sinks(sample_view, [ManualSink(0x40100C, (0,), "high"), ManualSink(0x999)])
    run("Show Manual Sources and Sinks", sample_view)
    report = bn.reports[-1]
    contents = report["contents"]
    assert "| [0x401004](binaryninja://?expr=0x401004) | main | network | the memory argument 1 of the call at 0x401004 points to |  |" in contents
    assert "| undefined label | the variables defined at 0x401008 | the active rules do not define this label |" in contents
    assert "| [0x40100c](binaryninja://?expr=0x40100c) | main | 0 | high |" in contents
    assert "| [0x999](binaryninja://?expr=0x999) | - | every argument | high |" in contents
    assert "binaryninja://" not in report["plaintext"] and "| 0x401004 | main | network |" in report["plaintext"]
    adapter.store_view_rules(sample_view, "garbage")
    run("Show Manual Sources and Sinks", sample_view)  # invalid rules: every label counts as undefined
    assert bn.reports[-1]["contents"].count("the active rules do not define this label") == 2


# ---------------------------------------------------------------------- rules


def test_reload_rules(plugin, sample_view, tmp_path):
    assert valid("Rules\\Reload Rules for This View", sample_view) is False
    run("Rules\\Reload Rules for This View", sample_view)
    assert "were not loaded from a file" in last_message()
    path = tmp_path / "rules.json"
    path.write_text('{"version": 1, "labels": [{"name": "a"}]}', encoding="utf-8")
    bn.queue_answers("get_open_filename_input", str(path))
    run("Rules\\Load Rules for This View...", sample_view)
    assert valid("Rules\\Reload Rules for This View", sample_view) is True
    path.write_text('{"version": 1, "labels": [{"name": "a"}, {"name": "b"}]}', encoding="utf-8")
    run("Rules\\Reload Rules for This View", sample_view)
    assert "Reloaded the rules from" in last_message() and "2 labels" in last_message()
    assert plugin.active_rules(sample_view).rules.label_names == ("a", "b")
    path.write_text("{broken", encoding="utf-8")
    run("Rules\\Reload Rules for This View", sample_view)
    assert "is not a valid rules file" in last_message()
    assert plugin.active_rules(sample_view).rules.label_names == ("a", "b")  # the stored copy is kept
    sample_view.store_metadata(adapter.RULES_ORIGIN_KEY, "not json")
    assert plugin.active_rules(sample_view).origin == "rules stored in this view"
    assert plugin._stored_path(sample_view) == ""
    sample_view.store_metadata(adapter.RULES_ORIGIN_KEY, '{"path": 5, "loaded": 1}')
    assert plugin.active_rules(sample_view).origin == "rules stored in this view" and plugin._stored_path(sample_view) == ""


def test_forget_rules_when_the_stored_rules_are_unreadable(plugin, sample_view):
    sample_view.store_metadata(adapter.RULES_KEY, ["not", "text"])
    bn.queue_answers("show_message_box", YES)
    run("Rules\\Forget This View's Rules...", sample_view)
    assert adapter.RULES_KEY not in sample_view.metadata


# ------------------------------------------------------------------- messages


def test_summary_texts(plugin, sample_view):
    stats = (
        ("complete", False),
        ("reason", "cancelled"),
        ("extract_thunks", 2),
        ("extract_resolved_indirect", 3),
        ("extract_unresolved_indirect", 1),
        ("extract_named_syscalls", 1),
        ("extract_relevant_skipped", 2),
        ("extract_relevant_skipped_names", "reader, parse"),
        ("extract_over_limit", 4),
        ("manual_sources", 1),
        ("manual_sinks", 2),
        ("unknown_manual_labels", 1),
        ("unknown_manual_label_names", "ghost"),
        ("unmatched_manual_sources", 1),
        ("unmatched_manual_detail", "0x10 (network, defs)"),
    )
    report = plugin.render_report(sample_view, Snapshot(stats=stats))
    for text in (
        "Propagation:** cancelled",
        "(2 thunks resolved to their targets)",
        "3 indirect calls resolved, 1 unresolved; 1 system call named",
        "2 functions that call sources or sinks were left out by the function limit\\: reader, parse",
        "(Maximum Functions, dataflow\\_labels.maxFunctions)",
        "- **Manual:** 1 source, 2 sinks",
        "labels the active rules do not define\\: ghost",
        "labeled nothing (there is no SSA definition, call argument or parameter for them)\\: 0x10 (network, defs)",
    ):
        assert text in report, text
    other = plugin.render_report(sample_view, Snapshot(stats=(("complete", False), ("reason", "weird"))))
    assert "incomplete (weird)" in other


def test_confirm_survives_a_broken_message_box(plugin, monkeypatch):
    def broken(*args):
        raise RuntimeError("no dialogs")

    monkeypatch.setattr(bn, "show_message_box", broken)
    assert plugin._confirm("Really?", default=True) is True
    assert plugin._confirm("Really?") is False


def test_labels_here_tolerates_invalid_rules(plugin, sample_view):
    run("Run Propagation", sample_view)
    adapter.store_view_rules(sample_view, "garbage")
    run("Show Labels Here", sample_view, 0x401008)
    assert "## Used here" in bn.reports[-1]["plaintext"]


def test_add_source_at_an_address_with_definitions(plugin, sample_view):
    """A plain assignment: only 'the variables defined here' is offered, so no target dialog."""
    y = il.Variable("y2")
    sample_view.add_function(0x401300, "other", instructions=[il.set_var(il.ssa(y, 1), il.const(1), address=0x401304)])
    bn.queue_answers("get_choice_input", 0)
    run("Add Source Here...", sample_view, 0x401304)
    assert adapter.load_manual_sources(sample_view) == (ManualSource(0x401304, "network"),)
    assert len([call for call in bn.interaction_calls if call[0] == "get_choice_input"]) == 1


def test_a_source_on_a_void_call_is_not_reported_as_empty(plugin, sample_view):
    """my_read(&buf) defines nothing, but the new source itself makes the call write its buffer."""
    buf = il.Variable("buf2")
    sample_view.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403040, "my_read"))
    sample_view.add_function(0x401300, "reader", instructions=[il.call([], il.imported(0x403040), [il.address_of(buf)], address=0x401304)])
    bn.queue_answers("get_choice_input", 0, 0)  # everything the call defines, network
    run("Add Source Here...", sample_view, 0x401304)
    assert adapter.load_manual_sources(sample_view) == (ManualSource(0x401304, "network"),)
    assert last_message() == "Added a manual source: the label 'network' for the variables defined at 0x401304. Run 'Run Propagation' to apply it."
    assert not any("would label nothing" in box["text"] for box in bn.message_boxes)


def test_a_run_that_labels_nothing_says_why(plugin, sample_view):
    adapter.store_view_rules(sample_view, '{"version": 1, "labels": [{"name": "x"}], "sources": [{"function": "nothing", "label": "x"}]}')
    run("Run Propagation", sample_view)
    assert "- **Warning:** no source labeled anything" in bn.reports[-1]["plaintext"]
    adapter.remove_metadata(sample_view, adapter.RULES_KEY)
    run("Run Propagation", sample_view)
    assert "no source labeled anything" not in bn.reports[-1]["plaintext"]


# ------------------------------------------------------------- scoped runs


def test_a_scoped_run_asks_before_replacing_the_whole_binary_results(plugin, sample_view):
    helper = sample_view.get_function_at(HELPER)
    run("Run Propagation", sample_view)
    full = adapter.load_snapshot(sample_view)
    assert len(full.alerts) == 2 and not full.stat("scope", "")
    bn.queue_answers("show_message_box", NO)
    run("Run Propagation from This Function", sample_view, helper)
    question = bn.message_boxes[-1]
    assert question["buttons"] == bn.MessageBoxButtonSet.YesNoButtonSet
    assert "replaces the stored results of the run over the whole binary" in question["text"]
    assert "does not see sources in the callers" in question["text"] and "Add Source Here..." in question["text"]
    assert adapter.load_snapshot(sample_view) == full  # declined: nothing changed
    assert sample_view.get_function_at(MAIN).comments[0x401008].startswith("Dataflow Labels:")
    bn.queue_answers("show_message_box", YES)
    run("Run Propagation from This Function", sample_view, helper)
    scoped = adapter.load_snapshot(sample_view)
    assert scoped.stat("scope") == "helper (0x401100)" and scoped.alerts == ()
    assert 0x401008 not in sample_view.get_function_at(MAIN).comments  # the full run's annotations were removed
    # Replacing a scoped run's results needs no question.
    count = len(bn.message_boxes)
    run("Run Propagation from This Function", sample_view, sample_view.get_function_at(MAIN))
    assert len(bn.message_boxes) == count and adapter.load_snapshot(sample_view).stat("scope") == "main (0x401000)"


def test_a_scoped_run_without_ui_or_with_unreadable_results_does_not_ask(plugin, sample_view):
    helper = sample_view.get_function_at(HELPER)
    run("Run Propagation", sample_view)
    bn.set_ui_enabled(False)
    run("Run Propagation from This Function", sample_view, helper)
    assert adapter.load_snapshot(sample_view).stat("scope") == "helper (0x401100)"
    assert bn.logs("info", "replaces the stored results") and bn.logs("info", "(no UI: yes)")
    bn.set_ui_enabled(True)
    sample_view.store_metadata(adapter.SNAPSHOT_KEY, "garbage")
    count = len(bn.message_boxes)
    run("Run Propagation from This Function", sample_view, helper)
    assert len(bn.message_boxes) == count and adapter.load_snapshot(sample_view).stat("scope") == "helper (0x401100)"


def test_the_scoped_command_says_it_replaces_results():
    (entry,) = [item for item in plugin_module.COMMANDS if item[1] == "Run Propagation from This Function"]
    assert "replaces the stored results" in entry[2]


# ------------------------------------------------------------- recorded settings


def test_export_json_records_the_analysis_settings(plugin, sample_view, tmp_path):
    bn.Settings().set_bool("dataflow_labels.unknownCallWrites", True)
    run("Run Propagation", sample_view)
    path = tmp_path / "alerts.json"
    bn.queue_answers("get_save_filename_input", str(path))
    run("Export Alerts as JSON...", sample_view)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["settings"] == {
        "address_taint": True,
        "max_contexts": 8,
        "max_functions": 5000,
        "max_iterations": 5000000,
        "max_variables": 2000000,
        "track_memory": False,
        "unknown_calls": "propagate",
        "unknown_writes": True,
    }


def test_unknown_call_writes_reach_the_run(plugin, sample_view):
    assert plugin.build_request(sample_view).extract.unknown_writes is False
    bn.Settings().set_bool("dataflow_labels.unknownCallWrites", True)
    request = plugin.build_request(sample_view)
    assert request.extract.unknown_writes is True and request.extract.deep_writes_args is not None
    assert dict(request.settings)["unknown_writes"] is True


# ------------------------------------------------------------------- wording


def test_counts_in_the_report_are_pluralized(plugin, sample_view):
    snapshot = Snapshot(
        stats=(
            ("iterations", 1),
            ("contexts", 1),
            ("extract_over_limit", 1),
            ("extract_relevant_skipped", 1),
            ("extract_relevant_skipped_names", "handler"),
            ("extract_without_il", 1),
            ("extract_failed", 1),
            ("skipped_functions", 1),
            ("extract_resolved_indirect", 1),
            ("extract_unresolved_indirect", 2),
        )
    )
    report = plugin.render_report(sample_view, snapshot)
    for text in (
        "complete; 1 iteration, 1 context",
        "1 function beyond the function limit was not analyzed",
        "1 function that calls sources or sinks was left out by the function limit\\: handler",
        "1 function had no MLIL SSA and was not analyzed",
        "1 function could not be read and was not analyzed",
        "1 function did not fit the variable budget; calls to it were treated as calls to unanalyzed code",
        "1 indirect call resolved, 2 unresolved",
    ):
        assert text in report, text
    plural = Snapshot(stats=(("iterations", 2), ("contexts", 0), ("extract_without_il", 3), ("skipped_functions", 2)))
    report = plugin.render_report(sample_view, plural)
    assert "2 iterations, 0 contexts" in report and "3 functions had no MLIL SSA and were not analyzed" in report
    assert "calls to them were treated" in report


def test_results_of_older_versions_are_compared_without_settings(plugin, sample_view):
    """A snapshot without recorded settings used the old fingerprint: it is not stale just because of the upgrade."""
    run("Run Propagation", sample_view)
    snapshot = adapter.load_snapshot(sample_view)
    old_stats = tuple(
        (key, plugin._current_fingerprint(sample_view, settings=False) if key == "config_fingerprint" else value)
        for key, value in snapshot.stats
        if not key.startswith("setting_")
    )
    old = Snapshot(snapshot.labels, snapshot.variables, snapshot.alerts, snapshot.annotations, old_stats)
    assert "changed since this run" not in plugin.render_report(sample_view, old)
    assert "Settings:" not in plugin.render_report(sample_view, old)
    adapter.store_manual_sources(sample_view, [ManualSource(0x401004, "file")])
    assert "changed since this run" in plugin.render_report(sample_view, old)
