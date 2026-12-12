"""The entry point must work under whatever folder name Binary Ninja uses."""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_root(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package_name():
    name = "installed_" + uuid.uuid4().hex[:12]
    yield name
    for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        del sys.modules[key]


def _plugin(package_name: str):
    return sys.modules[f"{package_name}.dataflow_labels.plugin"]


def test_registers_under_a_random_package_name(package_name):
    _load_root(package_name)
    names = bn.PluginCommand.names()
    assert len(names) == len(set(names)) == 18
    assert "Dataflow Labels\\Run Propagation" in names
    assert "Dataflow Labels\\Show Labels Here" in names
    assert {entry["kind"] for entry in bn.PluginCommand.registered} == {"global", "address", "function"}
    plugin = _plugin(package_name)
    assert plugin._REGISTERED is True
    assert bn.Settings.groups == {"dataflow_labels": "Dataflow Labels"}
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    # The modules really live under the random name: nothing was hardcoded.
    for module in ("plugin", "bn_adapter", "core.engine", "core.models", "core.sinks", "core.reporter", "core.lattice"):
        assert f"{package_name}.dataflow_labels.{module}" in sys.modules, module
    assert "dataflow_labels.plugin" not in sys.modules or sys.modules["dataflow_labels.plugin"] is not plugin


def test_second_register_call_is_a_no_op(package_name):
    _load_root(package_name)
    plugin = _plugin(package_name)
    registered = list(bn.PluginCommand.registered)
    schema = dict(bn.Settings.schema)
    assert plugin.register() is False
    assert plugin.register() is False
    assert bn.PluginCommand.registered == registered
    assert bn.Settings.schema == schema


def test_missing_binaryninja_is_tolerated(package_name, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    _load_root(package_name)  # outside Binary Ninja there is nothing to load: silently skipped
    assert bn.PluginCommand.registered == []
    assert capsys.readouterr().err == ""


def test_a_broken_installation_fails_the_load(package_name, monkeypatch):
    """Any other import failure is raised, so Binary Ninja reports the plugin as failed instead of loading nothing."""
    monkeypatch.setitem(sys.modules, f"{package_name}.dataflow_labels.core.engine", None)
    with pytest.raises(ImportError, match="core.engine"):
        _load_root(package_name)
    assert bn.PluginCommand.registered == []


def test_importing_the_entry_point_on_its_own_does_nothing(capsys):
    """Outside a package (no __package__) the relative import cannot work: skipped silently, nothing raised."""
    spec = importlib.util.spec_from_file_location(
        "standalone_" + uuid.uuid4().hex[:12], os.path.join(ROOT, "__init__.py"), submodule_search_locations=None
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.__package__
    assert bn.PluginCommand.registered == [] and capsys.readouterr() == ("", "")


def test_registered_commands_work_under_the_random_name(package_name, sample_view):
    _load_root(package_name)
    bn.PluginCommand.find("Dataflow Labels\\Run Propagation")["action"](sample_view)
    assert bn.reports and "system (command execution)" in bn.reports[-1]["contents"]
