"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "dataflow_labels"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["get_save_filename_input", "get_open_filename_input", "get_choice_input", "show_message_box", "show_markdown_report"],
    "mainthread.py": ["execute_on_main_thread", "execute_on_main_thread_and_wait"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address", "register_for_function"],
    ("settings.py", "Settings"): ["__init__", "register_group", "register_setting", "contains", "get_bool", "get_integer", "get_string", "set_bool", "set_integer", "set_string"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("highlight.py", "HighlightColor"): ["__init__"],
    ("binaryview.py", "BinaryView"): [
        "read",
        "query_metadata",
        "remove_metadata",
        "undoable_transaction",
        "get_function_at",
        "get_functions_containing",
        "get_symbol_at",
        "get_comment_at",
        "set_comment_at",
        "get_tag_type",
        "create_tag_type",
        "get_segment_at",
        "get_data_var_at",
        "get_previous_data_var_before",
        "get_callees",
        "get_system_call_name",
    ],
    ("function.py", "Function"): [
        "get_comment_at",
        "set_comment_at",
        "get_instr_highlight",
        "set_user_instr_highlight",
        "add_tag",
        "get_tags_at",
        "remove_user_address_tag",
    ],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["functions", "file", "analysis_progress", "store_metadata"],
    ("function.py", "Function"): [
        "callee_addresses",
        "callees",
        "parameter_vars",
        "mlil",
        "symbol",
        "start",
        "is_thunk",
        "has_variable_arguments",
        "type",
        "platform",
        "name",
    ],
    ("filemetadata.py", "FileMetadata"): ["filename", "original_filename", "session_id"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled", "can_cancel"],
}
ENUMS = [
    "HighlightColorStyle",
    "HighlightStandardColor",
    "MessageBoxButtonResult",
    "MessageBoxButtonSet",
    "MessageBoxIcon",
    "SegmentFlag",
    "SymbolType",
    "SettingsScope",
    "TypeClass",
    "AnalysisState",
]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[: len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in defined | annotated, f"{cls}.{name} is not defined by the real API"


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def _names_the_plugin_uses():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "bn"
                and isinstance(node.args[1], ast.Constant)
            ):
                used.add(node.args[1].value)
    return used


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = _names_the_plugin_uses()
    used |= {f"log_{level}" for level in ("debug", "info", "warn", "error")}  # reached through getattr(bn, function)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "HighlightColor", "execute_on_main_thread_and_wait"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "get_save_filename_input": ("interaction.py", None, "get_save_filename_input"),
        "get_open_filename_input": ("interaction.py", None, "get_open_filename_input"),
        "get_choice_input": ("interaction.py", None, "get_choice_input"),
        "HighlightColor": ("highlight.py", "HighlightColor", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
        "BackgroundTaskThread": ("plugin.py", "BackgroundTaskThread", "__init__"),
    }
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            name = node.func.attr
            if isinstance(owner, ast.Attribute) and isinstance(owner.value, ast.Name) and owner.value.id == "bn":
                name = f"{owner.attr}.{name}"  # bn.BackgroundTaskThread.__init__(self, ...)
            elif not (isinstance(owner, ast.Name) and owner.id == "bn"):
                continue
            key = name.split(".")[0]
            if key not in targets:
                continue
            seen.add(key)
            module, cls, function = targets[key]
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            params = [p for p in _real_params(real) if p != "handle"]
            positional = len(node.args) - (1 if name.endswith(".__init__") else 0)  # the explicit self
            assert positional <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"show_message_box", "get_save_filename_input", "HighlightColor", "BackgroundTaskThread"} <= seen


def test_metadata_is_stored_with_key_and_value_only():
    """The real ``store_metadata`` takes flags third: the plugin passes only the key and the value."""
    real = next(n for n in _class(_tree("binaryview.py"), "BinaryView").body if isinstance(n, ast.FunctionDef) and n.name == "store_metadata")
    assert _real_params(real)[:2] == ["key", "md"]
    calls = 0
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "store_metadata":
                assert len(node.args) == 2 and not node.keywords
                calls += 1
    assert calls >= 5


def test_the_real_undo_transaction_reverts_on_exceptions():
    """replace_annotations relies on it, as the fake models it: a failure while storing the results undoes the run's edits."""
    view = next(n for n in _class(_tree("binaryview.py"), "BinaryView").body if isinstance(n, ast.FunctionDef) and n.name == "undoable_transaction")
    assert any(isinstance(node, ast.Attribute) and node.attr == "undoable_transaction" for node in ast.walk(view))
    method = next(n for n in _class(_tree("filemetadata.py"), "FileMetadata").body if isinstance(n, ast.FunctionDef) and n.name == "undoable_transaction")
    handlers = [node for node in ast.walk(method) if isinstance(node, ast.ExceptHandler)]
    assert handlers and any(
        isinstance(node, ast.Attribute) and node.attr == "revert_undo_actions" for handler in handlers for node in ast.walk(handler)
    )
    assert any(isinstance(node, ast.Attribute) and node.attr == "commit_undo_actions" for node in ast.walk(method))
