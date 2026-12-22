"""A small, inspectable stand-in for the Binary Ninja Python API.

Only what Dataflow Labels uses is modelled, with the real signatures
(``binaryninja`` 6.x).  Everything records what happened so tests can assert
on it, and :func:`reset` returns the module to a pristine state.

This stand-in was written for these tests and contains no Binary Ninja code:
it repeats only the public names, signatures and enum values the plugin needs
to interoperate with the real API.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
from typing import Any, Callable, Iterator

from . import mediumlevelil
from .enums import (
    AnalysisState,
    HighlightColorStyle,
    HighlightStandardColor,
    LogLevel,
    MediumLevelILOperation,
    MessageBoxButtonResult,
    MessageBoxButtonSet,
    MessageBoxIcon,
    RegisterValueType,
    SectionSemantics,
    SegmentFlag,
    SettingsScope,
    SymbolType,
    TypeClass,
)
from .mediumlevelil import (
    ILIntrinsic,
    MediumLevelILBasicBlock,
    MediumLevelILFunction,
    MediumLevelILInstruction,
    ParameterVariables,
    SSAVariable,
    Variable,
)

FAKE = True

__all__ = [
    "AnalysisProgress",
    "AnalysisState",
    "BackgroundTask",
    "BackgroundTaskThread",
    "BinaryView",
    "BoolWithConfidence",
    "DataVariable",
    "FileMetadata",
    "Function",
    "HighlightColor",
    "HighlightColorStyle",
    "HighlightStandardColor",
    "ILIntrinsic",
    "LogLevel",
    "MediumLevelILBasicBlock",
    "MediumLevelILFunction",
    "MediumLevelILInstruction",
    "MediumLevelILOperation",
    "MessageBoxButtonResult",
    "MessageBoxButtonSet",
    "MessageBoxIcon",
    "ParameterVariables",
    "PluginCommand",
    "PossibleValueSet",
    "RegisterValue",
    "RegisterValueType",
    "SSAVariable",
    "Section",
    "SectionSemantics",
    "Segment",
    "SegmentFlag",
    "Settings",
    "SettingsScope",
    "FunctionParameter",
    "Symbol",
    "SymbolType",
    "Tag",
    "TagType",
    "Type",
    "TypeClass",
    "Variable",
    "core_ui_enabled",
    "execute_on_main_thread",
    "execute_on_main_thread_and_wait",
    "get_choice_input",
    "get_open_filename_input",
    "get_save_filename_input",
    "get_text_line_input",
    "log_alert",
    "log_debug",
    "log_error",
    "log_info",
    "log_warn",
    "mediumlevelil",
    "queue_answers",
    "reset",
    "set_ui_enabled",
    "show_markdown_report",
    "show_message_box",
    "show_plain_text_report",
]


# ------------------------------------------------------------------- logging

log_messages: list[tuple[str, str]] = []
"""``(level, text)`` for every message logged."""


def _log(level: str, text: Any, logger: str = "") -> None:
    log_messages.append((level, str(text)))


def log_debug(text: Any, logger: str = "") -> None:
    _log("debug", text, logger)


def log_info(text: Any, logger: str = "") -> None:
    _log("info", text, logger)


def log_warn(text: Any, logger: str = "") -> None:
    _log("warn", text, logger)


def log_error(text: Any, logger: str = "") -> None:
    _log("error", text, logger)


def log_alert(text: Any, logger: str = "") -> None:
    _log("alert", text, logger)


def logs(level: str | None = None, contains: str = "") -> list[str]:
    """Logged texts filtered by level and substring."""
    return [text for lvl, text in log_messages if (level is None or lvl == level) and contains in text]


# ------------------------------------------------------------------ UI state

_ui_enabled = True


def core_ui_enabled() -> bool:
    return _ui_enabled


def set_ui_enabled(value: bool) -> None:
    global _ui_enabled
    _ui_enabled = bool(value)


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    func()


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    func()


# --------------------------------------------------------------- highlights


class HighlightColor:
    """Mirror of ``binaryninja.highlight.HighlightColor`` (same constructor rules)."""

    def __init__(
        self,
        color: HighlightStandardColor | None = None,
        mix_color: HighlightStandardColor | None = None,
        mix: int | None = None,
        red: int | None = None,
        green: int | None = None,
        blue: int | None = None,
        alpha: int = 255,
    ) -> None:
        for value in (mix, red, green, blue, alpha):
            if value is not None and not (isinstance(value, int) and 0 <= value <= 255):
                raise ValueError(f"highlight component out of range: {value!r}")
        self.color = HighlightStandardColor.NoHighlightColor
        self.mix_color = HighlightStandardColor.NoHighlightColor
        self.mix = 0
        self.red = self.green = self.blue = 0
        if red is not None and green is not None and blue is not None:
            self.style = HighlightColorStyle.CustomHighlightColor
            self.red, self.green, self.blue = red, green, blue
        elif mix_color is not None and mix is not None:
            self.style = HighlightColorStyle.MixedHighlightColor
            self.color = HighlightStandardColor(color if color is not None else 0)
            self.mix_color = HighlightStandardColor(mix_color)
            self.mix = mix
        else:
            self.style = HighlightColorStyle.StandardHighlightColor
            self.color = HighlightStandardColor(color if color is not None else 0)
        self.alpha = alpha

    def _key(self) -> tuple[Any, ...]:
        return (self.style, self.color, self.mix_color, self.mix, self.red, self.green, self.blue, self.alpha)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, HighlightColor) and other._key() == self._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        return f"<HighlightColor {self.style.name} {self.color.name} mix={self.mix_color.name}/{self.mix} rgb={self.red},{self.green},{self.blue} a={self.alpha}>"


def _as_highlight(color: Any) -> HighlightColor:
    if isinstance(color, HighlightColor):
        return color
    if isinstance(color, HighlightStandardColor):
        return HighlightColor(color=color)
    raise TypeError(f"expected HighlightColor or HighlightStandardColor, not {type(color).__name__}")


# -------------------------------------------------------------- PluginCommand


class PluginCommand:
    """Records registrations in ``PluginCommand.registered``."""

    registered: list[dict[str, Any]] = []

    @classmethod
    def _record(cls, kind: str, name: str, description: str, action: Any, is_valid: Any) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("name must be a non-empty str")
        if not isinstance(description, str):
            raise TypeError("description must be a str")
        if not callable(action):
            raise TypeError("action must be callable")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable or None")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action, "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("global", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("function", name, description, action, is_valid)

    @classmethod
    def names(cls) -> list[str]:
        return [entry["name"] for entry in cls.registered]

    @classmethod
    def find(cls, name: str) -> dict[str, Any]:
        for entry in cls.registered:
            if entry["name"] == name:
                return entry
        raise KeyError(name)

    @classmethod
    def reset(cls) -> None:
        cls.registered.clear()


# ------------------------------------------------------------------- Settings


class Settings:
    """Dict-backed settings shared by every instance (like the default instance)."""

    groups: dict[str, str] = {}
    schema: dict[str, dict[str, Any]] = {}
    values: dict[str, Any] = {}
    resource_values: dict[tuple[int, str], Any] = {}
    _types = {"array", "boolean", "number", "string", "object"}

    def __init__(self, instance_id: str = "default") -> None:
        self.instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        if not isinstance(group, str) or not group or not isinstance(title, str) or not title:
            return False
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if not isinstance(key, str) or "." not in key or key in Settings.schema:
            return False
        if key.split(".", 1)[0] not in Settings.groups:
            return False
        try:
            parsed = json.loads(properties)
        except (TypeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
        if not all(isinstance(parsed.get(name), str) and parsed.get(name) for name in ("title", "type", "description")):
            return False
        kind = parsed["type"]
        if kind not in self._types:
            return False
        default = parsed.get("default")
        if kind == "boolean" and default is not None and not isinstance(default, bool):
            return False
        if kind == "number":
            if default is not None and (isinstance(default, bool) or not isinstance(default, (int, float))):
                return False
            low, high = parsed.get("minValue"), parsed.get("maxValue")
            if low is not None and high is not None and low > high:
                return False
            if default is not None and ((low is not None and default < low) or (high is not None and default > high)):
                return False
        if kind == "string":
            if default is not None and not isinstance(default, str):
                return False
            options = parsed.get("enum")
            if options is not None:
                if not isinstance(options, list) or default not in options:
                    return False
                descriptions = parsed.get("enumDescriptions")
                if descriptions is not None and len(descriptions) != len(options):
                    return False
        Settings.schema[key] = parsed
        return True

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str, resource: Any, fallback: Any) -> Any:
        if resource is not None and (id(resource), key) in Settings.resource_values:
            return Settings.resource_values[(id(resource), key)]
        if key in Settings.values:
            return Settings.values[key]
        if key in Settings.schema:
            return Settings.schema[key].get("default", fallback)
        return fallback

    def get_bool(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return bool(self._get(key, resource, False))

    def get_integer(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> int:
        return int(self._get(key, resource, 0))

    def get_string(self, key: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> str:
        return str(self._get(key, resource, ""))

    def _set(self, key: str, value: Any, resource: Any) -> bool:
        if key not in Settings.schema:
            return False
        if resource is not None:
            Settings.resource_values[(id(resource), key)] = value
        else:
            Settings.values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource)

    def set_integer(self, key: str, value: int, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource)

    def set_string(self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource)

    @classmethod
    def reset(cls) -> None:
        cls.groups.clear()
        cls.schema.clear()
        cls.values.clear()
        cls.resource_values.clear()


# ----------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        self._progress = initial_progress_text
        self.progress_history = [initial_progress_text]
        self.can_cancel = can_cancel
        self._cancelled = False
        self.finished = False

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)
        self.progress_history.append(self._progress)
        limit = BackgroundTaskThread.cancel_after_updates
        if limit is not None and len(self.progress_history) - 1 >= limit:
            self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        if value:
            self._cancelled = True

    def cancel(self) -> None:
        self._cancelled = True

    def finish(self) -> None:
        self.finished = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests are deterministic."""

    started: list[BackgroundTaskThread] = []
    cancel_after_updates: int | None = None
    """Test hook: tasks report ``cancelled`` after this many progress updates."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: float | None = None) -> None:
        pass


# ---------------------------------------------------------------- interaction

_answers: dict[str, list[Any]] = {}
interaction_calls: list[tuple[str, tuple[Any, ...]]] = []
reports: list[dict[str, Any]] = []
message_boxes: list[dict[str, Any]] = []


def queue_answers(function_name: str, *values: Any) -> None:
    """Script the next return values of an interaction function."""
    _answers.setdefault(function_name, []).extend(values)


def _answer(function_name: str, default: Any = None) -> Any:
    queue = _answers.get(function_name)
    if queue:
        return queue.pop(0)
    return default


def get_text_line_input(prompt: str, title: str) -> bytes | None:
    interaction_calls.append(("get_text_line_input", (prompt, title)))
    value = _answer("get_text_line_input")
    return value.encode("utf-8") if isinstance(value, str) else value


def get_choice_input(prompt: str, title: str, choices: list[str]) -> int | None:
    for choice in choices:
        str(choice).encode("charmap")  # the real API encodes the choices like this
    interaction_calls.append(("get_choice_input", (prompt, title, list(choices))))
    return _answer("get_choice_input")


def get_open_filename_input(prompt: str, ext: str = "") -> str | None:
    interaction_calls.append(("get_open_filename_input", (prompt, ext)))
    return _answer("get_open_filename_input")


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> str | None:
    interaction_calls.append(("get_save_filename_input", (prompt, ext, default_name)))
    return _answer("get_save_filename_input")


def show_message_box(
    title: str,
    text: str,
    buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
    icon: MessageBoxIcon = MessageBoxIcon.InformationIcon,
) -> MessageBoxButtonResult:
    message_boxes.append({"title": title, "text": text, "buttons": buttons, "icon": icon})
    default = MessageBoxButtonResult.OKButton if buttons == MessageBoxButtonSet.OKButtonSet else MessageBoxButtonResult.NoButton
    return _answer("show_message_box", default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext})


def show_plain_text_report(title: str, contents: str) -> None:
    reports.append({"kind": "text", "title": title, "contents": contents, "plaintext": contents})


# ----------------------------------------------------------- small values


class BoolWithConfidence:
    """Mirror of ``binaryninja.types.BoolWithConfidence`` (``value`` and ``bool()``)."""

    def __init__(self, value: bool, confidence: int = 255) -> None:
        self.value = bool(value)
        self.confidence = confidence

    def __bool__(self) -> bool:
        return self.value


class RegisterValue:
    """Mirror of ``binaryninja.variable.RegisterValue``: ``type`` and ``value``."""

    def __init__(self, type: RegisterValueType = RegisterValueType.UndeterminedValue, value: int = 0) -> None:
        self.type = RegisterValueType(type)
        self.value = value


class PossibleValueSet:
    """Mirror of ``binaryninja.variable.PossibleValueSet``: ``type``, ``value`` and ``values``."""

    def __init__(self, type: RegisterValueType = RegisterValueType.UndeterminedValue, value: int = 0, values: Any = ()) -> None:
        self.type = RegisterValueType(type)
        self.value = value
        self.values = set(values)


class AnalysisProgress:
    def __init__(self, state: AnalysisState = AnalysisState.IdleState, count: int = 0, total: int = 0) -> None:
        self.state = AnalysisState(state)
        self.count = count
        self.total = total


class Type:
    """Mirror of the parts of ``binaryninja.types.Type`` the plugin reads.

    ``type_class`` (a :class:`TypeClass`), ``const`` (a
    :class:`BoolWithConfidence`), ``confidence``, ``target`` (pointers),
    ``element_type`` (arrays) and ``parameters`` (functions: a list of
    :class:`FunctionParameter`).  The class methods build them like
    ``Type.int``/``Type.pointer``/``Type.function``.
    """

    def __init__(
        self,
        type_class: TypeClass,
        *,
        const: bool = False,
        confidence: int = 255,
        target: "Type | None" = None,
        element_type: "Type | None" = None,
        parameters: Any = None,
    ) -> None:
        self.type_class = TypeClass(type_class)
        self.const = BoolWithConfidence(const)
        self.confidence = confidence
        if target is not None:
            self.target = target
        if element_type is not None:
            self.element_type = element_type
        if parameters is not None:
            self.parameters = list(parameters)

    @classmethod
    def int(cls, width: int = 4, sign: bool = True, *, const: bool = False, confidence: int = 255) -> "Type":
        return cls(TypeClass.IntegerTypeClass, const=const, confidence=confidence)

    @classmethod
    def char(cls, *, const: bool = False) -> "Type":
        return cls(TypeClass.IntegerTypeClass, const=const)

    @classmethod
    def void(cls) -> "Type":
        return cls(TypeClass.VoidTypeClass)

    @classmethod
    def pointer(cls, arch: Any, target: "Type", *, const: bool = False, confidence: int = 255) -> "Type":
        return cls(TypeClass.PointerTypeClass, target=target, const=const, confidence=confidence)

    @classmethod
    def array(cls, element_type: "Type", count: int) -> "Type":
        return cls(TypeClass.ArrayTypeClass, element_type=element_type)

    @classmethod
    def function(cls, ret: "Type | None" = None, params: Any = ()) -> "Type":
        return cls(TypeClass.FunctionTypeClass, parameters=[item if isinstance(item, FunctionParameter) else FunctionParameter(item) for item in params])


class FunctionParameter:
    """Mirror of ``binaryninja.types.FunctionParameter`` (``type`` and ``name``)."""

    def __init__(self, type: Type, name: str = "") -> None:
        self.type = type
        self.name = name


class DataVariable:
    """A data variable: ``address``, a width (``len()``) and optionally its ``type``."""

    def __init__(self, address: int, width: int, type: Type | None = None) -> None:
        self.address = address
        self.width = width
        if type is not None:
            self.type = type

    def __len__(self) -> int:
        return self.width


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    def __init__(self, tag_type: TagType, data: str) -> None:
        self.type = tag_type
        self.data = data

    def __repr__(self) -> str:
        return f"<tag {self.type.name}: {self.data!r}>"


# ---------------------------------------------------------------- symbols


class Symbol:
    """Mirror of ``binaryninja.Symbol(sym_type, addr, short_name, full_name, raw_name)``."""

    def __init__(
        self,
        sym_type: SymbolType | str,
        addr: int,
        short_name: str,
        full_name: str | None = None,
        raw_name: str | None = None,
    ) -> None:
        self.type = SymbolType[sym_type] if isinstance(sym_type, str) else SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name

    @property
    def name(self) -> str:
        return self.full_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.full_name!r} @ {self.address:#x}>"


# ------------------------------------------------------------ files and undo


class FileMetadata:
    """File metadata with a working undo journal for comments and highlights."""

    _sessions = itertools.count(1)

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self.session_id = next(FileMetadata._sessions)
        self.events: list[tuple[str, int]] = []
        self.undo_stack: list[list[Callable[[], None]]] = []
        self._journal: list[Callable[[], None]] | None = None
        self._transactions = itertools.count(1)

    def record(self, undo: Callable[[], None]) -> None:
        if self._journal is not None:
            self._journal.append(undo)
        else:
            self.undo_stack.append([undo])

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[int]:
        if self._journal is not None:
            raise RuntimeError("the fake does not support nested undo transactions")
        ident = next(self._transactions)
        self._journal = []
        self.events.append(("begin", ident))
        try:
            yield ident
        except BaseException:
            journal, self._journal = self._journal, None
            for undo in reversed(journal):
                undo()
            self.events.append(("revert", ident))
            raise
        journal, self._journal = self._journal, None
        if journal:
            self.undo_stack.append(journal)
        self.events.append(("commit", ident))

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        for undo in reversed(self.undo_stack.pop()):
            undo()
        return True


# --------------------------------------------------------------------- views


class Segment:
    def __init__(self, start: int, length: int, flags: int = SegmentFlag.SegmentReadable) -> None:
        self.start = start
        self.length = length
        self.end = start + length
        self.flags = SegmentFlag(flags)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    def __contains__(self, addr: int) -> bool:
        return self.start <= addr < self.end


class Section:
    def __init__(self, name: str, start: int, length: int, semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.end = start + length
        self.semantics = semantics


class Function:
    """A function whose ``mlil.ssa_form`` holds the given MLIL SSA instructions."""

    def __init__(
        self,
        view: BinaryView,
        start: int,
        name: str | None = None,
        *,
        instructions: Any = (),
        parameter_vars: Any = (),
        size: int = 0x100,
        symbol_type: SymbolType = SymbolType.FunctionSymbol,
        mlil_error: BaseException | None = None,
        mlil_missing: bool = False,
        ssa_missing: bool = False,
        expose_instructions: bool = True,
        fail_after: int | None = None,
        blocks: Any = None,
        variadic: bool = False,
        is_thunk: bool | None = None,
        platform: Any = None,
        type: Type | None = None,
    ) -> None:
        self.view = view
        self.start = start
        self.size = size
        self.symbol = Symbol(symbol_type, start, name if name is not None else f"sub_{start:x}")
        self.parameter_vars = ParameterVariables(parameter_vars)
        self._ssa = MediumLevelILFunction(
            self, instructions, is_ssa=True, expose_instructions=expose_instructions, fail_after=fail_after, blocks=blocks
        )
        self.has_variable_arguments = BoolWithConfidence(variadic)
        if is_thunk is not None:
            self.is_thunk = is_thunk
        if type is not None:
            self.type = type
        self.platform = platform
        self.tags: dict[int, list[Tag]] = {}
        self._mlil = MediumLevelILFunction(self, (), ssa_form=None if ssa_missing else self._ssa)
        self.mlil_error = mlil_error
        self.mlil_missing = mlil_missing
        self.comments: dict[int, str] = {}
        self.highlights: dict[int, HighlightColor] = {}

    @property
    def name(self) -> str:
        return self.symbol.full_name

    @property
    def mlil(self) -> MediumLevelILFunction | None:
        if self.mlil_error is not None:
            raise self.mlil_error
        if self.mlil_missing:
            return None
        return self._mlil

    @property
    def medium_level_il(self) -> MediumLevelILFunction | None:
        return self.mlil

    @property
    def lowest_address(self) -> int:
        return self.start

    @property
    def highest_address(self) -> int:
        return self.start + self.size - 1

    def __contains__(self, addr: int) -> bool:
        return self.start <= addr < self.start + self.size

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if not isinstance(comment, str):
            raise TypeError("comment must be a str")
        old = self.comments.get(addr)
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)
        self.view.file.record(lambda: self._restore_comment(addr, old))

    def _restore_comment(self, addr: int, old: str | None) -> None:
        if old is None:
            self.comments.pop(addr, None)
        else:
            self.comments[addr] = old

    def get_instr_highlight(self, addr: int, arch: Any = None) -> HighlightColor:
        # Like the real core: a fresh HighlightColor built from the BNHighlightColor struct, whose
        # color and mix_color fields are c_uint8, so they read back as plain ints (not enum members).
        stored = self.highlights.get(addr, HighlightColor(color=HighlightStandardColor.NoHighlightColor))
        result = copy.copy(stored)
        result.color = int(stored.color)
        result.mix_color = int(stored.mix_color)
        return result

    def set_user_instr_highlight(self, addr: int, color: Any, arch: Any = None) -> None:
        value = _as_highlight(color)
        old = self.highlights.get(addr)
        if value.style == HighlightColorStyle.StandardHighlightColor and value.color == HighlightStandardColor.NoHighlightColor:
            self.highlights.pop(addr, None)
        else:
            self.highlights[addr] = value
        self.view.file.record(lambda: self._restore_highlight(addr, old))

    def _restore_highlight(self, addr: int, old: HighlightColor | None) -> None:
        if old is None:
            self.highlights.pop(addr, None)
        else:
            self.highlights[addr] = old

    # -- tags (like Function.add_tag / get_tags_at / remove_user_address_tag) ------------

    def add_tag(self, tag_type: str, data: str, addr: int | None = None, auto: bool = False, arch: Any = None) -> None:
        kind = self.view.get_tag_type(tag_type)
        if kind is None:
            return
        tag = Tag(kind, data)
        key = self.start if addr is None else addr
        self.tags.setdefault(key, []).append(tag)
        self.view.file.record(lambda: self._drop_tag(key, tag))

    def _drop_tag(self, key: int, tag: Tag) -> None:
        bucket = self.tags.get(key, [])
        if tag in bucket:
            bucket.remove(tag)
        if not bucket:
            self.tags.pop(key, None)

    def get_tags_at(self, addr: int, arch: Any = None, auto: bool | None = None) -> list[Tag]:
        return list(self.tags.get(addr, []))

    def remove_user_address_tag(self, addr: int, tag: Tag, arch: Any = None) -> None:
        bucket = self.tags.get(addr, [])
        if tag in bucket:
            self._drop_tag(addr, tag)
            self.view.file.record(lambda: self.tags.setdefault(addr, []).append(tag))

    # -- call graph ------------------------------------------------------------------

    @property
    def callee_addresses(self) -> list[int]:
        """Constant targets of the calls in this function's MLIL SSA."""
        result = []
        for instruction in self._ssa._instructions:
            dest = getattr(instruction, "dest", None)
            if "CALL" in instruction.operation.name and dest is not None and isinstance(getattr(dest, "constant", None), int):
                result.append(dest.constant)
        return sorted(set(result))

    def __repr__(self) -> str:
        return f"<func: {self.name}@{self.start:#x}>"


class BinaryView:
    """Bytearray-backed view with functions, symbols, comments and metadata."""

    def __init__(
        self,
        data: bytes = b"",
        *,
        start: int = 0,
        file: FileMetadata | None = None,
        view_type: str = "Raw",
        segments: Any = (),
        sections: Any = (),
    ) -> None:
        self.file = file if file is not None else FileMetadata()
        self._data = bytearray(data)
        self._start = start
        self.view_type = view_type
        self._segments = list(segments)
        self._sections = {section.name: section for section in sections}
        self._functions: dict[int, Function] = {}
        self._symbols: dict[int, list[Symbol]] = {}
        self.comments: dict[int, str] = {}
        self.metadata: dict[str, Any] = {}
        self.functions_error: BaseException | None = None
        self.tag_types: dict[str, TagType] = {}
        self.user_call_targets: dict[int, list[int]] = {}
        self.system_calls: dict[int, str] = {}
        self.data_vars: dict[int, DataVariable] = {}
        self.analysis_progress = AnalysisProgress()

    def __repr__(self) -> str:
        return f"<BinaryView {self.view_type} {self.start:#x}-{self.end:#x}>"

    # -- geometry and bytes ------------------------------------------------------

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    def read(self, addr: int, length: int) -> bytes:
        if addr < 0 or length < 0:
            raise ValueError("a negative address or length cannot be read")
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data):
            return b""
        return bytes(self._data[offset : offset + length])

    def write(self, addr: int, data: bytes) -> int:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("Must be bytes or bytearray")
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data):
            return 0
        count = min(len(data), len(self._data) - offset)
        self._data[offset : offset + count] = data[:count]
        return count

    @property
    def segments(self) -> list[Segment]:
        return list(self._segments)

    def get_segment_at(self, addr: int) -> Segment | None:
        return next((segment for segment in self._segments if addr in segment), None)

    @property
    def sections(self) -> dict[str, Section]:
        return dict(self._sections)

    def get_sections_at(self, addr: int) -> list[Section]:
        return [section for section in self._sections.values() if section.start <= addr < section.end]

    # -- functions and symbols ---------------------------------------------------

    def add_function(self, start: int, name: str | None = None, **kwargs: Any) -> Function:
        func = Function(self, start, name, **kwargs)
        self._functions[start] = func
        self.define_user_symbol(func.symbol)
        return func

    def remove_function(self, func: Function) -> None:
        self._functions.pop(func.start, None)

    @property
    def functions(self) -> list[Function]:
        if self.functions_error is not None:
            raise self.functions_error
        return [self._functions[start] for start in sorted(self._functions)]

    def get_function_at(self, addr: int, plat: Any = None) -> Function | None:
        return self._functions.get(addr)

    def get_functions_containing(self, addr: int, plat: Any = None) -> list[Function]:
        return [func for func in self.functions if addr in func]

    def define_user_symbol(self, sym: Symbol) -> None:
        bucket = self._symbols.setdefault(sym.address, [])
        bucket[:] = [existing for existing in bucket if existing.full_name != sym.full_name]
        bucket.append(sym)

    define_auto_symbol = define_user_symbol

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Symbol | None:
        bucket = self._symbols.get(addr)
        return bucket[0] if bucket else None

    @property
    def symbols(self) -> dict[str, list[Symbol]]:
        result: dict[str, list[Symbol]] = {}
        for bucket in self._symbols.values():
            for sym in bucket:
                result.setdefault(sym.full_name, []).append(sym)
        return result

    def get_callees(self, addr: int, func: Any = None, arch: Any = None) -> list[int]:
        return list(self.user_call_targets.get(addr, []))

    def get_system_call_name(self, id: int, platform: Any = None) -> str | None:
        return self.system_calls.get(id)

    def get_data_var_at(self, addr: int) -> DataVariable | None:
        return self.data_vars.get(addr)

    def get_previous_data_var_before(self, addr: int) -> DataVariable | None:
        earlier = [start for start in self.data_vars if start < addr]
        return self.data_vars[max(earlier)] if earlier else None

    # -- tags ----------------------------------------------------------------------

    def get_tag_type(self, name: str) -> TagType | None:
        return self.tag_types.get(name)

    def create_tag_type(self, name: str, icon: str) -> TagType:
        kind = self.tag_types[name] = TagType(name, icon)
        return kind

    # -- comments ------------------------------------------------------------------

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if not isinstance(comment, str):
            raise TypeError("comment must be a str")
        old = self.comments.get(addr)
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)
        self.file.record(lambda: self._restore_comment(addr, old))

    def _restore_comment(self, addr: int, old: str | None) -> None:
        if old is None:
            self.comments.pop(addr, None)
        else:
            self.comments[addr] = old

    @property
    def address_comments(self) -> dict[int, str]:
        return dict(self.comments)

    # -- metadata ------------------------------------------------------------------

    def store_metadata(self, key: str, md: Any, isAuto: bool = False) -> None:
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        if not isinstance(md, (str, int, float, bool, bytes, list, dict)):
            raise TypeError(f"cannot store {type(md).__name__} as metadata")
        self.metadata[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata:
            raise KeyError(key)
        return self.metadata[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata.pop(key, None)

    # -- undo ----------------------------------------------------------------------

    def undoable_transaction(self) -> Any:
        return self.file.undoable_transaction()

    def undo(self) -> bool:
        return self.file.undo()


FakeBinaryView = BinaryView
FakeFunction = Function
FakeFileMetadata = FileMetadata


def reset() -> None:
    """Forget every registration, setting, answer, report and log message."""
    PluginCommand.reset()
    Settings.reset()
    BackgroundTaskThread.started.clear()
    BackgroundTaskThread.cancel_after_updates = None
    _answers.clear()
    interaction_calls.clear()
    reports.clear()
    message_boxes.clear()
    log_messages.clear()
    set_ui_enabled(True)
