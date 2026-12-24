"""Binary Ninja side of Dataflow Labels.

* :func:`extract_program` walks the MLIL SSA form of every function and builds
  a core :class:`~.core.models.Program` (definitions, call sites, returns and
  the memory model described below).
* :func:`replace_annotations` removes the previous run's comments, highlights
  and tags and carries out a new plan in one undo step, remembering what was
  there before (:func:`apply_annotations` / :func:`clear_annotations` do one
  half each).
* The ``load_*``/``store_*`` helpers keep results, per-view rules and manual
  sources and sinks in the view's metadata.

Memory model
------------
Pointer values and the memory they point to are kept apart.  Every pointer
expression has *bases* (:func:`~.core.memory.resolve_bases`): the
address-taken local it points into (``&buf``), a global object in writable
data, the SSA variable of unknown origin it was derived from, or, for a
pointer loaded from memory, the *slot* it was loaded from: every load of
``[conn + 8]`` points into the same ``("deref", (*conn, 8))`` object, and a
slot in a global points into one object for the whole program.  A call
writes the objects its arguments point into (``recv(fd, &buf, ...)`` writes
``buf``), and so do stores and aliased assignments.  Each write gets its own
variable (``<buf after 0x401004>``); a later use of the object (a call
argument, a load, a return) reads every write whose instruction can reach it
in the control flow graph, so data written by ``recv`` does not appear at a
use that runs before it.  Global objects are one variable per address shared
by every function.  Pointers stored into an object are remembered, so a
source that fills what an argument points to (``WSARecv(s, &wsabuf)``) also
fills the buffers stored into it before (``wsabuf.buf = data``), and calls to
analysed functions pass and receive the memory reachable from their
arguments.  The memory a call result points to has a variable of its own
(``<*p#1 at 0x401004>``) that ``return`` sources label.  With *track memory*,
accesses through pointers of unknown origin (loads, stores and call
arguments) additionally go through one abstract memory per MLIL SSA memory
version (aliasing between such pointers).

Only names of IL operations are compared (``instr.operation.name``), never enum
values, and every Binary Ninja access is guarded, so an unexpected object
skips one instruction or one function instead of failing the run.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

import binaryninja as bn

from .core.analysis import PlannedAnnotation
from .core.errors import DataflowError, ParseError
from .core.memory import (
    MAX_BASES,
    MAX_DEREF_DEPTH,
    Reachability,
    anchor_of,
    deref_depth,
    is_shared,
    object_text,
    rank_by_proximity,
    reachable_functions,
    resolve_bases,
    shared_name,
)
from .core.models import (
    MAX_ADDRESS,
    MAX_ARG_VARS,
    MAX_ARGS,
    MAX_INDEX,
    MAX_NAME_LENGTH,
    MAX_OPERANDS,
    MAX_OUTPUTS,
    MAX_VERSION,
    VARARGS_NAME,
    CallSite,
    FunctionInfo,
    Kind,
    Program,
    SSADef,
    SSAVar,
    memory_var,
)
from .core.patterns import consumes_va_list
from .core.rules import (
    MAX_MANUAL_BYTES,
    ManualSink,
    ManualSource,
    dump_manual_sinks,
    dump_manual_sources,
    parse_manual_sinks,
    parse_manual_sources,
)
from .core.snapshot import (
    MAX_ANNOTATION_BYTES,
    MAX_COMMENT_LENGTH,
    MAX_TAG_LENGTH,
    STANDARD_COLORS,
    Annotation,
    HighlightSpec,
    Snapshot,
    annotation_size,
    decode_snapshot,
    fit_snapshot,
)

__all__ = [
    "MANUAL_KEY",
    "MANUAL_SINKS_KEY",
    "RULES_KEY",
    "RULES_ORIGIN_KEY",
    "SNAPSHOT_KEY",
    "TAG_TYPE_NAME",
    "AddressInfo",
    "ExtractOptions",
    "ExtractStats",
    "analysis_idle",
    "apply_annotations",
    "binary_context",
    "clear_annotations",
    "extract_program",
    "function_name",
    "function_names",
    "highlight_to_spec",
    "inspect_address",
    "load_manual_sinks",
    "load_manual_sources",
    "load_rules_origin",
    "load_snapshot",
    "load_view_rules",
    "log_debug",
    "log_error",
    "log_info",
    "log_warn",
    "remove_metadata",
    "replace_annotations",
    "spec_to_highlight",
    "store_manual_sinks",
    "store_manual_sources",
    "store_rules_origin",
    "store_snapshot",
    "store_view_rules",
    "symbol_name_at",
    "variable_name",
]

LOG_PREFIX = "[Dataflow Labels] "
SNAPSHOT_KEY = "dataflow_labels.snapshot"
RULES_KEY = "dataflow_labels.rules"
RULES_ORIGIN_KEY = "dataflow_labels.rules_origin"
MANUAL_KEY = "dataflow_labels.manual_sources"
MANUAL_SINKS_KEY = "dataflow_labels.manual_sinks"
TAG_TYPE_NAME = "Dataflow Labels"
TAG_ICON = "\U0001F3F7"

_SET_VAR_OPS = frozenset(
    {
        "MLIL_SET_VAR_SSA",
        "MLIL_SET_VAR_SSA_FIELD",
        "MLIL_SET_VAR_SPLIT_SSA",
        "MLIL_SET_VAR_ALIASED",
        "MLIL_SET_VAR_ALIASED_FIELD",
    }
)
_PREV_OPS = frozenset({"MLIL_SET_VAR_SSA_FIELD", "MLIL_SET_VAR_ALIASED", "MLIL_SET_VAR_ALIASED_FIELD"})
_ALIASED_SET_OPS = frozenset({"MLIL_SET_VAR_ALIASED", "MLIL_SET_VAR_ALIASED_FIELD"})
_CALL_OPS = frozenset(
    {
        "MLIL_CALL_SSA",
        "MLIL_CALL_UNTYPED_SSA",
        "MLIL_TAILCALL_SSA",
        "MLIL_TAILCALL_UNTYPED_SSA",
        "MLIL_SYSCALL_SSA",
        "MLIL_SYSCALL_UNTYPED_SSA",
    }
)
_TAILCALL_OPS = frozenset({"MLIL_TAILCALL_SSA", "MLIL_TAILCALL_UNTYPED_SSA"})
_SYSCALL_OPS = frozenset({"MLIL_SYSCALL_SSA", "MLIL_SYSCALL_UNTYPED_SSA"})
_INTRINSIC_OPS = frozenset({"MLIL_INTRINSIC_SSA", "MLIL_MEMORY_INTRINSIC_SSA"})
_STORE_OPS = frozenset({"MLIL_STORE_SSA", "MLIL_STORE_STRUCT_SSA"})
_LOAD_OPS = frozenset({"MLIL_LOAD_SSA", "MLIL_LOAD_STRUCT_SSA"})
_PARAM_LIST_OPS = frozenset({"MLIL_CALL_PARAM_SSA", "MLIL_CALL_PARAM"})
_CONST_TARGET_OPS = frozenset({"MLIL_CONST_PTR", "MLIL_CONST", "MLIL_IMPORT", "MLIL_EXTERN_PTR"})
_POINTER_CONST_OPS = frozenset({"MLIL_CONST_PTR", "MLIL_CONST"})
_DERIVED_OPS = frozenset(
    {
        "MLIL_VAR_SSA",
        "MLIL_ADD",
        "MLIL_ADD_OVERFLOW",
        "MLIL_SUB",
        "MLIL_ZX",
        "MLIL_SX",
        "MLIL_LOW_PART",
        "MLIL_LOAD_SSA",
        "MLIL_LOAD_STRUCT_SSA",
        "MLIL_ADDRESS_OF",
        "MLIL_ADDRESS_OF_FIELD",
        "MLIL_CONST_PTR",
    }
)
_VAR_OPS = frozenset({"MLIL_VAR_SSA", "MLIL_VAR_SSA_FIELD", "MLIL_VAR_ALIASED", "MLIL_VAR_ALIASED_FIELD"})
_ALIASED_READ_OPS = frozenset({"MLIL_VAR_ALIASED", "MLIL_VAR_ALIASED_FIELD"})
_ADDRESS_OF_OPS = frozenset({"MLIL_ADDRESS_OF", "MLIL_ADDRESS_OF_FIELD"})
_ARITHMETIC_OPS = frozenset({"MLIL_ADD", "MLIL_SUB", "MLIL_AND", "MLIL_OR", "MLIL_ADD_OVERFLOW"})
_CAST_OPS = frozenset({"MLIL_ZX", "MLIL_SX", "MLIL_LOW_PART"})
_THUNK_OPS = frozenset({"MLIL_TAILCALL_SSA", "MLIL_TAILCALL_UNTYPED_SSA", "MLIL_TAILCALL", "MLIL_JUMP"})
_KNOWN_VALUE_TYPES = frozenset({"ConstantPointerValue", "ImportedAddressValue", "ExternalPointerValue", "ConstantValue"})
_PSEUDO_KINDS = frozenset({"indirect-call", "indirect-jump", "store-address", "load-address"})
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_COMMENT_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_MAX_CLEAN_NAME = 200
_MAX_THUNK_HOPS = 4
_MAX_THUNK_INSTRUCTIONS = 4
_MAX_UNPROVEN_THUNK_BYTES = 64
"""A function Binary Ninja calls no thunk only for lack of LLIL is checked by its IL shape when it spans fewer bytes."""
_MAX_PAIRS_PER_OBJECT = 250_000
_HASH_LIMIT = 256 << 20
_HASH_CHUNK = 1 << 20

_STANDARD_MEMBERS = {
    "none": "NoHighlightColor",
    "blue": "BlueHighlightColor",
    "green": "GreenHighlightColor",
    "cyan": "CyanHighlightColor",
    "red": "RedHighlightColor",
    "magenta": "MagentaHighlightColor",
    "yellow": "YellowHighlightColor",
    "orange": "OrangeHighlightColor",
    "white": "WhiteHighlightColor",
    "black": "BlackHighlightColor",
}


# ------------------------------------------------------------------ logging


def _log(function: str, message: str) -> None:
    sink = getattr(bn, function, None)
    if callable(sink):
        try:
            sink(LOG_PREFIX + str(message))
        except Exception:
            pass


def log_debug(message: str) -> None:
    _log("log_debug", message)


def log_info(message: str) -> None:
    _log("log_info", message)


def log_warn(message: str) -> None:
    _log("log_warn", message)


def log_error(message: str) -> None:
    _log("log_error", message)


# -------------------------------------------------------------------- names


def _clean(raw: str, *, limit: int) -> str:
    text = _CONTROL.sub("?", raw)
    if len(text) > limit:
        digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        text = text[: limit - 13] + "~" + digest
    return text


def variable_name(var: Any) -> str:
    """A stable, printable name for a Binary Ninja ``Variable``.

    Names starting with ``<`` are reserved for synthetic variables, so such a
    user-chosen name gets a ``_`` prefix.
    """
    try:
        raw = var.name
    except Exception:
        raw = None
    if not isinstance(raw, str) or not raw:
        ident = getattr(var, "identifier", None)
        if isinstance(ident, int) and not isinstance(ident, bool) and ident >= 0:
            raw = f"var_{ident:x}"
        else:
            raw = "var"
    text = _clean(raw, limit=_MAX_CLEAN_NAME)
    if text.startswith("<"):
        text = "_" + text
    return text


def _variable_identity(var: Any) -> Any:
    """What makes a Binary Ninja ``Variable`` itself (its identifier), independent of its display name."""
    try:
        ident = var.identifier
    except Exception:
        ident = None
    if isinstance(ident, int) and not isinstance(ident, bool):
        return ("id", ident)
    try:
        parts = (var.source_type, var.index, var.storage)
        hash(parts)
        return ("parts", parts)
    except Exception:
        return ("name", variable_name(var))


def _symbol_text(symbol: Any) -> str:
    for attribute in ("short_name", "name", "full_name", "raw_name"):
        try:
            value = getattr(symbol, attribute)
        except Exception:
            continue
        if isinstance(value, str) and value:
            return value
    return ""


def function_name(func: Any) -> str:
    """The function's symbol name ("" when there is none)."""
    name = ""
    try:
        symbol = func.symbol
    except Exception:
        symbol = None
    if symbol is not None:
        name = _symbol_text(symbol)
    if not name:
        try:
            value = func.name
        except Exception:
            value = None
        name = value if isinstance(value, str) else ""
    return _clean(name, limit=MAX_NAME_LENGTH)


def symbol_name_at(view: Any, address: int) -> str:
    """Name of the symbol (or function) at ``address`` ("" when there is none)."""
    name = ""
    try:
        symbol = view.get_symbol_at(address)
    except Exception:
        symbol = None
    if symbol is not None:
        name = _symbol_text(symbol)
    if not name:
        func = _function_at(view, address)
        if func is not None:
            return function_name(func)
    return _clean(name, limit=MAX_NAME_LENGTH)


def _function_at(view: Any, address: int | None) -> Any:
    if address is None:
        return None
    try:
        return view.get_function_at(address)
    except Exception:
        return None


def function_names(view: Any, addresses: Iterable[int]) -> dict[int, str]:
    """``{start: name}`` for the functions starting at ``addresses``."""
    result: dict[int, str] = {}
    for address in sorted(set(addresses)):
        func = _function_at(view, address)
        if func is not None:
            name = function_name(func)
            if name:
                result[address] = name
    return result


# -------------------------------------------------------------- extraction


@dataclass(frozen=True)
class ExtractOptions:
    """What :func:`extract_program` models and how much work it may do.

    ``sink_kinds`` lists the pseudo-site kinds to record (only what sink rules
    check).  ``relevant`` tells which function names matter (sources and
    sinks): when ``max_functions`` cuts, functions are kept by call-graph
    distance to the functions that call them.  ``roots`` restricts the run to
    the functions reachable from these through direct calls.
    ``writes_args(name, address, position, count)`` says whether a call to
    unanalysed code named ``name`` at ``address`` may write the memory its
    argument ``position`` (of ``count``) points to (what the rules can label
    there); None means every call may write every argument.  Calls to the
    analysed functions always may.  ``deep_writes_args`` (same signature)
    says where such a call fills buffers *reachable* from the argument too
    (an ``args`` source on ``WSARecv``'s buffer array): the call then also
    writes the objects of the pointers stored into the argument's object
    before the call (``wsabuf.buf = data``), and the objects loaded
    pointers from it point to.  Calls to analysed functions always do.
    ``unknown_writes`` makes every call to unanalysed code write the
    objects its pointer arguments point to (except parameters declared as
    pointers to ``const``), so the analysis can give them the labels of
    all arguments.
    """

    track_memory: bool = False
    address_taint: bool = True
    max_functions: int = 5000
    max_instructions: int = 200_000
    max_expression_nodes: int = 4096
    sink_kinds: frozenset[str] = frozenset({"indirect-call", "indirect-jump", "store-address"})
    relevant: Callable[[str], bool] | None = field(default=None, compare=False)
    roots: tuple[int, ...] = ()
    max_targets: int = 16
    writes_args: Callable[[str, int, int, int], bool] | None = field(default=None, compare=False)
    deep_writes_args: Callable[[str, int, int, int], bool] | None = field(default=None, compare=False)
    unknown_writes: bool = False


@dataclass
class ExtractStats:
    """What :func:`extract_program` saw (returned, never shared)."""

    total_functions: int = 0
    functions: int = 0
    without_il: int = 0
    failed: int = 0
    over_limit: int = 0
    truncated_functions: int = 0
    instructions: int = 0
    skipped_instructions: int = 0
    truncated_expressions: int = 0
    duplicate_definitions: int = 0
    thunks: int = 0
    resolved_indirect: int = 0
    unresolved_indirect: int = 0
    named_syscalls: int = 0
    renamed_variables: int = 0
    out_of_scope: int = 0
    reach_degraded: int = 0
    cancelled: bool = False
    priority: tuple[int, ...] = ()
    relevant_skipped: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, int | bool | str]:
        result: dict[str, int | bool | str] = {
            "extract_total_functions": self.total_functions,
            "extract_functions": self.functions,
            "extract_without_il": self.without_il,
            "extract_failed": self.failed,
            "extract_over_limit": self.over_limit,
            "extract_truncated_functions": self.truncated_functions,
            "extract_instructions": self.instructions,
            "extract_skipped_instructions": self.skipped_instructions,
            "extract_truncated_expressions": self.truncated_expressions,
            "extract_duplicate_definitions": self.duplicate_definitions,
            "extract_thunks": self.thunks,
            "extract_resolved_indirect": self.resolved_indirect,
            "extract_unresolved_indirect": self.unresolved_indirect,
            "extract_named_syscalls": self.named_syscalls,
            "extract_out_of_scope": self.out_of_scope,
            "extract_reach_degraded": self.reach_degraded,
            "extract_relevant_skipped": len(self.relevant_skipped),
        }
        if self.relevant_skipped:
            shown = ", ".join(self.relevant_skipped[:10])
            if len(self.relevant_skipped) > 10:
                shown += f" and {len(self.relevant_skipped) - 10} more"
            result["extract_relevant_skipped_names"] = shown[:1024]
        return result


class _Cancelled(Exception):
    pass


def _op(node: Any) -> str:
    operation = getattr(node, "operation", None)
    name = getattr(operation, "name", None)
    return name if isinstance(name, str) else ""


def _is_expr(node: Any) -> bool:
    """An IL expression; an object that fails inspection counts as opaque."""
    try:
        return hasattr(node, "operation") and hasattr(node, "operands")
    except Exception:
        return False


def _is_ssa_var(node: Any) -> bool:
    try:
        return hasattr(node, "var") and hasattr(node, "version") and not hasattr(node, "operation")
    except Exception:
        return False


def _int_attr(node: Any, name: str, maximum: int = MAX_VERSION) -> int | None:
    try:
        value = getattr(node, name)
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        return None
    return int(value)


def _signed_attr(node: Any, name: str) -> int | None:
    """An IL integer operand as either encoding: Binary Ninja returns MLIL constants and offsets sign-converted.

    ``MediumLevelILInstruction._get_int`` turns every 64-bit operand into a signed int, so an address at or
    above 2**63 (a high-half kernel image) and a negative offset both arrive as negative numbers.
    """
    try:
        value = getattr(node, name)
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not -(1 << 63) <= value <= MAX_ADDRESS:
        return None
    return int(value)


def _addr_attr(node: Any, name: str) -> int | None:
    """An IL constant used as an address: a sign-converted value is mapped back to its unsigned 64-bit form."""
    value = _signed_attr(node, name)
    return None if value is None else value & MAX_ADDRESS


def _call_src_memory(instr: Any) -> int | None:
    """The memory version a call reads: ``src_memory``, or ``params_src_memory`` on the untyped SSA calls.

    Binary Ninja keeps the memory version of ``MLIL_CALL_UNTYPED_SSA`` and ``MLIL_SYSCALL_UNTYPED_SSA`` on the
    ``MLIL_CALL_PARAM_SSA`` parameter wrapper and exposes it as ``params_src_memory``.
    """
    for name in ("src_memory", "params_src_memory"):
        value = _int_attr(instr, name)
        if value is not None:
            return value
    try:
        params = instr.params
    except Exception:
        return None
    return _int_attr(params, "src_memory") if _is_expr(params) and _op(params) in _PARAM_LIST_OPS else None


def _list_attr(node: Any, name: str, limit: int) -> list[Any]:
    try:
        value = getattr(node, name)
    except Exception:
        return []
    if value is None or isinstance(value, (str, bytes)):
        return []
    try:
        return list(value)[:limit]
    except TypeError:
        return []


def _unique(items: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(items))


def _ssa_function(func: Any) -> Any:
    try:
        mlil = func.mlil
    except Exception:
        return None
    if mlil is None:
        return None
    try:
        return mlil.ssa_form
    except Exception:
        return None


def _instructions(ssa: Any) -> Iterator[Any]:
    instructions = getattr(ssa, "instructions", None)
    if instructions is not None:
        yield from instructions
        return
    for block in ssa:
        yield from block


def _reachability(ssa: Any) -> Reachability:
    """Reachability between the instructions of ``ssa`` (flow-insensitive when blocks are unavailable)."""
    try:
        blocks = list(ssa.basic_blocks)
        ranges = []
        starts: dict[int, int] = {}
        for position, block in enumerate(blocks):
            start, end = block.start, block.end
            if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
                return Reachability()
            ranges.append((start, end))
            starts[start] = position
        successors = []
        for block in blocks:
            targets = []
            for edge in block.outgoing_edges:
                target = starts.get(getattr(edge.target, "start", None))
                if target is not None:
                    targets.append(target)
            successors.append(targets)
        return Reachability(ranges, successors)
    except Exception:
        return Reachability()


def _value_targets(dest: Any, limit: int) -> list[int]:
    """Constant targets Binary Ninja knows for an indirect call/jump destination."""
    try:
        value = dest.value
        kind = getattr(getattr(value, "type", None), "name", "")
        number = getattr(value, "value", None)
        if kind in _KNOWN_VALUE_TYPES and isinstance(number, int) and not isinstance(number, bool) and 0 <= number <= MAX_ADDRESS:
            return [number]
    except Exception:
        pass
    try:
        possible = dest.possible_values
        kind = getattr(getattr(possible, "type", None), "name", "")
        if kind in _KNOWN_VALUE_TYPES:
            number = getattr(possible, "value", None)
            if isinstance(number, int) and not isinstance(number, bool) and 0 <= number <= MAX_ADDRESS:
                return [number]
        if kind == "InSetOfValues":
            values = sorted(v for v in getattr(possible, "values", ()) if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_ADDRESS)
            if 0 < len(values) <= limit:
                return values
    except Exception:
        pass
    return []


def _is_variadic(func: Any) -> bool:
    for owner, attribute in ((func, "has_variable_arguments"), (getattr(func, "type", None), "has_variable_arguments")):
        try:
            value = getattr(owner, attribute)
        except Exception:
            continue
        flag = getattr(value, "value", value)
        if isinstance(flag, bool):
            return flag
    return False


@dataclass
class _Write:
    obj: tuple[str, Any]
    index: int
    address: int | None
    var: SSAVar
    operands: list[Any]
    used: bool = False
    keep: bool = False


@dataclass(eq=False)
class _Read:
    obj: tuple[str, Any]
    index: int
    address: int | None
    var: SSAVar | None = None


@dataclass(eq=False)
class _DeepRead:
    """The memory reachable from ``obj`` (through stored and loaded pointers) as an instruction sees it."""

    obj: tuple[str, Any]
    index: int
    address: int | None
    parts: list[Any] = field(default_factory=list)


@dataclass(eq=False)
class _DeepWrite:
    """A call that fills the memory reachable from ``obj``: its writes are added to ``group`` at the end."""

    obj: tuple[str, Any]
    index: int
    address: int | None
    group: list[_Write]


_NO_LOW = 1 << 62
_MAX_REACHABLE = 16
_MAX_REACH_DEPTH = 3


def _signed(value: int) -> int:
    """A 64-bit constant as Binary Ninja may show a negative offset (``p + 0xfffffffffffffff8``)."""
    return value - (1 << 64) if value >= 1 << 63 else value


def _const_value(node: Any) -> int | None:
    if _is_expr(node) and _op(node) == "MLIL_CONST":
        return _signed_attr(node, "constant")
    return None


def _type_class(value: Any) -> str:
    try:
        kind = value.type_class
    except Exception:
        return ""
    name = getattr(kind, "name", None)
    return name if isinstance(name, str) else ""


def _is_const(value: Any) -> bool:
    try:
        flag = value.const
    except Exception:
        return False
    flag = getattr(flag, "value", flag)
    return flag is True


_SCALAR_TYPE_CLASSES = frozenset({"VoidTypeClass", "BoolTypeClass", "IntegerTypeClass", "FloatTypeClass", "EnumerationTypeClass", "WideCharTypeClass"})


def _scalar_variable(variable: Any) -> bool:
    """Binary Ninja is sure the variable holds a number, never a pointer (a fully confident scalar type)."""
    try:
        kind = variable.type
    except Exception:
        return False
    if _type_class(kind) not in _SCALAR_TYPE_CLASSES:
        return False
    confidence = getattr(kind, "confidence", None)
    return isinstance(confidence, int) and not isinstance(confidence, bool) and confidence >= 255


def _parameter_types(view: Any, address: int) -> list[Any] | None:
    """The declared parameter types of the function (or imported function pointer) at ``address``; None when unknown."""
    candidates = []
    func = _function_at(view, address)
    if func is not None:
        try:
            candidates.append(func.type)
        except Exception:
            pass
    try:
        data = view.get_data_var_at(address)
    except Exception:
        data = None
    if data is not None:
        try:
            kind = data.type
        except Exception:
            kind = None
        if _type_class(kind) == "PointerTypeClass":
            try:
                kind = kind.target
            except Exception:
                kind = None
        candidates.append(kind)
    for kind in candidates:
        if _type_class(kind) != "FunctionTypeClass":
            continue
        try:
            return [getattr(param, "type", None) for param in list(kind.parameters)[:MAX_ARGS]]
        except Exception:
            continue
    return None


def _points_to_const(kind: Any) -> bool:
    """``kind`` is a pointer (or array) whose target is declared ``const``."""
    if _type_class(kind) not in ("PointerTypeClass", "ArrayTypeClass"):
        return False
    for attribute in ("target", "element_type"):
        try:
            target = getattr(kind, attribute)
        except Exception:
            continue
        if target is not None:
            return _is_const(target)
    return False


class _Context:
    """State shared by the function extractors of one run."""

    def __init__(self, view: Any, options: ExtractOptions, stats: ExtractStats, cancelled: Callable[[], bool] | None) -> None:
        self.view = view
        self.options = options
        self.stats = stats
        self.cancelled = cancelled
        self.names: dict[int, str] = {}
        self.thunks: dict[int, tuple[int | None, str]] = {}
        self.extracted: Any = set()
        self.globals: dict[int, int | None] = {}
        self.syscall_names: dict[int, str | None] = {}
        self.param_types: dict[int, list[Any] | None] = {}
        self.lazy: dict[int, Any] | None = None
        self.direct: dict[int, tuple[int | None, str] | None] = {}

    def use_lazy_thunks(self, functions: dict[int, Any]) -> None:
        """Find thunks on demand among ``functions`` (start -> function) instead of all up front.

        Only the functions a call actually reaches are examined (what
        :func:`_resolve_thunks` would record for them, chains included), and
        ``extracted`` answers "a function of the view that is not a thunk".
        """
        self.lazy = functions
        self.extracted = _LazyExtracted(self)

    def direct_thunk(self, address: int) -> tuple[int | None, str] | None:
        """Where the thunk at ``address`` leads directly (one hop); None when it is no thunk (lazy mode only)."""
        if address in self.direct:
            return self.direct[address]
        func = self.lazy.get(address) if self.lazy is not None else None
        result = None
        if func is not None:
            target = _thunk_target(self, func)
            if target is not None:
                result = (target[0], target[1] or function_name(func))
        self.direct[address] = result
        return result

    def writable_argument(self, address: int, position: int) -> bool:
        """A call to unanalysed code at ``address`` may write through argument ``position`` (not a pointer to const)."""
        if address not in self.param_types:
            types = _parameter_types(self.view, address)
            if len(self.param_types) < 100_000:
                self.param_types[address] = types
        else:
            types = self.param_types[address]
        if types is None or position >= len(types):
            return True
        return not _points_to_const(types[position])

    def name_at(self, address: int) -> str:
        name = self.names.get(address)
        if name is None:
            name = self.names[address] = symbol_name_at(self.view, address)
        return name

    def code_address(self, value: int | None) -> int | None:
        """A constant call or jump target as an address; None when it is not one.

        Binary Ninja returns a target at or above 2**63 sign-converted (negative). It is mapped back to its
        unsigned form only when the view has code, a segment or a symbol there, so a junk constant such as
        ``call(-1)`` stays unresolved.
        """
        if value is None or value >= 0:
            return value
        address = value & MAX_ADDRESS
        if _function_at(self.view, address) is not None:
            return address
        try:
            if self.view.get_segment_at(address) is not None:
                return address
        except Exception:
            pass
        return address if self.name_at(address) else None

    def resolve(self, address: int) -> tuple[int | None, str]:
        """The callee and name a call to ``address`` really reaches (through thunks)."""
        thunk = self.thunks.get(address)
        if thunk is not None:
            return thunk
        if self.lazy is not None:
            direct = self.direct_thunk(address)
            if direct is not None:
                # Follow the chain exactly as _resolve_thunks does.
                target, name = direct
                hops = 0
                while target is not None and hops < _MAX_THUNK_HOPS and target != address:
                    following = self.direct_thunk(target)
                    if following is None:
                        break
                    target, name = following[0], following[1] or name
                    hops += 1
                thunk = self.thunks[address] = (target, name or function_name(self.lazy.get(address)))
                return thunk
        return address, self.name_at(address)

    def global_key(self, address: int) -> int | None:
        """The global object a constant address points into (None for code, read-only data or unmapped addresses)."""
        if address in self.globals:
            return self.globals[address]
        key: int | None = None
        try:
            segment = self.view.get_segment_at(address)
        except Exception:
            segment = None
        if segment is not None and _flag(segment, "writable") and _function_at(self.view, address) is None:
            key = address
            try:
                data = self.view.get_data_var_at(address)
                if data is None:
                    data = self.view.get_previous_data_var_before(address)
                start = getattr(data, "address", None)
                if isinstance(start, int) and not isinstance(start, bool):
                    width = len(data) if hasattr(data, "__len__") else 0
                    if start == address or (width and start <= address < start + width):
                        key = start
            except Exception:
                pass
        if len(self.globals) < 1_000_000:
            self.globals[address] = key
        return key

    def syscall_name(self, func: Any, number: int) -> str | None:
        if number in self.syscall_names:
            return self.syscall_names[number]
        name = None
        try:
            platform = getattr(func, "platform", None)
            value = self.view.get_system_call_name(number, platform) if platform is not None else self.view.get_system_call_name(number)
            if isinstance(value, str) and value:
                name = _clean(value[4:] if value.startswith("sys_") and len(value) > 4 else value, limit=MAX_NAME_LENGTH)
        except Exception:
            name = None
        self.syscall_names[number] = name
        return name


def _flag(segment: Any, name: str) -> bool:
    try:
        return bool(getattr(segment, name))
    except Exception:
        return False


class _LazyExtracted:
    """``address in ctx.extracted`` for lazy thunk resolution: a function of the view that is not a thunk."""

    def __init__(self, ctx: _Context) -> None:
        self.ctx = ctx

    def __contains__(self, address: object) -> bool:
        lazy = self.ctx.lazy
        return lazy is not None and address in lazy and self.ctx.direct_thunk(address) is None  # type: ignore[arg-type]


class _FunctionExtractor:
    def __init__(self, ctx: _Context, func: Any, start: int) -> None:
        self.ctx = ctx
        self.view = ctx.view
        self.func = func
        self.address = start
        self.options = ctx.options
        self.stats = ctx.stats
        self.defs: dict[SSAVar, SSADef] = {}
        self.pending: list[tuple[SSAVar, Kind, list[Any], dict[str, Any]]] = []
        self.sites: list[dict[str, Any]] = []
        self.pseudo: dict[tuple[str, int], list[SSAVar]] = {}
        self.returns: list[Any] = []
        self.vars: dict[tuple[str, int], SSAVar] = {}
        self.var_names: dict[Any, str] = {}
        self.taken: set[str] = set()
        self.next_suffix: dict[str, int] = {}
        self.atoms: dict[SSAVar, set[tuple[str, Any]]] = {}
        self.bases: dict[Any, frozenset[tuple[str, Any]]] = {}
        self.writes: dict[tuple[str, Any], list[_Write]] = {}
        self.write_at: dict[tuple[tuple[str, Any], int], _Write] = {}
        self.reads: list[_Read] = []
        self.entry: dict[tuple[str, Any], SSAVar] = {}
        self.params: dict[int, SSAVar] = {}
        self.shared_used: set[tuple[str, Any]] = set()
        self.load_exprs: dict[Any, tuple[Any, int | None]] = {}
        self.derived: dict[SSAVar, Any] = {}
        self.aliases: dict[Any, tuple[tuple[str, Any], ...]] = {}
        self.alias_stack: list[Any] = []
        self.alias_low = _NO_LOW
        self.stored: dict[tuple[str, Any], list[tuple[int, tuple[tuple[str, Any], ...]]]] = {}
        self.stored_blocks: dict[tuple[str, Any], dict[int | None, list[tuple[int, tuple[str, Any]]]]] = {}
        self.pointee_cache: dict[tuple[tuple[str, Any], int | None], list[tuple[str, Any]]] = {}
        self.deep_reads: list[_DeepRead] = []
        self.deep_writes: list[_DeepWrite] = []
        self.call_outputs: dict[SSAVar, list[dict[str, Any]]] = {}
        self.results: dict[tuple[str, Any], SSAVar] = {}
        self.scalar_outputs: set[SSAVar] = set()
        self.memory_stores: list[SSAVar] = []
        self.synthetic: set[str] = set()
        self.next_synthetic: dict[str, int] = {}
        self.reach = Reachability()
        self.index = 0
        self.instr_address: int | None = None
        self.varargs: SSAVar | None = None
        self.varargs_index: int | None = None

    # -- driver ----------------------------------------------------------------------

    def _poll(self, count: int) -> None:
        """Every 4096 steps of a loop, stop when the run was cancelled.

        Called at the top of a loop iteration, outside its ``try`` block:
        :class:`_Cancelled` is an ``Exception`` and must not be swallowed.
        """
        if count % 4096 == 0 and self.ctx.cancelled is not None and self.ctx.cancelled():
            raise _Cancelled()

    def run(self) -> tuple[list[SSADef], list[CallSite], FunctionInfo, set[SSAVar]] | None:
        ssa = _ssa_function(self.func)
        if ssa is None:
            self.stats.without_il += 1
            return None
        instructions: list[tuple[int, Any]] = []
        count = 0
        for instr in _instructions(ssa):
            if count >= self.options.max_instructions:
                self.stats.truncated_functions += 1
                break
            count += 1
            self._poll(count)
            index = _int_attr(instr, "instr_index", MAX_ADDRESS)
            instructions.append((count - 1 if index is None else index, instr))
        self.stats.instructions += count
        self.reach = _reachability(ssa)
        self._parameters()
        for step, (index, instr) in enumerate(instructions, 1):
            self._poll(step)
            self.index = index
            try:
                self._scan(instr)
            except Exception:
                pass  # the second pass reports the instruction
        self.bases = resolve_bases(self.atoms)
        for step, (index, instr) in enumerate(instructions, 1):
            self._poll(step)
            self.index = index
            try:
                self._instruction(instr)
            except Exception as exc:  # one odd instruction must not end the run
                self.stats.skipped_instructions += 1
                log_debug(f"skipped an instruction in {self.address:#x}: {type(exc).__name__}: {exc}")
        result = self._finish()
        if self.reach.degraded:
            self.stats.reach_degraded += 1
        return result

    # -- variables -----------------------------------------------------------------

    def _name(self, variable: Any) -> str:
        identity = _variable_identity(variable)
        name = self.var_names.get(identity)
        if name is None:
            base = variable_name(variable)
            name = base
            counter = self.next_suffix.get(base, 2)
            while name in self.taken:
                name = f"{base}~{counter}"
                counter += 1
            self.next_suffix[base] = counter  # every lower suffix is taken: the next probe starts here
            if name != base:
                self.stats.renamed_variables += 1
            self.taken.add(name)
            self.var_names[identity] = name
        return name

    def _var(self, ssa_var: Any) -> SSAVar | None:
        if not _is_ssa_var(ssa_var):
            return None
        version = getattr(ssa_var, "version", None)
        if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version <= MAX_VERSION:
            return None
        name = self._name(ssa_var.var)
        key = (name, int(version))
        cached = self.vars.get(key)
        if cached is None:
            cached = self.vars[key] = SSAVar(self.address, name, int(version))
        return cached

    def _synthetic(self, text: str) -> SSAVar:
        name = _clean(text, limit=MAX_NAME_LENGTH)
        unique = name
        counter = self.next_synthetic.get(name, 2)
        while unique in self.synthetic:
            unique = f"{name[:-1]} ({counter})>"
            counter += 1
        self.next_synthetic[name] = counter  # every lower counter is taken: the next probe starts here
        self.synthetic.add(unique)
        return SSAVar(self.address, unique, 0)

    def _memory(self, version: int | None) -> SSAVar | None:
        if version is None:
            return None
        return memory_var(self.address, version)

    def _define(self, definition: SSADef) -> None:
        if definition.var in self.defs:
            self.stats.duplicate_definitions += 1
            return
        self.defs[definition.var] = definition

    def _pend(self, var: SSAVar, kind: Kind, items: list[Any], **extra: Any) -> None:
        self.pending.append((var, kind, items, extra))

    # -- pointer bases -----------------------------------------------------------------

    def _atoms(self, expr: Any, depth: int = 0) -> set[tuple[str, Any]]:
        """What ``expr`` may point into, before resolving variables (see :func:`resolve_bases`)."""
        if depth > 32 or not _is_expr(expr):
            return set()
        op = _op(expr)
        if op in _VAR_OPS:
            var = self._var(getattr(expr, "src", None))
            return {("var", var)} if var is not None else set()
        if op in _ADDRESS_OF_OPS:
            source = getattr(expr, "src", None)
            return {("local", self._name(source))} if source is not None else set()
        if op in _POINTER_CONST_OPS:
            value = _addr_attr(expr, "constant")
            if value is not None:
                key = self.ctx.global_key(value)
                if key is not None:
                    return {("global", key)}
            return set()
        if op in _ARITHMETIC_OPS:
            return self._atoms(getattr(expr, "left", None), depth + 1) | self._atoms(getattr(expr, "right", None), depth + 1)
        if op in _CAST_OPS:
            return self._atoms(getattr(expr, "src", None), depth + 1)
        if op in _LOAD_OPS:
            key = self._load_key(expr)
            return {("var", key)} if key is not None else set()
        return set()

    def _expr_key(self, expr: Any, depth: int = 0) -> Any:
        """A structural key of an address expression (the same in both passes); None when it cannot be keyed."""
        if depth > 16 or not _is_expr(expr):
            return None
        op = _op(expr)
        offset = _signed_attr(expr, "offset")
        if op in _VAR_OPS:
            var = self._var(getattr(expr, "src", None))
            return None if var is None else (op, var, offset)
        if op in _ADDRESS_OF_OPS:
            source = getattr(expr, "src", None)
            return None if source is None else (op, self._name(source), offset)
        if op in _POINTER_CONST_OPS:
            value = _addr_attr(expr, "constant")
            return None if value is None else (op, value)
        if op in _ARITHMETIC_OPS:
            left = self._expr_key(getattr(expr, "left", None), depth + 1)
            right = self._expr_key(getattr(expr, "right", None), depth + 1)
            return None if left is None or right is None else (op, left, right)
        if op in _CAST_OPS or op in _LOAD_OPS:
            inner = self._expr_key(getattr(expr, "src", None), depth + 1)
            return None if inner is None else (op, inner, offset)
        return None

    def _load_key(self, load: Any) -> Any:
        """The key of the pointer a load reads: loads of the same slot get the same key."""
        key = self._expr_key(load)
        if key is None:
            return None
        key = ("load", key)
        if key not in self.load_exprs:
            self.load_exprs[key] = (load, self.instr_address)
        return key

    def _split(self, expr: Any) -> tuple[Any, int | None]:
        """``expr`` as (base expression, constant offset), following copies and constant pointer arithmetic.

        The offset is None when a non-constant index is added (``ctx + i``).
        """
        node, total = expr, 0
        for _ in range(32):
            op = _op(node)
            if op in ("MLIL_ADD", "MLIL_ADD_OVERFLOW", "MLIL_SUB"):
                left, right = getattr(node, "left", None), getattr(node, "right", None)
                right_value = _const_value(right)
                left_value = _const_value(left) if op != "MLIL_SUB" else None
                if right_value is not None:
                    total += -_signed(right_value) if op == "MLIL_SUB" else _signed(right_value)
                    node = left
                elif left_value is not None:
                    total += _signed(left_value)
                    node = right
                else:
                    return node, None
            elif op in _CAST_OPS:
                node = getattr(node, "src", None)
            elif op == "MLIL_VAR_SSA":
                var = self._var(getattr(node, "src", None))
                source = self.derived.get(var) if var is not None else None
                if source is None or _op(source) not in _DERIVED_OPS:
                    break
                node = source
            else:
                break
        if abs(total) > MAX_ADDRESS:
            return node, None
        return node, total

    def _deref_objects(self, load: Any) -> list[tuple[str, Any]] | None:
        """The ``deref`` objects a pointer loaded by ``load`` points into; None when the slot is unknown."""
        address = getattr(load, "src", None)
        base, offset = self._split(address)
        extra = _signed_attr(load, "offset") if _op(load) == "MLIL_LOAD_STRUCT_SSA" else 0
        if offset is not None:
            offset += _signed(extra or 0)
        if _op(base) in _POINTER_CONST_OPS:
            value = _addr_attr(base, "constant")
            if value is None:
                return None
            slot = value + (offset or 0)
            key = self.ctx.global_key(slot) if 0 <= slot <= MAX_ADDRESS else None
            if key is None:
                return None
            return [("deref", (("global", key), None if offset is None else slot - key))]
        objects = self._bases(base)
        if not objects:
            return None
        result = []
        for obj in objects:
            if deref_depth(obj) >= MAX_DEREF_DEPTH:
                return None
            result.append(("deref", (obj, offset)))
        return result

    def _alias(self, obj: tuple[str, Any]) -> tuple[tuple[str, Any], ...]:
        """The objects ``obj`` stands for: the ``deref`` objects of a loaded pointer's slot, else ``obj`` itself.

        Loads whose slots depend on each other in a cycle (``p = p->next``)
        keep their own ``root`` objects.
        """
        key = obj[1]
        if obj[0] != "root" or not isinstance(key, tuple) or not key or key[0] != "load" or key not in self.load_exprs:
            return (obj,)
        cached = self.aliases.get(key)
        if cached is not None:
            return cached
        if key in self.alias_stack:
            self.alias_low = min(self.alias_low, self.alias_stack.index(key))
            return (obj,)
        if len(self.alias_stack) > 4 * MAX_DEREF_DEPTH:
            return (obj,)
        position = len(self.alias_stack)
        saved, self.alias_low = self.alias_low, _NO_LOW
        self.alias_stack.append(key)
        try:
            objects = self._deref_objects(self.load_exprs[key][0])
        finally:
            self.alias_stack.pop()
            low, self.alias_low = self.alias_low, saved
        cyclic = low <= position  # a load below this one depends on it again
        if low < position:
            self.alias_low = min(self.alias_low, low)  # ...and on loads further up the stack: they are cyclic too
        result = (obj,) if objects is None or cyclic else tuple(objects)
        self.aliases[key] = result
        return result

    def _bases(self, expr: Any) -> list[tuple[str, Any]]:
        objects: set[tuple[str, Any]] = set()
        for kind, key in self._atoms(expr):
            if kind == "var":
                resolved = self.bases.get(key)
                if resolved is None:
                    resolved = frozenset({("root", key)})
                if not resolved:
                    return []  # points into too many objects: nothing is known
                for obj in resolved:
                    objects.update(self._alias(obj))
            else:
                objects.add((kind, key))
            if len(objects) > MAX_BASES:
                return []
        return sorted(objects, key=lambda item: (item[0], str(item[1])))

    def _scan(self, instr: Any) -> None:
        """First pass: how each SSA variable is derived, for :func:`resolve_bases`."""
        op = _op(instr)
        self.instr_address = _int_attr(instr, "address", MAX_ADDRESS)
        if op in _SET_VAR_OPS:
            targets = [getattr(instr, "high", None), getattr(instr, "low", None)] if op == "MLIL_SET_VAR_SPLIT_SSA" else [getattr(instr, "dest", None)]
            source = getattr(instr, "src", None)
            atoms = self._atoms(source)
            for target in targets:
                var = self._var(target)
                if var is not None:
                    self.atoms.setdefault(var, set()).update(atoms)
                    if op == "MLIL_SET_VAR_SSA" and _is_expr(source):
                        self.derived.setdefault(var, source)
        elif op == "MLIL_VAR_PHI":
            var = self._var(getattr(instr, "dest", None))
            if var is not None:
                bucket = self.atoms.setdefault(var, set())
                for source in _list_attr(instr, "src", MAX_OPERANDS):
                    item = self._var(source)
                    if item is not None:
                        bucket.add(("var", item))

    def _root_text(self, key: Any) -> str:
        loaded = self.load_exprs.get(key) if isinstance(key, tuple) else None
        if loaded is not None:
            return f"loaded@{loaded[1]:#x}" if loaded[1] is not None else "loaded"
        return str(key)

    def _text(self, obj: tuple[str, Any]) -> str:
        return object_text(obj, display=self._root_text)

    def _shared_var(self, obj: tuple[str, Any]) -> SSAVar:
        self.shared_used.add(obj)
        return SSAVar(self.address, _clean(shared_name(obj), limit=MAX_NAME_LENGTH), 0)

    def _read(self, obj: tuple[str, Any]) -> Any:
        """The memory of ``obj`` as the current instruction sees it (a placeholder resolved at the end)."""
        if is_shared(obj):
            return self._shared_var(obj)
        read = _Read(obj, self.index, self.instr_address)
        self.reads.append(read)
        return read

    def _write(self, obj: tuple[str, Any], operands: list[Any], *, index: int | None = None, address: int | None = None) -> _Write:
        """The memory of ``obj`` after the current instruction (or the one at ``index``)."""
        if index is None:
            index, address = self.index, self.instr_address
        key = (obj, index)
        existing = self.write_at.get(key)
        if existing is not None:
            existing.operands.extend(operands)
            return existing
        if is_shared(obj):
            self.shared_used.add(obj)
        where = f"{address:#x}" if address is not None else f"[{index}]"
        var = self._synthetic(f"<{self._text(obj)} after {where}>")
        write = _Write(obj, index, address, var, list(operands))
        self.write_at[key] = write
        self.writes.setdefault(obj, []).append(write)
        return write

    def _contents(self, expr: Any) -> list[Any]:
        return [self._read(obj) for obj in self._bases(expr)]

    @staticmethod
    def _unknown_origin(objects: list[tuple[str, Any]]) -> bool:
        """A pointer into these objects may alias other pointers of unknown origin (the *track memory* model)."""
        return not objects or any(kind in ("root", "deref") for kind, _ in objects)

    def _record_stored(self, targets: list[tuple[str, Any]], pointees: list[tuple[str, Any]]) -> None:
        """The current instruction stores a pointer into ``pointees`` into ``targets``."""
        for target in targets:
            found = tuple(obj for obj in pointees if obj != target)
            if found:
                self.stored.setdefault(target, []).append((self.index, found))

    @staticmethod
    def _children(known: Iterable[tuple[str, Any]]) -> dict[tuple[str, Any], list[tuple[str, Any]]]:
        """For every object, the ``deref`` objects (among ``known`` and their bases) of slots in it."""
        children: dict[tuple[str, Any], set[tuple[str, Any]]] = {}
        for item in known:
            while item[0] == "deref":
                children.setdefault(item[1][0], set()).add(item)
                item = item[1][0]
        return {parent: sorted(items, key=str) for parent, items in children.items()}

    def _index_stored(self) -> None:
        """Group the recorded pointer stores by target object and basic block, each pointee once (earliest store first)."""
        self.stored_blocks = {}
        self.pointee_cache = {}
        for target, entries in self.stored.items():
            per_block: dict[int | None, dict[tuple[str, Any], int]] = {}
            for store_index, pointees in entries:
                block = self.reach.block_of(store_index)
                bucket = per_block.setdefault(block, {})
                for pointee in pointees:
                    if pointee not in bucket or store_index < bucket[pointee]:
                        bucket[pointee] = store_index
            self.stored_blocks[target] = {
                block: sorted(((index, pointee) for pointee, index in bucket.items()), key=lambda item: (item[0], str(item[1])))
                for block, bucket in per_block.items()
            }

    def _stored_pointees(self, target: tuple[str, Any], index: int) -> list[tuple[str, Any]]:
        """Pointees of the pointers stored into ``target`` by an instruction that can run before the one at ``index``."""
        per_block = self.stored_blocks.get(target)
        if not per_block:
            return []
        here = self.reach.block_of(index)
        key = (target, here)
        others = self.pointee_cache.get(key)
        if others is None:
            # Stores in other blocks: the whole block reaches this one or not (the same for every index in it).
            others = []
            for block in sorted(per_block, key=lambda item: -1 if item is None else item):
                if block is not None and block == here:
                    continue
                if block is None or here is None or self.reach.block_reaches(block, here):
                    others.extend(pointee for _, pointee in per_block[block])
            self.pointee_cache[key] = others
        result = list(others)
        if here is not None and here in per_block:
            loop = self.reach.block_reaches(here, here)
            for store_index, pointee in per_block[here]:
                if store_index < index or loop:
                    result.append(pointee)
                else:
                    break  # sorted by index: no later store in this block can run before
        return result

    def _reachable(
        self, obj: tuple[str, Any], index: int, children: dict[tuple[str, Any], list[tuple[str, Any]]]
    ) -> list[tuple[str, Any]]:
        """Objects reachable from ``obj`` through pointers when the instruction at ``index`` runs (``obj`` excluded).

        Those are the objects of pointers stored into ``obj`` by an
        instruction that can run before (``wsabuf.buf = data``) and the
        ``deref`` objects of slots in ``obj`` (``children``, see
        :meth:`_children`), transitively (at most three levels and
        :data:`_MAX_REACHABLE` objects).  :meth:`_index_stored` must have run.
        """
        if obj not in children and obj not in self.stored_blocks:
            return []
        found: dict[tuple[str, Any], None] = {}
        level = [obj]
        for _ in range(_MAX_REACH_DEPTH):
            following = []
            for current in level:
                for item in itertools.chain(children.get(current, ()), self._stored_pointees(current, index)):
                    if item != obj and item not in found:
                        found[item] = None
                        following.append(item)
                        if len(found) >= _MAX_REACHABLE:
                            return list(found)
            level = following
        return list(found)

    # -- expressions ---------------------------------------------------------------

    def _reads(self, expr: Any, *, contents: bool = True) -> tuple[list[Any], bool]:
        """Variables read by ``expr`` (and the memory loaded), and whether it loads.

        With ``contents=False`` only the variables are collected (no memory reads are created).
        """
        found: dict[Any, None] = {}
        has_load = False
        stack = [expr]
        nodes = 0
        while stack:
            node = stack.pop()
            if node is None or isinstance(node, (bool, int, float, str, bytes)):
                continue
            if isinstance(node, (list, tuple)):
                stack.extend(reversed(node[:MAX_OPERANDS]))
                continue
            if _is_ssa_var(node):
                var = self._var(node)
                if var is not None:
                    found.setdefault(var, None)
                continue
            if not _is_expr(node):
                continue
            nodes += 1
            if nodes > self.options.max_expression_nodes or len(found) >= MAX_OPERANDS:
                self.stats.truncated_expressions += 1
                break
            op = _op(node)
            if op in _ADDRESS_OF_OPS:
                continue  # a pointer constant: the object's memory is reached through its bases
            if op in _ALIASED_READ_OPS and contents:
                source = getattr(node, "src", None)
                variable = getattr(source, "var", None)
                if variable is not None:
                    found.setdefault(self._read(("local", self._name(variable))), None)
            if op in _LOAD_OPS:
                has_load = True
                address = getattr(node, "src", None)
                if contents:
                    objects = self._bases(address)
                    for obj in objects:
                        found.setdefault(self._read(obj), None)
                    if self.options.track_memory and self._unknown_origin(objects):
                        memory = self._memory(_int_attr(node, "src_memory"))
                        if memory is not None:
                            found.setdefault(memory, None)
                if "load-address" in self.options.sink_kinds:
                    values = self._values(address)
                    if values:
                        self.pseudo.setdefault(("load-address", self._site_address()), []).extend(values)
                if not self.options.address_taint:
                    continue
            try:
                operands = node.operands
            except Exception:
                continue
            if isinstance(operands, (list, tuple)):
                stack.extend(reversed(operands[:MAX_OPERANDS]))
        return list(found)[:MAX_OPERANDS], has_load

    def _site_address(self) -> int:
        return self.instr_address if self.instr_address is not None else self.address

    def _values(self, expr: Any) -> list[SSAVar]:
        """The SSA variables ``expr`` reads (a pointer's value, without the memory it points to)."""
        return [item for item in self._reads(expr, contents=False)[0] if isinstance(item, SSAVar)]

    # -- instructions ----------------------------------------------------------------

    def _parameters(self) -> None:
        try:
            parameters = list(self.func.parameter_vars)
        except Exception:
            parameters = []
        for position, var in enumerate(parameters[: MAX_INDEX + 1]):
            name = self._name(var)
            entry = self.vars.setdefault((name, 0), SSAVar(self.address, name, 0))
            self._define(SSADef(entry, Kind.PARAM, index=position))
            self.params[position] = entry
        if _is_variadic(self.func) and len(self.params) <= MAX_INDEX:
            self.varargs_index = len(self.params)
            self.varargs = SSAVar(self.address, VARARGS_NAME, 0)
            self._define(SSADef(self.varargs, Kind.PARAM, index=self.varargs_index))

    def _instruction(self, instr: Any) -> None:
        op = _op(instr)
        self.instr_address = _int_attr(instr, "address", MAX_ADDRESS)
        address = self.instr_address
        if op in _SET_VAR_OPS:
            self._set_var(instr, op, address)
        elif op == "MLIL_VAR_PHI":
            self._phi(instr, address)
        elif op == "MLIL_MEM_PHI":
            if self.options.track_memory:
                self._memory_phi(instr, address)
        elif op in _CALL_OPS:
            self._call(instr, op, address)
        elif op in _INTRINSIC_OPS:
            self._intrinsic(instr, op, address)
        elif op in _STORE_OPS:
            self._store(instr, address)
        elif op == "MLIL_RET":
            for expr in _list_attr(instr, "src", MAX_OPERANDS):
                self.returns.extend(self._reads(expr)[0])
                self.returns.extend(self._contents(expr))
        elif op == "MLIL_JUMP":
            self._jump(instr)
        elif op == "MLIL_IF" and "load-address" in self.options.sink_kinds:
            self._reads(getattr(instr, "condition", None), contents=False)

    def _set_var(self, instr: Any, op: str, address: int | None) -> None:
        if op == "MLIL_SET_VAR_SPLIT_SSA":
            targets = [getattr(instr, "high", None), getattr(instr, "low", None)]
        else:
            targets = [getattr(instr, "dest", None)]
        source = getattr(instr, "src", None)
        reads, has_load = self._reads(source)
        if op in _PREV_OPS:
            previous = self._var(getattr(instr, "prev", None))
            if previous is not None:
                reads = _unique(reads + [previous])[:MAX_OPERANDS]
        kind = Kind.LOAD if has_load else (Kind.ASSIGN if reads else Kind.CONST)
        for target in targets:
            var = self._var(target)
            if var is not None:
                self._pend(var, kind, reads, address=address)
        if op in _ALIASED_SET_OPS:
            variable = getattr(getattr(instr, "dest", None), "var", None)
            if variable is not None:
                written = [item for item in reads if item is not self._var(getattr(instr, "prev", None))]
                target = ("local", self._name(variable))
                pointees = self._bases(source)
                self._write(target, written + [self._read(obj) for obj in pointees])
                self._record_stored([target], pointees)

    def _phi(self, instr: Any, address: int | None) -> None:
        var = self._var(getattr(instr, "dest", None))
        if var is None:
            return
        sources = _unique(v for v in (self._var(s) for s in _list_attr(instr, "src", MAX_OPERANDS)) if v is not None)
        self._pend(var, Kind.PHI, sources, address=address)

    def _memory_phi(self, instr: Any, address: int | None) -> None:
        dest = self._memory(_int_attr(instr, "dest_memory"))
        if dest is None:
            return
        sources = []
        for version in _list_attr(instr, "src_memory", MAX_OPERANDS):
            if isinstance(version, int) and not isinstance(version, bool) and 0 <= version <= MAX_VERSION:
                sources.append(memory_var(self.address, version))
        self._pend(dest, Kind.PHI, _unique(sources), address=address)

    def _store(self, instr: Any, address: int | None) -> None:
        destination = getattr(instr, "dest", None)
        source = getattr(instr, "src", None)
        pointees = self._bases(source)
        operands = list(self._reads(source)[0]) + [self._read(obj) for obj in pointees]
        address_values = self._values(destination)
        if self.options.address_taint:
            operands += address_values
        objects = self._bases(destination)
        for obj in objects:
            self._write(obj, list(operands))
        self._record_stored(objects, pointees)
        if "store-address" in self.options.sink_kinds and address_values:
            self.pseudo.setdefault(("store-address", self._site_address()), []).extend(address_values)
        if not self.options.track_memory:
            return
        dest = self._memory(_int_attr(instr, "dest_memory"))
        if dest is None:
            return
        previous = self._memory(_int_attr(instr, "src_memory"))
        if self._unknown_origin(objects):
            self.memory_stores.append(dest)
            self._pend(dest, Kind.STORE, _unique(operands + ([] if previous is None else [previous])), address=address)
        else:  # a store to a named object leaves the aliasing memory as it was
            self._pend(dest, Kind.ASSIGN, [] if previous is None else [previous], address=address)

    def _parameters_of(self, instr: Any) -> list[Any]:
        try:
            params = instr.params
        except Exception:
            params = None
        if params is None:
            return []
        if _is_expr(params) and _op(params) in _PARAM_LIST_OPS:
            params = getattr(params, "src", None) or []
        if isinstance(params, (str, bytes)):
            return []
        try:
            return list(params)[:MAX_ARGS]
        except TypeError:
            return []

    def _outputs(self, instr: Any) -> list[SSAVar]:
        outputs = []
        for item in _list_attr(instr, "output", MAX_OUTPUTS):
            var = self._var(item)
            if var is not None:
                outputs.append(var)
                if _scalar_variable(getattr(item, "var", None)):
                    self.scalar_outputs.add(var)
        return _unique(outputs)

    def _targets(self, dest: Any, address: int | None) -> list[tuple[int | None, str]]:
        """The functions a call may reach: a constant, what Binary Ninja knows about the value, or user call targets."""
        if _is_expr(dest) and _op(dest) in _CONST_TARGET_OPS:
            value = self.ctx.code_address(_signed_attr(dest, "constant"))
            return [] if value is None else [self.ctx.resolve(value)]
        values = _value_targets(dest, self.options.max_targets) if _is_expr(dest) else []
        if not values and address is not None:
            try:
                callees = self.view.get_callees(address, self.func)
                values = sorted({v for v in callees if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_ADDRESS})
            except Exception:
                values = []
            if len(values) > self.options.max_targets:
                values = []
        if values:
            self.stats.resolved_indirect += 1
        return [self.ctx.resolve(value) for value in values]

    def _call(self, instr: Any, op: str, address: int | None) -> None:
        outputs = self._outputs(instr)
        expressions = self._parameters_of(instr)
        dest = getattr(instr, "dest", None)
        if op in _SYSCALL_OPS:
            targets: list[tuple[int | None, str]] = [(None, "syscall")]
            number = _int_attr(expressions[0], "constant", MAX_ADDRESS) if expressions and _op(expressions[0]) == "MLIL_CONST" else None
            if number is not None:
                name = self.ctx.syscall_name(self.func, number)
                if name:
                    targets = [(None, name)]
                    expressions = expressions[1:]
                    self.stats.named_syscalls += 1
        else:
            targets = self._targets(dest, address)
        memory_in = memory_out = None
        if self.options.track_memory:
            memory_in = self._memory(_call_src_memory(instr))
            memory_out = self._memory(_int_attr(instr, "output_dest_memory"))
        analysed = any(callee is not None and callee in self.ctx.extracted for callee, _ in targets)
        args: list[list[Any]] = []
        writes: list[list[_Write]] = []
        count = len(expressions)
        for position, expression in enumerate(expressions):
            values = self._reads(expression)[0][:MAX_ARG_VARS]
            objects = self._bases(expression)
            group_args: list[Any] = values + [self._read(obj) for obj in objects]
            if analysed:
                # An analysed callee also sees the memory reachable from the argument (conn->buf).
                for obj in objects:
                    deep = _DeepRead(obj, self.index, self.instr_address)
                    self.deep_reads.append(deep)
                    group_args.append(deep)
            if memory_in is not None and objects and self._unknown_origin(objects):
                group_args.append(memory_in)  # aliased memory: what any pointer of unknown origin may point to
            args.append(_unique(group_args)[:MAX_ARG_VARS])
            shallow, deep_write = self._write_mode(targets, address, position, count, analysed)
            group = [self._write(obj, []) for obj in (objects if shallow else [])]
            if self.options.writes_args is not None or self.options.unknown_writes:
                for write in group:
                    write.keep = True  # a rule can label it: keep it visible even if nothing reads it here
            if deep_write:
                for obj in objects:
                    self.deep_writes.append(_DeepWrite(obj, self.index, self.instr_address, group))
            writes.append(group)
        if self.varargs is not None and args and any(consumes_va_list(name) for _, name in targets):
            args[-1].append(self.varargs)
        if op in _TAILCALL_OPS and not outputs and address is not None:
            outputs = [SSAVar(self.address, f"<tailcall@{address:#x}>", 0)]
        if memory_out is not None:
            self._pend(memory_out, Kind.ASSIGN, [] if memory_in is None else [memory_in], address=address)
        if op in _TAILCALL_OPS:
            self.returns.extend(outputs)
        if not targets:
            targets = [(None, "")]
            if op not in _SYSCALL_OPS:
                self.stats.unresolved_indirect += 1
                values = self._values(dest)
                if "indirect-call" in self.options.sink_kinds and values:
                    self.pseudo.setdefault(("indirect-call", self._site_address()), []).extend(values)
        flat_marker = ("args", args)
        if len(targets) == 1:
            callee, name = targets[0]
            for position, output in enumerate(outputs):
                self._pend(output, Kind.CALL, [], callee=callee, args=flat_marker, index=position, address=address)
            if address is not None:
                site = {"address": address, "callee": callee, "name": name, "args": args, "outputs": list(outputs), "memory_out": memory_out, "writes": writes}
                self.sites.append(site)
                for output in outputs:
                    self.call_outputs.setdefault(output, []).append(site)
            return
        per_target: list[list[SSAVar]] = []
        for callee, name in targets:
            label = f"{callee:#x}" if callee is not None else name
            mine = [self._synthetic(f"<{output} via {label}>") for output in outputs]
            per_target.append(mine)
            for position, output in enumerate(mine):
                self._pend(output, Kind.CALL, [], callee=callee, args=flat_marker, index=position, address=address)
            if address is not None:
                site = {"address": address, "callee": callee, "name": name, "args": args, "outputs": mine, "memory_out": memory_out, "writes": writes}
                self.sites.append(site)
                for output in outputs:
                    self.call_outputs.setdefault(output, []).append(site)
        for position, output in enumerate(outputs):
            self._pend(output, Kind.PHI, [group[position] for group in per_target], address=address)

    def _write_mode(
        self, targets: list[tuple[int | None, str]], address: int | None, position: int, count: int, analysed: bool
    ) -> tuple[bool, bool]:
        """Whether the call writes the memory argument ``position`` points to, and the memory reachable from it.

        An analysed callee does both.  Otherwise the rules decide
        (``writes_args``, ``deep_writes_args``), and with ``unknown_writes``
        every pointer argument not declared as a pointer to ``const`` is written.
        """
        if analysed:
            return True, True
        check, deep_check = self.options.writes_args, self.options.deep_writes_args
        where = -1 if address is None else address
        shallow = check is None
        deep = False
        for _, name in targets:
            try:
                if not shallow and check is not None and check(name, where, position, count):
                    shallow = True
                if not deep and deep_check is not None and deep_check(name, where, position, count):
                    deep = True
            except Exception:
                shallow = True
        if not shallow and self.options.unknown_writes:
            shallow = not targets or any(callee is None or self.ctx.writable_argument(callee, position) for callee, _ in targets)
        return shallow or deep, deep

    def _intrinsic(self, instr: Any, op: str, address: int | None) -> None:
        outputs = self._outputs(instr)
        expressions = self._parameters_of(instr)
        args = []
        for expression in expressions:
            args.append(_unique(self._reads(expression)[0] + self._contents(expression))[:MAX_ARG_VARS])
        flat = _unique(item for group in args for item in group)[:MAX_OPERANDS]
        for output in outputs:
            self._pend(output, Kind.ASSIGN, flat, address=address)
        if op == "MLIL_MEMORY_INTRINSIC_SSA":
            if expressions:
                for obj in self._bases(expressions[0]):
                    self._write(obj, list(flat))
            if self.options.track_memory:
                dest = self._memory(_int_attr(instr, "dest_memory"))
                previous = self._memory(_int_attr(instr, "src_memory"))
                if dest is not None:
                    self.memory_stores.append(dest)
                    self._pend(dest, Kind.STORE, _unique(flat + ([] if previous is None else [previous]))[:MAX_OPERANDS], address=address)
        try:
            name = instr.intrinsic.name
        except Exception:
            name = None
        if isinstance(name, str) and name and address is not None:
            # An intrinsic writes no argument's memory through rules (a memory intrinsic's write is modelled above),
            # so every position records an empty write list: rules never fall back to labeling the pointers themselves.
            self.sites.append(
                {
                    "address": address,
                    "callee": None,
                    "name": _clean(name, limit=MAX_NAME_LENGTH),
                    "args": args,
                    "outputs": list(outputs),
                    "memory_out": None,
                    "writes": [[] for _ in args],
                }
            )

    def _jump(self, instr: Any) -> None:
        if "indirect-jump" not in self.options.sink_kinds:
            return
        dest = getattr(instr, "dest", None)
        if not _is_expr(dest) or _op(dest) in _CONST_TARGET_OPS or _value_targets(dest, self.options.max_targets):
            return
        values = self._values(dest)
        if values:
            self.pseudo.setdefault(("indirect-jump", self._site_address()), []).extend(values)

    # -- finishing ---------------------------------------------------------------------

    def _join(self, text: str, sources: list[SSAVar], address: int | None = None) -> SSAVar:
        """A new variable whose labels are the union of ``sources`` (chunked to stay within the operand limit)."""
        items = _unique(sources)
        while len(items) > MAX_OPERANDS:
            chunks = []
            for start in range(0, len(items), MAX_OPERANDS):
                part = self._synthetic(f"{text[:-1]} part>")
                self._define(SSADef(part, Kind.ASSIGN, items[start : start + MAX_OPERANDS]))
                chunks.append(part)
            items = chunks
        var = self._synthetic(text)
        self._define(SSADef(var, Kind.ASSIGN, items, address=address))
        return var

    def _bounded(self, text: str, items: Iterable[SSAVar]) -> list[SSAVar]:
        """``items`` without duplicates; more than :data:`MAX_OPERANDS` are joined into one variable named ``text``."""
        unique = _unique(items)
        if len(unique) <= MAX_OPERANDS:
            return unique
        return [self._join(text, unique)]

    def _param_anchor(self, obj: tuple[str, Any]) -> int | None:
        """The parameter position whose memory ``obj`` is part of (what it points to, or reaches through it)."""
        anchor = anchor_of(obj)
        if anchor[0] != "root":
            return None
        for position, var in self.params.items():
            if var == anchor[1]:
                return position
        return None

    def _entry_content(self, obj: tuple[str, Any]) -> SSAVar | None:
        """The memory a parameter points to when the function is entered.

        Everything reachable through the parameter (``conn->buf``) is part
        of that one value, the memory callers pass in that position.
        """
        position = self._param_anchor(obj)
        if position is None:
            return None
        key = ("root", self.params[position])
        var = self.entry.get(key)
        if var is None:
            var = self.entry[key] = self._synthetic(f"<{self._text(key)} at entry>")
        return var

    def _result_content(self, obj: tuple[str, Any]) -> SSAVar | None:
        """The memory a call's result points to after the call (``*getenv(...)``); a source labels it with the result."""
        if obj[0] != "root" or obj[1] not in self.call_outputs or obj[1] in self.scalar_outputs:
            return None
        var = self.results.get(obj)
        if var is None:
            sites = self.call_outputs[obj[1]]
            address = sites[0]["address"]
            var = self.results[obj] = self._synthetic(f"<{self._text(obj)} at {address:#x}>")
            self._define(SSADef(var, Kind.CONST, address=address))
            for site in sites:
                if var not in site["outputs"] and len(site["outputs"]) < MAX_OUTPUTS:
                    site["outputs"].append(var)
        return var

    def _initial_content(self, obj: tuple[str, Any]) -> SSAVar | None:
        entry = self._entry_content(obj)
        return entry if entry is not None else self._result_content(obj)

    def _expand_deep(self) -> None:
        """Turn the deep writes and reads of calls into writes and reads of the objects reachable at those calls."""
        self._index_stored()
        read_objects = {read.obj for read in self.reads} | {deep.obj for deep in self.deep_reads}
        children = self._children(set(self.writes) | read_objects | self.shared_used)
        for step, request in enumerate(self.deep_writes, 1):
            self._poll(step)
            for obj in self._reachable(request.obj, request.index, children):
                if obj not in read_objects and not is_shared(obj) and self._param_anchor(obj) is None:
                    continue  # nothing here would see it
                write = self._write(obj, [], index=request.index, address=request.address)
                write.keep = True
                if not any(item is write for item in request.group):
                    request.group.append(write)
        children = self._children(set(self.writes) | self.shared_used)
        for step, deep in enumerate(self.deep_reads, 1):
            self._poll(step)
            for obj in self._reachable(deep.obj, deep.index, children):
                if is_shared(obj):
                    deep.parts.append(self._shared_var(obj))
                elif obj in self.writes:
                    read = _Read(obj, deep.index, deep.address)
                    self.reads.append(read)
                    deep.parts.append(read)

    def _finish(self) -> tuple[list[SSADef], list[CallSite], FunctionInfo, set[SSAVar]]:
        self._expand_deep()
        contents: set[SSAVar] = set()
        read_counts: dict[tuple[str, Any], int] = {}
        for read in self.reads:
            read_counts[read.obj] = read_counts.get(read.obj, 0) + 1
        merged: dict[tuple[str, Any], SSAVar | None] = {}
        for step, read in enumerate(self.reads, 1):
            self._poll(step)
            writes = self.writes.get(read.obj, ())
            if writes and read_counts[read.obj] * len(writes) > _MAX_PAIRS_PER_OBJECT:
                # Too many writes and reads of one object to match pairwise: every read sees every write.
                if read.obj not in merged:
                    for write in writes:
                        write.used = True
                    initial = self._initial_content(read.obj)
                    merged[read.obj] = self._join(
                        f"<{self._text(read.obj)} anywhere>", ([initial] if initial is not None else []) + [w.var for w in writes]
                    )
                read.var = merged[read.obj]
                contents.add(read.var)
                continue
            sources: list[SSAVar] = []
            initial = self._initial_content(read.obj)
            if initial is not None:
                sources.append(initial)
            for write in writes:
                if self.reach.reaches(write.index, read.index):
                    write.used = True
                    sources.append(write.var)
            if not sources:
                continue
            where = f"{read.address:#x}" if read.address is not None else f"[{read.index}]"
            read.var = self._join(f"<{self._text(read.obj)} before {where}>", sources)
            contents.add(read.var)

        def resolve(items: Iterable[Any]) -> list[SSAVar]:
            result: dict[SSAVar, None] = {}
            for item in items:
                if isinstance(item, _Read):
                    if item.var is not None:
                        result.setdefault(item.var, None)
                elif isinstance(item, _DeepRead):
                    for var in resolve(item.parts):
                        result.setdefault(var, None)
                elif isinstance(item, SSAVar):
                    result.setdefault(item, None)
            return list(result)

        param_roots = {var: position for position, var in self.params.items()}
        for var in self.params.values():
            # Every parameter gets its entry memory, so a caller's buffer contents never land in the pointer itself.
            self._entry_content(("root", var))
        param_writes: dict[int, list[SSAVar]] = {position: [] for position in self.params}
        shared_writes: dict[tuple[str, Any], list[SSAVar]] = {}
        for obj, items in self.writes.items():
            shared = is_shared(obj)
            position = self._param_anchor(obj)
            for write in items:
                keep = write.used or write.keep or shared or position is not None
                if not keep:
                    continue
                write.used = True
                operands = self._bounded(f"<{write.var.name[1:-1]} inputs>", resolve(write.operands))
                self._define(SSADef(write.var, Kind.ASSIGN, operands, address=write.address))
                if shared:
                    shared_writes.setdefault(obj, []).append(write.var)
                elif position is not None:
                    param_writes[position].append(write.var)
        for obj in sorted(self.shared_used, key=lambda item: (item[0], str(item[1]))):
            proxy = self._shared_var(obj)
            writers = shared_writes.get(obj, [])
            if len(writers) > MAX_OPERANDS:
                writers = [self._join(f"<{self._text(obj)} writes>", writers)]
            self._define(SSADef(proxy, Kind.ASSIGN, writers))
            contents.add(proxy)

        for var, kind, items, extra in self.pending:
            args = extra.get("args")
            if kind is Kind.CALL:
                groups = tuple(tuple(resolve(group)[:MAX_ARG_VARS]) for group in args[1])
                flat = _unique(item for group in groups for item in group)[:MAX_OPERANDS]
                self._define(SSADef(var, Kind.CALL, flat, callee=extra["callee"], args=groups, index=extra["index"], address=extra["address"]))
            else:
                self._define(SSADef(var, kind, self._bounded(f"<{var} inputs>", resolve(items)), address=extra.get("address")))

        sites: list[CallSite] = []
        for site in self.sites:
            groups = tuple(tuple(resolve(group)[:MAX_ARG_VARS]) for group in site["args"])
            written: tuple[tuple[SSAVar, ...], ...] = ()
            if site["writes"] is not None:
                written = tuple(tuple(_unique(w.var for w in group if w.used)) for group in site["writes"])
            sites.append(CallSite(self.address, self._site_address_of(site), site["callee"], site["name"], groups, tuple(site["outputs"]), site["memory_out"], written))
        for (kind, address), values in sorted(self.pseudo.items(), key=lambda item: (item[0][1], item[0][0])):
            sites.append(CallSite(self.address, address, None, "", (tuple(_unique(values)[:MAX_ARG_VARS]),), kind=kind))

        returns = self._bounded("<returned values>", resolve(self.returns))
        info = FunctionInfo(
            self.address,
            function_name(self.func),
            tuple(returns),
            param_writes=tuple(
                (position, tuple(self._bounded(f"<written through parameter {position}>", items)))
                for position, items in sorted(param_writes.items())
            ),
            varargs=self.varargs_index,
            memory_writes=tuple(self._bounded("<stored memory>", self.memory_stores)),
            param_contents=tuple(
                (param_roots[obj[1]], var) for obj, var in sorted(self.entry.items(), key=lambda item: param_roots[item[0][1]])
            ),
        )
        return list(self.defs.values()), sites, info, contents

    def _site_address_of(self, site: dict[str, Any]) -> int:
        return site["address"]


def _start(func: Any) -> int | None:
    try:
        value = func.start
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_ADDRESS:
        return None
    return int(value)


def _callee_addresses(func: Any) -> list[int]:
    """Direct call targets of ``func`` (``Function.callee_addresses``, else ``Function.callees``)."""
    try:
        values = list(func.callee_addresses)
    except Exception:
        values = None
    if values is None:
        try:
            values = [_start(item) for item in func.callees]
        except Exception:
            values = []
    return sorted({v for v in values if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_ADDRESS})


def _thunk_target(ctx: _Context, func: Any) -> tuple[int | None, str] | None:
    """Where a thunk (``jmp [__imp_x]``, a PLT stub, ``j_`` wrapper) leads: (address or None, name); None if ``func`` is not a thunk."""
    try:
        flag = func.is_thunk
    except Exception:
        flag = None
    if flag is False:
        # Function.is_thunk is also False whenever the function's LLIL is not generated yet
        # (llil_if_available is None): only then is the answer no proof, and the IL shape decides.
        try:
            known = func.llil_if_available is not None
        except Exception:
            known = True
        if known or not _is_tiny(func):
            # Binary Ninja says it does not even start with a tail call; or the function is too large to be
            # a thunk, and reading its MLIL here would generate IL for functions a limited run never analyses.
            return None
    ssa = _ssa_function(func)
    if ssa is None:
        return None
    try:
        instructions = []
        for instr in _instructions(ssa):
            instructions.append(instr)
            if len(instructions) > _MAX_THUNK_INSTRUCTIONS:
                return None
    except Exception:
        return None
    body = [instr for instr in instructions if _op(instr) != "MLIL_NOP"]
    if not body or _op(body[-1]) not in _THUNK_OPS:
        return None
    if any(_op(instr) in _CALL_OPS or _op(instr) in _STORE_OPS for instr in body[:-1]):
        return None
    if not _passes_parameters_through(func, body[-1]):
        return None  # a tail call that changes its arguments is a real function, not a thunk
    dest = getattr(body[-1], "dest", None)
    if _is_expr(dest) and _op(dest) in _CONST_TARGET_OPS:
        target = ctx.code_address(_signed_attr(dest, "constant"))
        if target is None:
            return None
        return target, ctx.name_at(target)
    if _is_expr(dest) and _op(dest) in _LOAD_OPS:
        slot = getattr(dest, "src", None)
        if _is_expr(slot) and _op(slot) in _CONST_TARGET_OPS:
            address = _addr_attr(slot, "constant")
            if address is not None:
                name = ctx.name_at(address)
                if name:
                    return None, name
    return None


def _is_tiny(func: Any) -> bool:
    """``func`` spans fewer than :data:`_MAX_UNPROVEN_THUNK_BYTES` (read without generating any IL)."""
    try:
        low, high = func.lowest_address, func.highest_address
    except Exception:
        return False
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (low, high)):
        return False
    return 0 <= high - low < _MAX_UNPROVEN_THUNK_BYTES


def _passes_parameters_through(func: Any, instr: Any) -> bool:
    """The tail call's arguments (if any) are the function's entry values, unchanged and in order.

    Each argument must read version 0 of a variable (its value on entry); where
    the function declares parameters, argument ``i`` must be parameter ``i``.
    """
    try:
        params = list(getattr(instr, "params", None) or [])
    except Exception:
        return False
    if _is_expr(params) and _op(params) in _PARAM_LIST_OPS:
        params = list(getattr(params, "src", None) or [])
    if not params:
        return True
    try:
        own = [_variable_identity(var) for var in func.parameter_vars]
    except Exception:
        return False
    if own and len(params) > len(own):
        return False
    seen = set()
    for position, param in enumerate(params):
        source = getattr(param, "src", None)
        if _op(param) != "MLIL_VAR_SSA" or getattr(source, "version", None) != 0:
            return False
        identity = _variable_identity(getattr(source, "var", None))
        if identity in seen or (own and identity != own[position]):
            return False
        seen.add(identity)
    return True


_POLL_FUNCTIONS = 256
"""The whole-program passes of :func:`extract_program` check for cancellation every this many functions."""


def _checkpoint(
    position: int, total: int, what: str, cancelled: Callable[[], bool] | None, progress: Callable[[str], None] | None
) -> None:
    """Every :data:`_POLL_FUNCTIONS` functions of a pass: report progress and stop when the run was cancelled."""
    if not position or position % _POLL_FUNCTIONS:
        return
    if cancelled is not None and cancelled():
        raise _Cancelled()
    if progress is not None:
        progress(f"{what} {position}/{total}")


def _resolve_thunks(
    ctx: _Context,
    functions: list[tuple[int, Any]],
    cancelled: Callable[[], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[tuple[int, Any]]:
    """Record every thunk in ``ctx.thunks`` (following chains) and return the other functions.

    With ``cancelled``, :class:`_Cancelled` is raised when it turns True (checked every
    :data:`_POLL_FUNCTIONS` functions).
    """
    direct: dict[int, tuple[int | None, str]] = {}
    for position, (start, func) in enumerate(functions):
        _checkpoint(position, len(functions), "resolving thunks", cancelled, progress)
        target = _thunk_target(ctx, func)
        if target is not None:
            name = target[1] or function_name(func)
            direct[start] = (target[0], name)
    for start, (target, name) in direct.items():
        hops = 0
        while target is not None and target in direct and hops < _MAX_THUNK_HOPS and target != start:
            target, name = direct[target][0], direct[target][1] or name
            hops += 1
        ctx.thunks[start] = (target, name or function_name(dict(functions).get(start)))
    ctx.stats.thunks = len(direct)
    return [(start, func) for start, func in functions if start not in direct]


def _select_functions(
    ctx: _Context, unique: dict[int, Any], functions: list[tuple[int, Any]], progress: Callable[[str], None] | None
) -> list[tuple[int, Any]]:
    """The functions a run extracts: thunks resolved, limited to ``options.roots`` and ranked under ``max_functions``.

    Records the priority order and what was left out in ``ctx.stats``; raises
    :class:`_Cancelled` when the run is cancelled.
    """
    options, stats, cancelled = ctx.options, ctx.stats, ctx.cancelled
    functions = _resolve_thunks(ctx, functions, cancelled, progress)
    callees: dict[int, list[int]] = {}

    def edges() -> dict[int, list[int]]:
        if not callees:
            for position, (start, func) in enumerate(functions):
                _checkpoint(position, len(functions), "reading the call graph", cancelled, progress)
                resolved = []
                for target in _callee_addresses(func):
                    final = ctx.resolve(target)[0]
                    resolved.append(final if final is not None else target)
                callees[start] = resolved
        return callees

    if options.roots:
        # A root that is itself a thunk (a j_ wrapper, a PLT stub) stands for the function it leads to.
        roots = [ctx.thunks[root][0] if root in ctx.thunks else root for root in options.roots]
        starts = dict(functions)
        scope = set(reachable_functions(edges(), [root for root in roots if root is not None and root in starts]))
        inside = [(start, func) for start, func in functions if start in scope]
        stats.out_of_scope = len(functions) - len(inside)
        functions = inside
    priority: list[int] = [start for start, _ in functions]
    if len(functions) > options.max_functions:
        if options.relevant is not None:
            graph = edges()
            relevance: dict[str, bool] = {}

            def relevant(name: str) -> bool:
                # The same import names recur in thousands of functions: match each name against the rules once.
                hit = relevance.get(name)
                if hit is None:
                    hit = relevance[name] = bool(options.relevant(name))
                return hit

            interesting = set()
            for position, (start, func) in enumerate(functions):
                _checkpoint(position, len(functions), "ranking functions", cancelled, progress)
                names = [function_name(func)] + [ctx.resolve(target)[1] for target in graph.get(start, ())]
                if any(name and relevant(name) for name in names):
                    interesting.add(start)
            priority = rank_by_proximity([start for start, _ in functions], graph, interesting)
            kept = set(priority[: options.max_functions])
            stats.relevant_skipped = tuple(
                function_name(unique[start]) or f"{start:#x}" for start in sorted(interesting - kept)
            )
        else:
            kept = {start for start, _ in functions[: options.max_functions]}
        stats.over_limit = len(functions) - options.max_functions
        functions = [(start, func) for start, func in functions if start in kept]
    stats.priority = tuple(priority)
    return functions


def extract_program(
    view: Any,
    options: ExtractOptions | None = None,
    *,
    progress: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[Program, ExtractStats]:
    """Definitions, call sites and returns of (up to ``max_functions``) functions of ``view``."""
    options = options or ExtractOptions()
    stats = ExtractStats()
    ctx = _Context(view, options, stats, cancelled)
    try:
        candidates = list(view.functions)
    except Exception:
        candidates = []
    unique: dict[int, Any] = {}
    for func in candidates:
        start = _start(func)
        if start is not None:
            stats.total_functions += 1
            unique.setdefault(start, func)
    functions = sorted(unique.items(), key=lambda item: item[0])
    try:
        functions = _select_functions(ctx, unique, functions, progress)
    except _Cancelled:
        stats.cancelled = True
        return Program((), (), (), frozenset()), stats
    ctx.extracted = {start for start, _ in functions}
    stats.priority = tuple(start for start in stats.priority if start in ctx.extracted)
    defs: list[SSADef] = []
    sites: list[CallSite] = []
    infos: list[FunctionInfo] = []
    contents: set[SSAVar] = set()
    for position, (start, func) in enumerate(functions):
        if cancelled is not None and cancelled():
            stats.cancelled = True
            break
        if progress is not None and position % 16 == 0:
            progress(f"extracting SSA {position}/{len(functions)}")
        extractor = _FunctionExtractor(ctx, func, start)
        try:
            result = extractor.run()
        except _Cancelled:
            stats.cancelled = True
            break
        except Exception as exc:  # a broken function is skipped, not fatal
            stats.failed += 1
            log_debug(f"skipped function {start:#x}: {type(exc).__name__}: {exc}")
            continue
        if result is None:
            continue
        function_defs, function_sites, info, function_contents = result
        stats.functions += 1
        defs.extend(function_defs)
        sites.extend(function_sites)
        infos.append(info)
        contents.update(function_contents)
    return Program(defs, infos, sites, frozenset(contents)), stats


# ------------------------------------------------------------- inspection


@dataclass(frozen=True)
class AddressInfo:
    """What the analysis would see at one address of one function (for commands and checks)."""

    function: int
    function_start: bool
    defined: tuple[SSAVar, ...]
    used: tuple[SSAVar, ...]
    parameters: tuple[SSAVar, ...]
    call_arguments: int | None
    callee_name: str


def _functions_containing(view: Any, address: int) -> list[Any]:
    try:
        found = list(view.get_functions_containing(address))
    except Exception:
        found = []
    if not found:
        func = _function_at(view, address)
        if func is not None:
            found = [func]
    return found


def inspect_address(view: Any, address: int, options: ExtractOptions | None = None) -> list[AddressInfo]:
    """Variables defined and read at ``address``, per containing function, as one run would extract them."""
    options = options or ExtractOptions()
    result = []
    containing = _functions_containing(view, address)
    if not containing:
        return result
    ctx = _Context(view, options, ExtractStats(), None)
    unique: dict[int, Any] = {}
    try:
        for func in view.functions:
            start = _start(func)
            if start is not None:
                unique.setdefault(start, func)
    except Exception:
        unique = {}
    # Like a run: calls through thunks reach their targets, and calls to the other functions of the view
    # may write through their arguments.  Only the functions a call here reaches are checked for being
    # thunks (on demand), not every function of the view.
    ctx.use_lazy_thunks(unique)
    for func in containing:
        start = _start(func)
        if start is None:
            continue
        try:
            extracted = _FunctionExtractor(ctx, func, start).run()
        except Exception as exc:
            log_debug(f"cannot inspect {start:#x}: {type(exc).__name__}: {exc}")
            extracted = None
        if extracted is None:
            continue
        defs, sites, info, _ = extracted
        defined = [d.var for d in defs if d.address == address]
        used: dict[SSAVar, None] = {}
        for definition in defs:
            if definition.address == address:
                for operand in definition.operands:
                    used.setdefault(operand, None)
        call_arguments = None
        callee_name = ""
        for site in sites:
            if site.address != address:
                continue
            for group in site.args:
                for var in group:
                    used.setdefault(var, None)
            if site.is_call and call_arguments is None:
                call_arguments = len(site.args)
                callee_name = site.callee_name
            for group in site.writes:
                for var in group:
                    if var not in defined:
                        defined.append(var)
        parameters = [d.var for d in defs if d.kind is Kind.PARAM] + [var for _, var in info.param_contents]
        result.append(
            AddressInfo(
                start,
                start == address,
                tuple(defined),
                tuple(var for var in used if var not in defined),
                tuple(parameters) if start == address else (),
                call_arguments,
                callee_name,
            )
        )
    return result


def analysis_idle(view: Any) -> bool:
    """Binary Ninja's initial analysis has finished (True when the state cannot be read)."""
    try:
        state = view.analysis_progress.state
    except Exception:
        return True
    name = getattr(state, "name", None)
    if isinstance(name, str):
        return name == "IdleState"
    return True


def binary_context(view: Any) -> dict[str, str]:
    """``name`` and ``path`` of the analysed file and the SHA-256 of its raw bytes (when readable)."""
    result: dict[str, str] = {}
    file = getattr(view, "file", None)
    path = ""
    for attribute in ("original_filename", "filename"):
        try:
            value = getattr(file, attribute)
        except Exception:
            value = None
        if isinstance(value, str) and value:
            path = value
            break
    if path:
        result["path"] = _clean(path, limit=4096)
        # The last segment on every OS: a database made on Windows keeps a backslash path on macOS and Linux.
        result["name"] = _clean(path.replace("\\", "/").rsplit("/", 1)[-1], limit=4096)
    try:
        raw = getattr(file, "raw", None) or view
        start, length = int(raw.start), int(raw.length)
        if 0 < length <= _HASH_LIMIT:
            digest = hashlib.sha256()
            offset = 0
            while offset < length:
                chunk = raw.read(start + offset, min(_HASH_CHUNK, length - offset))
                if not chunk:
                    break
                digest.update(chunk)
                offset += len(chunk)
            if offset == length:
                result["sha256"] = digest.hexdigest()
    except Exception:
        pass
    return result


# ---------------------------------------------------------------- highlights


def _standard_name(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and not hasattr(value, "name"):
        # The real get_instr_highlight copies the core struct's c_uint8 fields: color and mix_color are plain ints.
        try:
            value = bn.HighlightStandardColor(value)
        except Exception:
            return "none"
    name = getattr(value, "name", None)
    if not isinstance(name, str):
        return "none"
    if name.endswith("HighlightColor"):
        name = name[: -len("HighlightColor")]
    name = name.lower()
    if name == "no":
        return "none"
    return name if name in STANDARD_COLORS else "none"


def _byte_attr(value: Any, name: str, default: int) -> int:
    try:
        item = getattr(value, name)
    except Exception:
        return default
    if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 255:
        return default
    return int(item)


def highlight_to_spec(color: Any) -> HighlightSpec:
    """Describe a Binary Ninja ``HighlightColor`` (or standard color) as a :class:`HighlightSpec`."""
    if color is None:
        return HighlightSpec()
    try:
        style = getattr(color, "style", None)
    except Exception:
        return HighlightSpec()
    if style is None:
        return HighlightSpec("standard", _standard_name(color))
    style_name = getattr(style, "name", "")
    alpha = _byte_attr(color, "alpha", 255)
    if style_name == "CustomHighlightColor":
        return HighlightSpec(
            "custom",
            red=_byte_attr(color, "red", 0),
            green=_byte_attr(color, "green", 0),
            blue=_byte_attr(color, "blue", 0),
            alpha=alpha,
        )
    if style_name == "MixedHighlightColor":
        return HighlightSpec(
            "mixed",
            _standard_name(getattr(color, "color", None)),
            _standard_name(getattr(color, "mix_color", None)),
            _byte_attr(color, "mix", 0),
            alpha=alpha,
        )
    return HighlightSpec("standard", _standard_name(getattr(color, "color", None)), alpha=alpha)


def spec_to_highlight(spec: HighlightSpec) -> Any:
    """A Binary Ninja ``HighlightColor`` for ``spec``."""
    standard = bn.HighlightStandardColor
    if spec.style == "custom":
        return bn.HighlightColor(red=spec.red, green=spec.green, blue=spec.blue, alpha=spec.alpha)
    color = getattr(standard, _STANDARD_MEMBERS[spec.color])
    if spec.style == "mixed":
        mix_color = getattr(standard, _STANDARD_MEMBERS[spec.mix_color])
        return bn.HighlightColor(color=color, mix_color=mix_color, mix=spec.mix, alpha=spec.alpha)
    return bn.HighlightColor(color=color, alpha=spec.alpha)


# --------------------------------------------------------------- annotations


@contextlib.contextmanager
def _transaction(view: Any) -> Iterator[None]:
    manager = None
    factory = getattr(view, "undoable_transaction", None)
    if callable(factory):
        try:
            manager = factory()
        except Exception:
            manager = None
    if manager is None:
        yield
    else:
        with manager:
            yield


def _get_comment(view: Any, func: Any, address: int) -> str:
    try:
        value = func.get_comment_at(address) if func is not None else view.get_comment_at(address)
    except Exception:
        return ""
    return value if isinstance(value, str) else ""


def _set_comment(view: Any, func: Any, address: int, text: str) -> None:
    if func is not None:
        func.set_comment_at(address, text)
    else:
        view.set_comment_at(address, text)


def _get_highlight(func: Any, address: int) -> HighlightSpec:
    try:
        return highlight_to_spec(func.get_instr_highlight(address))
    except Exception:
        return HighlightSpec()


def _ensure_tag_type(view: Any) -> bool:
    try:
        if view.get_tag_type(TAG_TYPE_NAME) is None:
            view.create_tag_type(TAG_TYPE_NAME, TAG_ICON)
        return view.get_tag_type(TAG_TYPE_NAME) is not None
    except Exception as exc:
        log_debug(f"cannot create the tag type: {exc}")
        return False


def _our_tags(func: Any, address: int, text: str) -> list[Any]:
    try:
        tags = list(func.get_tags_at(address))
    except Exception:
        return []
    return [tag for tag in tags if getattr(getattr(tag, "type", None), "name", None) == TAG_TYPE_NAME and getattr(tag, "data", None) == text]


def _apply(view: Any, items: list[PlannedAnnotation], max_bytes: int) -> tuple[tuple[Annotation, ...], bool]:
    """Carry out ``items`` (inside the caller's undo step); return what was done and whether the byte budget cut it.

    Before a plan changes the view, the :class:`Annotation` it would record is
    sized (:func:`~.core.snapshot.annotation_size`); when it does not fit in
    what is left of ``max_bytes`` the plan and every later one are skipped.  A
    change that fails only makes the recorded annotation smaller.
    """
    applied: list[Annotation] = []
    spent = 0
    truncated = False
    tags_ready = any(plan.tag for plan in items) and _ensure_tag_type(view)
    for plan in items:
        func = _function_at(view, plan.function)
        comment = None
        previous_comment = ""
        if plan.comment is not None:
            previous_comment = _get_comment(view, func, plan.address)
            combined = f"{previous_comment}\n{plan.comment}" if previous_comment else plan.comment
            if len(combined) <= MAX_COMMENT_LENGTH and not _COMMENT_CONTROL.search(combined):
                comment = combined
            else:
                previous_comment = ""
        highlight = previous_highlight = None
        if plan.highlight is not None and func is not None:
            previous_highlight = _get_highlight(func, plan.address)
            highlight = plan.highlight
        tag = None
        if plan.tag and tags_ready and func is not None:
            text = plan.tag[:MAX_TAG_LENGTH]
            if not _COMMENT_CONTROL.search(text) and not _our_tags(func, plan.address, text):
                tag = text
        if comment is None and highlight is None and tag is None:
            continue
        owner = plan.function if func is not None else None
        size = annotation_size(Annotation(plan.address, owner, comment, previous_comment, highlight, previous_highlight, tag))
        if spent + size > max_bytes:
            truncated = True
            break
        spent += size
        if comment is not None:
            try:
                _set_comment(view, func, plan.address, comment)
            except Exception as exc:
                log_debug(f"could not comment {plan.address:#x}: {exc}")
                comment = None
        if highlight is not None:
            try:
                func.set_user_instr_highlight(plan.address, spec_to_highlight(highlight))
            except Exception as exc:
                log_debug(f"could not highlight {plan.address:#x}: {exc}")
                highlight = None
        if tag is not None:
            try:
                func.add_tag(TAG_TYPE_NAME, tag, plan.address)
            except Exception as exc:
                log_debug(f"could not tag {plan.address:#x}: {exc}")
                tag = None
        if comment is None and highlight is None and tag is None:
            continue
        if highlight is None:
            previous_highlight = None
        applied.append(Annotation(plan.address, owner, comment, previous_comment, highlight, previous_highlight, tag))
    return tuple(applied), truncated


def _clear(view: Any, annotations: Iterable[Annotation]) -> int:
    """Undo ``annotations`` (inside the caller's undo step); return how many were restored."""
    restored = 0
    for item in reversed(list(annotations)):
        func = _function_at(view, item.function) if item.function is not None else None
        if item.function is not None and func is None:
            continue
        touched = False
        if item.comment is not None and _get_comment(view, func, item.address) == item.comment:
            try:
                _set_comment(view, func, item.address, item.previous_comment)
                touched = True
            except Exception as exc:
                log_debug(f"could not restore the comment at {item.address:#x}: {exc}")
        if item.highlight is not None and func is not None:
            if _get_highlight(func, item.address) == item.highlight:
                previous = item.previous_highlight or HighlightSpec()
                try:
                    func.set_user_instr_highlight(item.address, spec_to_highlight(previous))
                    touched = True
                except Exception as exc:
                    log_debug(f"could not restore the highlight at {item.address:#x}: {exc}")
        if item.tag is not None and func is not None:
            for tag in _our_tags(func, item.address, item.tag)[:1]:
                try:
                    func.remove_user_address_tag(item.address, tag)
                    touched = True
                except Exception as exc:
                    log_debug(f"could not remove the tag at {item.address:#x}: {exc}")
        if touched:
            restored += 1
    return restored


def apply_annotations(
    view: Any, planned: Iterable[PlannedAnnotation], *, max_bytes: int = MAX_ANNOTATION_BYTES
) -> tuple[Annotation, ...]:
    """Carry out ``planned`` in one undo step; return what was done (with the previous state).

    An existing comment is kept and the plugin's text is appended below it.
    An address whose existing comment cannot be stored safely (too long or
    with control characters) gets no comment.  Tags go into the
    :data:`TAG_TYPE_NAME` tag type (created when needed).  Plans stop where
    the recorded annotations would exceed ``max_bytes`` of snapshot text.
    """
    items = list(planned)
    with _transaction(view):
        applied, _ = _apply(view, items, max_bytes)
    return applied


def clear_annotations(view: Any, annotations: Iterable[Annotation]) -> int:
    """Undo ``annotations`` where they are still as the plugin left them (one undo step); return how many were restored.

    A comment or highlight the user changed afterwards is left alone; a tag
    is removed while a tag of the plugin's type with the same text is there.
    """
    with _transaction(view):
        return _clear(view, annotations)


def replace_annotations(
    view: Any,
    previous: Iterable[Annotation],
    planned: Iterable[PlannedAnnotation],
    *,
    max_bytes: int = MAX_ANNOTATION_BYTES,
    then: Callable[[tuple[Annotation, ...], bool], Any] | None = None,
) -> tuple[tuple[Annotation, ...], bool]:
    """Undo ``previous`` and carry out ``planned``, as one undo step.

    Returns the annotations made and whether ``max_bytes`` (of snapshot text,
    :func:`~.core.snapshot.annotation_size`) cut the plan.  ``then(annotations,
    truncated)`` runs inside the same undo step, after the edits (to store the
    results that record them): an exception it raises reverts every edit.
    """
    items = list(planned)
    with _transaction(view):
        _clear(view, previous)
        applied, truncated = _apply(view, items, max_bytes)
        if then is not None:
            then(applied, truncated)
    return applied, truncated


# ------------------------------------------------------------------ metadata


def _query(view: Any, key: str) -> Any:
    """The metadata stored under ``key`` (None when there is none).

    Reading a stored value can fail inside Binary Ninja (an unsupported type,
    data nested too deeply): that is a :class:`ParseError`, so the commands
    that remove unreadable data can still do so.
    """
    try:
        return view.query_metadata(key)
    except KeyError:
        return None
    except Exception as exc:
        raise ParseError(f"the stored {key} cannot be read ({type(exc).__name__})") from None


def remove_metadata(view: Any, key: str) -> None:
    try:
        view.remove_metadata(key)
    except KeyError:
        pass


def load_snapshot(view: Any) -> Snapshot | None:
    """The stored results, None when there are none; :class:`ParseError` when they are unreadable."""
    raw = _query(view, SNAPSHOT_KEY)
    if raw is None:
        return None
    return decode_snapshot(raw)


def store_snapshot(view: Any, snapshot: Snapshot) -> Snapshot:
    """Store ``snapshot`` (reduced if needed so it can be read back); return what was stored.

    Nothing is stored when even the reduced snapshot could not be read back
    (:class:`~.core.errors.ModelError` from :func:`~.core.snapshot.fit_snapshot`).
    """
    stored, text = fit_snapshot(snapshot)
    view.store_metadata(SNAPSHOT_KEY, text)
    return stored


def load_view_rules(view: Any) -> str | None:
    """The rules text stored in the view (None when the view has none)."""
    raw = _query(view, RULES_KEY)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ParseError("the rules stored in this view are not text")
    return raw


def store_view_rules(view: Any, text: str) -> None:
    view.store_metadata(RULES_KEY, str(text))


def load_rules_origin(view: Any) -> str:
    """Where the view's stored rules came from ("" when unknown or unreadable: it is informational only)."""
    try:
        raw = _query(view, RULES_ORIGIN_KEY)
    except ParseError:
        return ""
    if not isinstance(raw, str):
        return ""
    return _CONTROL.sub("?", raw[:4096])


def store_rules_origin(view: Any, text: str) -> None:
    if text:
        view.store_metadata(RULES_ORIGIN_KEY, str(text)[:4096])
    else:
        remove_metadata(view, RULES_ORIGIN_KEY)


def load_manual_sources(view: Any) -> tuple[ManualSource, ...]:
    raw = _query(view, MANUAL_KEY)
    if raw is None:
        return ()
    return parse_manual_sources(raw)


def store_manual_sources(view: Any, sources: Iterable[ManualSource]) -> None:
    """Store ``sources`` (none: remove the key); :class:`DataflowError` when they could not be read back."""
    items = tuple(sources)
    if not items:
        remove_metadata(view, MANUAL_KEY)
        return
    text = dump_manual_sources(items)
    if len(text) > MAX_MANUAL_BYTES:  # ASCII text: characters are bytes
        raise DataflowError(f"too many manual sources to store in this view ({len(items)}); remove some first")
    view.store_metadata(MANUAL_KEY, text)


def load_manual_sinks(view: Any) -> tuple[ManualSink, ...]:
    raw = _query(view, MANUAL_SINKS_KEY)
    if raw is None:
        return ()
    return parse_manual_sinks(raw)


def store_manual_sinks(view: Any, sinks: Iterable[ManualSink]) -> None:
    """Store ``sinks`` (none: remove the key); :class:`DataflowError` when they could not be read back."""
    items = tuple(sinks)
    if not items:
        remove_metadata(view, MANUAL_SINKS_KEY)
        return
    text = dump_manual_sinks(items)
    if len(text) > MAX_MANUAL_BYTES:  # ASCII text: characters are bytes
        raise DataflowError(f"too many manual sinks to store in this view ({len(items)}); remove some first")
    view.store_metadata(MANUAL_SINKS_KEY, text)
