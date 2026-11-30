"""Immutable data model shared by every core module.

``Label``/``LabelSet`` describe what is propagated, ``SSAVar``/``SSADef``
describe the program (one definition per SSA variable), ``CallSite``,
``FunctionInfo`` and ``Flow`` add what the engine needs for calls and
user-defined propagation, and ``Program`` bundles them.

Every constructor validates its input and raises :class:`~.errors.ModelError`.
Nothing here imports Binary Ninja.
"""

from __future__ import annotations

import enum
import re
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Iterator

from .errors import ModelError

__all__ = [
    "COLOR_NAMES",
    "EMPTY",
    "MAX_ADDRESS",
    "MAX_ARGS",
    "MAX_ARG_VARS",
    "MAX_INDEX",
    "MAX_LABEL_NAME_LENGTH",
    "MAX_NAME_LENGTH",
    "MAX_OPERANDS",
    "MAX_OUTPUTS",
    "MAX_VERSION",
    "GLOBAL_PREFIX",
    "MEMORY_NAME",
    "SITE_KINDS",
    "VARARGS_NAME",
    "CallSite",
    "Flow",
    "FunctionInfo",
    "Kind",
    "Label",
    "LabelSet",
    "Program",
    "SSADef",
    "SSAVar",
    "article",
    "check_color",
    "check_int",
    "check_label_name",
    "check_text",
    "index_defs",
    "index_functions",
    "is_global_name",
    "is_synthetic_name",
    "memory_var",
    "short_repr",
]

MAX_ADDRESS = (1 << 64) - 1
MAX_VERSION = (1 << 63) - 1
MAX_INDEX = 1023
MAX_NAME_LENGTH = 1024
MAX_LABEL_NAME_LENGTH = 64
MAX_OPERANDS = 4096
MAX_ARGS = 256
MAX_ARG_VARS = 256
MAX_OUTPUTS = 64

MEMORY_NAME = "<mem>"
"""Name of the SSA variables that stand for memory versions (``<mem>#3``)."""

GLOBAL_PREFIX = "<global "
"""Names starting with this stand for a global memory object (``<global 0x404000>``).

The engine joins every variable of that name across all functions, so a global
written in one function is seen by every function that reads it."""

VARARGS_NAME = "<varargs>"
"""Name of the parameter variable that collects the variadic arguments of a function."""

SITE_KINDS = ("call", "indirect-call", "indirect-jump", "store-address", "load-address")
"""Kinds of :class:`CallSite`: real calls, and the pseudo sites the extractor
records so that sink rules can check an unresolved call or jump target or the
address of a store or load (``args[0]`` holds the variables read by it)."""

COLOR_NAMES = ("blue", "green", "cyan", "red", "magenta", "yellow", "orange", "white", "black")
"""The Binary Ninja standard highlight colors a label may use (or ``#rrggbb``)."""

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_LABEL_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 _.:/+-]*[A-Za-z0-9_.:/+-])?")
_HEX_COLOR = re.compile(r"#[0-9a-f]{6}")


# ------------------------------------------------------------------ helpers


def article(word: str) -> str:
    """``word`` with its indefinite article: ``an indirect-call``, ``a store-address``."""
    first = str(word)[:1].lower()
    return f"{'an' if first and first in 'aeiou' else 'a'} {word}"


def short_repr(value: Any, limit: int = 60) -> str:
    """A bounded, never-failing description of ``value`` for error messages."""
    if isinstance(value, str):
        text = repr(value[: limit + 1])
    elif isinstance(value, (int, float, bool)) or value is None:
        try:
            text = repr(value)
        except ValueError:  # an int too large for str() since Python 3.11
            text = "<huge int>"
    else:
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def check_int(value: Any, what: str, *, minimum: int = 0, maximum: int = MAX_ADDRESS) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(f"{what} must be an integer, not {type(value).__name__}")
    if value < minimum or value > maximum:
        raise ModelError(f"{what} {short_repr(value)} is outside {minimum}..{maximum}")
    return int(value)


def _check_optional_int(value: Any, what: str, *, maximum: int = MAX_ADDRESS) -> int | None:
    if value is None:
        return None
    return check_int(value, what, maximum=maximum)


def check_text(value: Any, what: str, *, max_length: int = MAX_NAME_LENGTH, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ModelError(f"{what} must be a string, not {type(value).__name__}")
    if not value and not allow_empty:
        raise ModelError(f"{what} must not be empty")
    if len(value) > max_length:
        raise ModelError(f"{what} is longer than {max_length} characters")
    if _CONTROL.search(value):
        raise ModelError(f"{what} contains control characters")
    return str(value)


def check_label_name(value: Any, what: str = "label name") -> str:
    name = check_text(value, what, max_length=MAX_LABEL_NAME_LENGTH)
    if not _LABEL_NAME.fullmatch(name):
        raise ModelError(
            f"{what} {short_repr(name)} must start and end with a letter, digit or one of _ . : / + - "
            "and may contain spaces in between"
        )
    return name


def check_color(value: Any) -> str:
    if not isinstance(value, str):
        raise ModelError(f"label color must be a string, not {type(value).__name__}")
    color = value.strip().lower()
    if color in COLOR_NAMES or _HEX_COLOR.fullmatch(color):
        return color
    raise ModelError(f"unknown label color {short_repr(value)}: use one of {', '.join(COLOR_NAMES)} or #rrggbb")


def _iterate(value: Any, what: str) -> Iterator[Any]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ModelError(f"{what} must be a collection, not {type(value).__name__}")
    try:
        return iter(value)
    except TypeError:
        raise ModelError(f"{what} must be iterable, not {type(value).__name__}") from None


def _var_tuple(values: Any, what: str, func: int, limit: int) -> tuple[SSAVar, ...]:
    items = []
    for item in _iterate(values, what):
        if not isinstance(item, SSAVar):
            raise ModelError(f"{what} must contain SSAVar objects, not {type(item).__name__}")
        if item.func != func:
            raise ModelError(f"{what}: {item} belongs to function {item.func:#x}, not {func:#x}")
        items.append(item)
        if len(items) > limit:
            raise ModelError(f"{what} has more than {limit} variables")
    return tuple(items)


def _arg_groups(values: Any, what: str, func: int) -> tuple[tuple[SSAVar, ...], ...]:
    groups = []
    for position, group in enumerate(_iterate(values, what)):
        if position >= MAX_ARGS:
            raise ModelError(f"{what} has more than {MAX_ARGS} arguments")
        groups.append(_var_tuple(group, f"{what}[{position}]", func, MAX_ARG_VARS))
    return tuple(groups)


def is_synthetic_name(name: str) -> bool:
    """Names starting with ``<`` are reserved for variables the extractor invents."""
    return isinstance(name, str) and name.startswith("<")


def is_global_name(name: str) -> bool:
    """``name`` stands for a global memory object shared by every function."""
    return isinstance(name, str) and name.startswith(GLOBAL_PREFIX)


# ------------------------------------------------------------------- labels


@dataclass(frozen=True, order=True, slots=True)
class Label:
    """A user-defined label: a name and the highlight color used to show it."""

    name: str
    color: str = "red"

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", check_label_name(self.name))
        object.__setattr__(self, "color", check_color(self.color))

    def __str__(self) -> str:
        return self.name


class LabelSet(frozenset):
    """An immutable set of :class:`Label`; ``join`` is set union.

    ``LabelSet`` is a ``frozenset`` subclass, so membership, subset tests and
    equality with plain sets work as usual.  ``|``, ``&`` and ``-`` return
    ``LabelSet`` again, and ``repr``/``sorted`` are deterministic.
    """

    __slots__ = ()

    def __new__(cls, labels: Iterable[Label] = ()) -> LabelSet:
        if type(labels) is cls:
            return labels  # type: ignore[return-value]
        items = []
        for item in _iterate(labels, "a label set"):
            if not isinstance(item, Label):
                raise ModelError(f"a label set may only contain Label objects, not {type(item).__name__}")
            items.append(item)
        return super().__new__(cls, items)

    def join(self, *others: Iterable[Label]) -> LabelSet:
        """The union of this set and ``others`` (the lattice join)."""
        if not others:
            return self
        return LabelSet(frozenset.union(self, *(LabelSet(other) for other in others)))

    def meet(self, *others: Iterable[Label]) -> LabelSet:
        """The intersection of this set and ``others`` (the lattice meet)."""
        if not others:
            return self
        return LabelSet(frozenset.intersection(self, *(LabelSet(other) for other in others)))

    def leq(self, other: Iterable[Label]) -> bool:
        """``self`` is below (a subset of) ``other`` in the lattice."""
        return frozenset.issubset(self, LabelSet(other))

    def sorted(self) -> tuple[Label, ...]:
        return tuple(sorted(frozenset.__iter__(self)))

    def names(self) -> tuple[str, ...]:
        return tuple(sorted({label.name for label in frozenset.__iter__(self)}))

    def __or__(self, other: Any) -> Any:
        if not isinstance(other, (set, frozenset)):
            return NotImplemented
        return self.join(other)

    __ror__ = __or__

    def __and__(self, other: Any) -> Any:
        if not isinstance(other, (set, frozenset)):
            return NotImplemented
        return self.meet(other)

    __rand__ = __and__

    def __sub__(self, other: Any) -> Any:
        if not isinstance(other, (set, frozenset)):
            return NotImplemented
        return LabelSet(frozenset.difference(self, other))

    def __repr__(self) -> str:
        return "LabelSet([" + ", ".join(repr(label) for label in self.sorted()) + "])"

    def __reduce__(self) -> tuple[Any, ...]:
        return (LabelSet, (self.sorted(),))


EMPTY = LabelSet()
"""The empty label set (the lattice bottom)."""


# --------------------------------------------------------------------- SSA


@dataclass(frozen=True, order=True, slots=True)
class SSAVar:
    """One SSA version of one variable of the function starting at ``func``."""

    func: int
    name: str
    version: int

    def __post_init__(self) -> None:
        check_int(self.func, "SSAVar.func")
        check_text(self.name, "SSAVar.name")
        check_int(self.version, "SSAVar.version", maximum=MAX_VERSION)

    def __str__(self) -> str:
        return f"{self.name}#{self.version}"

    @property
    def is_memory(self) -> bool:
        return self.name == MEMORY_NAME

    @property
    def display(self) -> str:
        """How reports show the variable: synthetic variables without their (always 0) version."""
        if self.version == 0 and self.name.startswith("<") and self.name != MEMORY_NAME:
            return self.name
        return str(self)


def memory_var(func: int, version: int) -> SSAVar:
    """The variable standing for memory version ``version`` of ``func``."""
    return SSAVar(func, MEMORY_NAME, version)


class Kind(str, enum.Enum):
    """How an SSA variable is defined."""

    ASSIGN = "assign"
    PHI = "phi"
    CALL = "call"
    LOAD = "load"
    STORE = "store"
    PARAM = "param"
    CONST = "const"

    @classmethod
    def coerce(cls, value: Any) -> Kind:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            text = value.strip().lower()
            for member in cls:
                if member.value == text:
                    return member
        raise ModelError(f"unknown definition kind {short_repr(value)}")

    def __str__(self) -> str:
        return self.value


_NO_OPERANDS = (Kind.PARAM, Kind.CONST)


@dataclass(frozen=True)
class SSADef:
    """The definition of ``var``.

    * ``ASSIGN``, ``PHI``, ``LOAD``, ``STORE``: the labels of every operand flow in.
    * ``CONST``: no operands; only the variable's own initial labels.
    * ``PARAM``: no operands; ``index`` is the parameter position.  Callers pass
      the labels of the matching argument in.
    * ``CALL``: the result of a call.  ``args`` holds the variables read by each
      argument, by position (derived from ``operands`` when omitted, one operand
      per argument).  ``callee`` is the target function's address when it is
      known.  ``index`` may give the output position.

    ``operands`` and ``args`` accept any iterable and are stored as tuples.
    """

    var: SSAVar
    kind: Kind
    operands: tuple[SSAVar, ...] = ()
    callee: int | None = None
    args: tuple[tuple[SSAVar, ...], ...] = ()
    index: int | None = None
    address: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.var, SSAVar):
            raise ModelError(f"SSADef.var must be an SSAVar, not {type(self.var).__name__}")
        func = self.var.func
        kind = Kind.coerce(self.kind)
        operands = _var_tuple(self.operands, f"operands of {self.var}", func, MAX_OPERANDS)
        args = _arg_groups(self.args, f"arguments of {self.var}", func)
        callee = _check_optional_int(self.callee, "SSADef.callee")
        index = _check_optional_int(self.index, "SSADef.index", maximum=MAX_INDEX)
        address = _check_optional_int(self.address, "SSADef.address")
        if kind in _NO_OPERANDS and operands:
            raise ModelError(f"{kind.value} definition of {self.var} cannot have operands")
        if kind is Kind.PARAM and index is None:
            raise ModelError(f"param definition of {self.var} needs its parameter index")
        if kind is not Kind.CALL:
            if args:
                raise ModelError(f"only call definitions have arguments ({self.var} is {kind.value})")
            if callee is not None:
                raise ModelError(f"only call definitions have a callee ({self.var} is {kind.value})")
            if index is not None and kind is not Kind.PARAM:
                raise ModelError(f"only param and call definitions have an index ({self.var} is {kind.value})")
        elif not args and operands:
            args = tuple((operand,) for operand in operands)
        elif args and not operands:
            seen: dict[SSAVar, None] = {}
            for group in args:
                for item in group:
                    seen.setdefault(item, None)
            operands = tuple(seen)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "operands", operands)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "callee", callee)
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "address", address)


@dataclass(frozen=True)
class CallSite:
    """A call instruction: who calls what, with which arguments.

    ``args[i]`` holds the SSA variables read by argument ``i``; ``outputs`` are
    the variables the call defines and ``memory_out`` the memory version after
    the call (when memory is tracked).  ``callee_name`` is the raw symbol name
    of the target ("" for an indirect call).

    ``writes[i]`` holds the variables that stand for the memory argument ``i``
    points to *after* the call (the buffer a ``recv`` fills).  When ``writes``
    is empty the call site predates that model: rules and summaries then label
    the argument variables themselves.  When it is given it has one entry per
    argument.

    ``kind`` is ``"call"`` for calls; the other :data:`SITE_KINDS` are pseudo
    sites that only sink rules look at.
    """

    func: int
    address: int
    callee: int | None = None
    callee_name: str = ""
    args: tuple[tuple[SSAVar, ...], ...] = ()
    outputs: tuple[SSAVar, ...] = ()
    memory_out: SSAVar | None = None
    writes: tuple[tuple[SSAVar, ...], ...] = ()
    kind: str = "call"

    def __post_init__(self) -> None:
        func = check_int(self.func, "CallSite.func")
        address = check_int(self.address, "CallSite.address")
        callee = _check_optional_int(self.callee, "CallSite.callee")
        name = check_text(self.callee_name, "CallSite.callee_name", allow_empty=True)
        args = _arg_groups(self.args, f"arguments of the call at {address:#x}", func)
        outputs = _var_tuple(self.outputs, f"outputs of the call at {address:#x}", func, MAX_OUTPUTS)
        memory = self.memory_out
        if memory is not None:
            if not isinstance(memory, SSAVar):
                raise ModelError(f"CallSite.memory_out must be an SSAVar, not {type(memory).__name__}")
            if memory.func != func:
                raise ModelError(f"memory_out of the call at {address:#x} belongs to another function")
        writes = _arg_groups(self.writes, f"written memory of the call at {address:#x}", func)
        if writes and len(writes) != len(args):
            raise ModelError(f"the call at {address:#x} has {len(args)} arguments but {len(writes)} written-memory entries")
        if self.kind not in SITE_KINDS:
            raise ModelError(f"unknown call site kind {short_repr(self.kind)}: use one of {', '.join(SITE_KINDS)}")
        if self.kind != "call":
            if outputs or memory is not None or writes or callee is not None:
                raise ModelError(f"{article(self.kind)} site has no callee, outputs or written memory")
            if len(args) > 1:
                raise ModelError(f"{article(self.kind)} site has one argument group")
        object.__setattr__(self, "func", func)
        object.__setattr__(self, "address", address)
        object.__setattr__(self, "callee", callee)
        object.__setattr__(self, "callee_name", name)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "writes", writes)

    @property
    def is_call(self) -> bool:
        return self.kind == "call"

    def arg(self, index: int) -> tuple[SSAVar, ...]:
        """Variables read by argument ``index`` (empty when there is no such argument)."""
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(self.args):
            return self.args[index]
        return ()

    def written(self, index: int) -> tuple[SSAVar, ...]:
        """What a rule writing argument ``index`` labels: the written memory, or (legacy) the argument."""
        if not self.writes:
            return self.arg(index)
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(self.writes):
            return self.writes[index]
        return ()

    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.func,
            self.address,
            SITE_KINDS.index(self.kind),
            -1 if self.callee is None else self.callee,
            self.callee_name,
            self.args,
            self.outputs,
            () if self.memory_out is None else (self.memory_out,),
            self.writes,
        )


@dataclass(frozen=True)
class FunctionInfo:
    """A function whose body is part of the program, and the variables it returns.

    ``param_writes`` maps parameter positions to the variables that stand for
    the memory that parameter points to, as the function leaves it (what a
    callee stores through ``out`` in ``*out = data``).  None means the program
    predates that model: the labels of the parameter variables themselves then
    flow back to the caller's arguments.

    ``varargs`` is the parameter position of the ``<varargs>`` parameter of a
    variadic function: arguments at or beyond it reach that parameter.
    ``memory_writes`` are the memory versions (``<mem>``) the function stores
    to, whose labels reach the caller's memory after the call.
    ``param_contents`` maps parameter positions to the variable that stands
    for the memory the parameter points to when the function is entered: a
    caller's labeled buffer reaches it, while the parameter variable itself
    only gets the labels of the pointer value.
    """

    address: int
    name: str = ""
    returns: tuple[SSAVar, ...] = ()
    param_writes: tuple[tuple[int, tuple[SSAVar, ...]], ...] | None = None
    varargs: int | None = None
    memory_writes: tuple[SSAVar, ...] = ()
    param_contents: tuple[tuple[int, SSAVar], ...] = ()

    def __post_init__(self) -> None:
        address = check_int(self.address, "FunctionInfo.address")
        name = check_text(self.name, "FunctionInfo.name", allow_empty=True)
        returns = _var_tuple(self.returns, f"returns of function {address:#x}", address, MAX_OPERANDS)
        param_writes = None
        if self.param_writes is not None:
            pairs: dict[int, tuple[SSAVar, ...]] = {}
            for item in _iterate(self.param_writes, f"parameter writes of function {address:#x}"):
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ModelError(f"parameter writes of function {address:#x} must be (position, variables) pairs")
                position = check_int(item[0], "parameter write position", maximum=MAX_INDEX)
                if position in pairs:
                    raise ModelError(f"parameter {position} of function {address:#x} has two write lists")
                pairs[position] = _var_tuple(item[1], f"writes of parameter {position}", address, MAX_OPERANDS)
            param_writes = tuple(sorted(pairs.items()))
        varargs = _check_optional_int(self.varargs, "FunctionInfo.varargs", maximum=MAX_INDEX)
        memory_writes = _var_tuple(self.memory_writes, f"memory writes of function {address:#x}", address, MAX_OPERANDS)
        contents: dict[int, SSAVar] = {}
        for item in _iterate(self.param_contents, f"parameter contents of function {address:#x}"):
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[1], SSAVar):
                raise ModelError(f"parameter contents of function {address:#x} must be (position, SSAVar) pairs")
            position = check_int(item[0], "parameter content position", maximum=MAX_INDEX)
            if position in contents or item[1].func != address:
                raise ModelError(f"parameter {position} of function {address:#x} has a bad content variable")
            contents[position] = item[1]
        object.__setattr__(self, "address", address)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "returns", returns)
        object.__setattr__(self, "param_writes", param_writes)
        object.__setattr__(self, "varargs", varargs)
        object.__setattr__(self, "memory_writes", memory_writes)
        object.__setattr__(self, "param_contents", tuple(sorted(contents.items())))


@dataclass(frozen=True, order=True)
class Flow:
    """A user-defined propagation edge inside one function: ``src``'s labels reach ``dst``."""

    src: SSAVar
    dst: SSAVar

    def __post_init__(self) -> None:
        if not isinstance(self.src, SSAVar) or not isinstance(self.dst, SSAVar):
            raise ModelError("a flow connects two SSAVar objects")
        if self.src.func != self.dst.func:
            raise ModelError(f"a flow cannot cross functions ({self.src} -> {self.dst})")


# ------------------------------------------------------------------ program


def index_defs(defs: Any) -> dict[SSAVar, SSADef]:
    """``defs`` (a mapping var -> definition, or an iterable of definitions) as a sorted dict."""
    result: dict[SSAVar, SSADef] = {}
    if isinstance(defs, Mapping):
        for key, value in defs.items():
            if not isinstance(key, SSAVar):
                raise ModelError(f"definition keys must be SSAVar objects, not {type(key).__name__}")
            if not isinstance(value, SSADef):
                raise ModelError(f"definitions must be SSADef objects, not {type(value).__name__}")
            if value.var != key:
                raise ModelError(f"the definition of {value.var} is stored under {key}")
            result[key] = value
    else:
        for value in _iterate(defs, "definitions"):
            if not isinstance(value, SSADef):
                raise ModelError(f"definitions must be SSADef objects, not {type(value).__name__}")
            if value.var in result:
                raise ModelError(f"{value.var} of function {value.var.func:#x} is defined twice")
            result[value.var] = value
    return {key: result[key] for key in sorted(result)}


def index_functions(functions: Any) -> dict[int, FunctionInfo]:
    """``functions`` (a mapping address -> info, or an iterable of infos) as a sorted dict."""
    result: dict[int, FunctionInfo] = {}
    if isinstance(functions, Mapping):
        for key, value in functions.items():
            if not isinstance(value, FunctionInfo):
                raise ModelError(f"functions must be FunctionInfo objects, not {type(value).__name__}")
            if key != value.address or isinstance(key, bool):
                raise ModelError(f"the function at {value.address:#x} is stored under {short_repr(key)}")
            result[value.address] = value
    else:
        for value in _iterate(functions, "functions"):
            if not isinstance(value, FunctionInfo):
                raise ModelError(f"functions must be FunctionInfo objects, not {type(value).__name__}")
            if value.address in result:
                raise ModelError(f"function {value.address:#x} is listed twice")
            result[value.address] = value
    return {key: result[key] for key in sorted(result)}


def _index_call_sites(call_sites: Any) -> tuple[CallSite, ...]:
    unique: dict[CallSite, None] = {}
    for site in _iterate(call_sites, "call sites"):
        if not isinstance(site, CallSite):
            raise ModelError(f"call sites must be CallSite objects, not {type(site).__name__}")
        unique.setdefault(site, None)
    return tuple(sorted(unique, key=CallSite.sort_key))


@dataclass(frozen=True, eq=False)
class Program:
    """Definitions, analysed functions and call sites of one binary.

    ``defs`` and ``functions`` are exposed as read-only mappings sorted by key;
    ``call_sites`` is sorted and free of duplicates.  ``contents`` lists the
    variables that stand for pointed-to memory as seen by an argument (they
    appear in ``CallSite.args`` next to the pointer values), so the engine can
    pass a callee the pointer value and the buffer contents separately.
    """

    defs: Mapping[SSAVar, SSADef] = field(default_factory=dict)
    functions: Mapping[int, FunctionInfo] = field(default_factory=dict)
    call_sites: tuple[CallSite, ...] = ()
    contents: frozenset[SSAVar] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "defs", types.MappingProxyType(index_defs(self.defs)))
        object.__setattr__(self, "functions", types.MappingProxyType(index_functions(self.functions)))
        object.__setattr__(self, "call_sites", _index_call_sites(self.call_sites))
        contents = set()
        for item in _iterate(self.contents, "program contents"):
            if not isinstance(item, SSAVar):
                raise ModelError(f"program contents must be SSAVar objects, not {type(item).__name__}")
            contents.add(item)
        object.__setattr__(self, "contents", frozenset(contents))

    def defs_at(self, address: int) -> tuple[SSADef, ...]:
        """Definitions made by the instruction(s) at ``address``."""
        return tuple(d for d in self.defs.values() if d.address == address)
