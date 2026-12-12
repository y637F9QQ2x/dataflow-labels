"""Labels, sources, propagators, sanitizers and sinks, the rules file format, and seeding.

A :class:`RuleSet` says which labels exist, where they come from (sources),
how they cross calls to code that is not analysed (propagators), where they
are removed (sanitizers) and where they must not arrive (sinks).
:func:`seed` applies the sources, propagators and sanitizers to a
:class:`~.models.Program`, producing the initial labels, the extra flow edges
and the label filters the engine needs.

Rules files are JSON (see ``README.md``); :func:`parse_rules` reads them
strictly and :func:`dump_rules` writes the canonical form, so
``parse_rules(dump_rules(r)) == r``.
"""

from __future__ import annotations

import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .errors import DataflowError, ModelError, ParseError
from .jsonutil import (
    child,
    dump_json,
    expect_address,
    expect_bool,
    expect_int,
    expect_list,
    expect_object,
    expect_str,
    format_address,
    load_json,
)
from .models import (
    MAX_INDEX,
    Flow,
    Kind,
    Label,
    LabelSet,
    Program,
    SSAVar,
    article,
    check_int,
    check_label_name,
    check_text,
    short_repr,
)
from .patterns import MAX_PATTERN_LENGTH, NamePattern, name_candidates
from .sinks import (
    MAX_RULE_INDICES,
    SEVERITIES,
    SINK_KINDS,
    SinkRule,
    check_indices,
    check_open_from,
    compile_rule_pattern,
    format_positions,
    positions_from_json,
    selects_position,
)

__all__ = [
    "DEFAULT_RULES_TEXT",
    "MANUAL_TARGETS",
    "MAX_MANUAL_BYTES",
    "MAX_RULES_BYTES",
    "SOURCE_TARGETS",
    "ManualSink",
    "ManualSource",
    "Origin",
    "PropagatorRule",
    "RuleSet",
    "SanitizerRule",
    "Seeds",
    "SourceRule",
    "default_rules",
    "dump_manual_sinks",
    "dump_manual_sources",
    "dump_rules",
    "parse_manual_sinks",
    "parse_manual_sources",
    "parse_rules",
    "rules_from_dict",
    "rules_to_dict",
    "seed",
]

RULES_FORMAT = "dataflow-labels-rules"
MANUAL_FORMAT = "dataflow-labels-manual-sources"
MANUAL_SINKS_FORMAT = "dataflow-labels-manual-sinks"
FORMAT_VERSION = 1
MAX_RULES_BYTES = 1 << 20
MAX_MANUAL_BYTES = 4 << 20
MAX_LABELS_PER_RULESET = 256
MAX_RULES_PER_SECTION = 4096
MAX_MANUAL_SOURCES = 65536
MAX_COMMENT_LENGTH = 4096
DEFAULT_MAX_FLOWS = 1_000_000
MAX_ORIGIN_TEXT = 200

SOURCE_TARGETS = ("return", "args", "params")
"""``return``: the values a matching call returns.  ``args``: the memory the
listed arguments of a matching call point to, after the call (the buffers it
fills) and, when memory is tracked, the memory after the call.  ``params``:
the listed parameters of matching functions."""

MANUAL_TARGETS = ("defs", "arg", "param")
"""``defs``: every variable defined at the address (results of a call, the
memory a call writes, an assigned variable).  ``arg``: the memory argument
``index`` of the call at the address points to, after the call.  ``param``:
parameter ``index`` (or every parameter) of the function starting at the
address."""

def _typed_tuple(values: Any, kind: type, what: str, limit: int) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise ModelError(f"{what} must be a list, not {type(values).__name__}")
    items = []
    for item in values:
        if not isinstance(item, kind):
            raise ModelError(f"{what} must contain {kind.__name__} objects, not {type(item).__name__}")
        items.append(item)
        if len(items) > limit:
            raise ModelError(f"more than {limit} {what}")
    return tuple(items)


def _positions(count: int, fixed: tuple[int, ...], open_from: int | None) -> list[int]:
    """The positions out of ``range(count)`` a selection names (without the "empty means all" rule)."""
    result = [position for position in fixed if position < count]
    if open_from is not None:
        result.extend(position for position in range(open_from, count) if position not in fixed)
    return sorted(set(result))


# -------------------------------------------------------------------- rules


@dataclass(frozen=True)
class SourceRule:
    """Calls to (or parameters of) functions matching the pattern get ``label``.

    ``indices`` (and every position from ``indices_from`` on) lists argument
    or parameter positions for the ``args`` and ``params`` targets (empty:
    every position).
    """

    func_name_pattern: str
    label: str
    target: str = "return"
    indices: tuple[int, ...] = ()
    indices_from: int | None = None
    _pattern: NamePattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pattern = compile_rule_pattern(self.func_name_pattern, "source function pattern")
        label = check_label_name(self.label, "source label")
        target = self.target.strip().lower() if isinstance(self.target, str) else self.target
        if target not in SOURCE_TARGETS:
            raise ModelError(f"unknown source target {short_repr(self.target)}: use one of {', '.join(SOURCE_TARGETS)}")
        indices = check_indices(self.indices, "source indices")
        indices_from = check_open_from(self.indices_from, "source indices_from")
        if target == "return" and (indices or indices_from is not None):
            raise ModelError("a 'return' source takes no indices")
        object.__setattr__(self, "func_name_pattern", pattern.text)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "indices_from", indices_from)
        object.__setattr__(self, "_pattern", pattern)

    @property
    def pattern(self) -> NamePattern:
        return self._pattern

    def matches(self, name: str) -> bool:
        return self._pattern.matches(name)

    def selects(self, position: int) -> bool:
        return selects_position(position, self.indices, self.indices_from)


@dataclass(frozen=True)
class PropagatorRule:
    """Labels of the ``from_args`` of a matching call reach its ``to_args`` and/or result.

    Use propagators for library functions that are not analysed, such as
    ``strcpy`` (argument 1 to the memory argument 0 points to, and the
    result).  ``from_args`` empty means every argument; ``*_from`` adds every
    position from that one on.  With ``replace`` the call's results get only
    what the rules give them, not the default for calls to unanalysed code.
    """

    func_name_pattern: str
    from_args: tuple[int, ...] = ()
    to_args: tuple[int, ...] = ()
    to_return: bool = False
    from_args_from: int | None = None
    to_args_from: int | None = None
    replace: bool = False
    _pattern: NamePattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pattern = compile_rule_pattern(self.func_name_pattern, "propagator function pattern")
        from_args = check_indices(self.from_args, "propagator from_args")
        to_args = check_indices(self.to_args, "propagator to_args")
        from_args_from = check_open_from(self.from_args_from, "propagator from_args_from")
        to_args_from = check_open_from(self.to_args_from, "propagator to_args_from")
        if not isinstance(self.to_return, bool):
            raise ModelError(f"propagator to_return must be true or false, not {short_repr(self.to_return)}")
        if not isinstance(self.replace, bool):
            raise ModelError(f"propagator replace must be true or false, not {short_repr(self.replace)}")
        if not to_args and to_args_from is None and not self.to_return:
            raise ModelError("a propagator needs a destination: to_args and/or to_return")
        object.__setattr__(self, "func_name_pattern", pattern.text)
        object.__setattr__(self, "from_args", from_args)
        object.__setattr__(self, "to_args", to_args)
        object.__setattr__(self, "from_args_from", from_args_from)
        object.__setattr__(self, "to_args_from", to_args_from)
        object.__setattr__(self, "_pattern", pattern)

    @property
    def pattern(self) -> NamePattern:
        return self._pattern

    def matches(self, name: str) -> bool:
        return self._pattern.matches(name)

    def selects_from(self, position: int) -> bool:
        return selects_position(position, self.from_args, self.from_args_from)

    def destinations(self, count: int) -> list[int]:
        """The argument positions (out of ``count``) this propagator writes."""
        return _positions(count, self.to_args, self.to_args_from)


@dataclass(frozen=True)
class SanitizerRule:
    """Calls to matching functions remove ``labels`` (empty: every label).

    With ``to_return`` (default: when no ``args`` are named) the call's
    results never carry them; ``args`` (and
    every position from ``args_from`` on) lists the arguments whose memory,
    as the call leaves it, never carries them.  A sanitizer wins over sources,
    propagators and summaries at the same call.
    """

    func_name_pattern: str
    labels: tuple[str, ...] = ()
    to_return: bool | None = None
    args: tuple[int, ...] = ()
    args_from: int | None = None
    _pattern: NamePattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pattern = compile_rule_pattern(self.func_name_pattern, "sanitizer function pattern")
        if isinstance(self.labels, (str, bytes, bytearray)) or not isinstance(self.labels, Iterable):
            raise ModelError(f"sanitizer labels must be a list of label names, not {type(self.labels).__name__}")
        labels = sorted({check_label_name(item, "sanitizer label") for item in self.labels})
        if len(labels) > MAX_LABELS_PER_RULESET:
            raise ModelError(f"a sanitizer lists more than {MAX_LABELS_PER_RULESET} labels")
        args = check_indices(self.args, "sanitizer args")
        args_from = check_open_from(self.args_from, "sanitizer args_from")
        to_return = self.to_return
        if to_return is None:  # default: clean the result unless only arguments are named
            to_return = not args and args_from is None
        if not isinstance(to_return, bool):
            raise ModelError(f"sanitizer return must be true or false, not {short_repr(self.to_return)}")
        if not to_return and not args and args_from is None:
            raise ModelError("a sanitizer needs something to clean: return and/or args")
        object.__setattr__(self, "func_name_pattern", pattern.text)
        object.__setattr__(self, "labels", tuple(labels))
        object.__setattr__(self, "to_return", to_return)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "args_from", args_from)
        object.__setattr__(self, "_pattern", pattern)

    @property
    def pattern(self) -> NamePattern:
        return self._pattern

    def matches(self, name: str) -> bool:
        return self._pattern.matches(name)

    def cleaned(self, count: int) -> list[int]:
        """The argument positions (out of ``count``) whose memory this sanitizer cleans."""
        return _positions(count, self.args, self.args_from)


@dataclass(frozen=True)
class ManualSource:
    """A label the user attached at ``address`` (see :data:`MANUAL_TARGETS` for ``target``)."""

    address: int
    label: str
    target: str = "defs"
    index: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "address", check_int(self.address, "manual source address"))
        object.__setattr__(self, "label", check_label_name(self.label, "manual source label"))
        if self.target not in MANUAL_TARGETS:
            raise ModelError(f"unknown manual source target {short_repr(self.target)}: use one of {', '.join(MANUAL_TARGETS)}")
        if self.index is not None:
            object.__setattr__(self, "index", check_int(self.index, "manual source index", maximum=MAX_INDEX))
        if self.target == "defs" and self.index is not None:
            raise ModelError("a 'defs' manual source takes no index")
        if self.target == "arg" and self.index is None:
            raise ModelError("an 'arg' manual source needs the argument index")

    def sort_key(self) -> tuple[Any, ...]:
        return (self.address, self.label, MANUAL_TARGETS.index(self.target), -1 if self.index is None else self.index)

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, ManualSource):
            return NotImplemented
        return self.sort_key() < other.sort_key()

    def describe(self) -> str:
        """What the source labels, in words."""
        if self.target == "arg":
            return f"the memory argument {self.index} of the call at {self.address:#x} points to"
        if self.target == "param":
            which = "every parameter" if self.index is None else f"parameter {self.index}"
            return f"{which} of the function at {self.address:#x}"
        return f"the variables defined at {self.address:#x}"


@dataclass(frozen=True)
class ManualSink:
    """A sink the user marked at a call: the calls at ``address`` are checked like a sink rule."""

    address: int
    params: tuple[int, ...] = ()
    severity: str = "high"
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "address", check_int(self.address, "manual sink address"))
        object.__setattr__(self, "params", check_indices(self.params, "manual sink params"))
        severity = self.severity.strip().lower() if isinstance(self.severity, str) else self.severity
        if severity not in SEVERITIES:
            raise ModelError(f"unknown severity {short_repr(self.severity)}: use one of {', '.join(SEVERITIES)}")
        object.__setattr__(self, "severity", severity)
        object.__setattr__(self, "name", check_text(self.name, "manual sink name", max_length=128, allow_empty=True).strip())

    def sort_key(self) -> tuple[Any, ...]:
        return (self.address, self.params, SEVERITIES.index(self.severity), self.name)

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, ManualSink):
            return NotImplemented
        return self.sort_key() < other.sort_key()

    def rule(self) -> SinkRule:
        """The sink rule this manual sink stands for."""
        return SinkRule("*", self.params, self.severity, (), self.name or "manual sink", address=self.address)


@dataclass(frozen=True)
class RuleSet:
    """A consistent set of labels and rules (every rule only names defined labels)."""

    labels: tuple[Label, ...] = ()
    sources: tuple[SourceRule, ...] = ()
    propagators: tuple[PropagatorRule, ...] = ()
    sinks: tuple[SinkRule, ...] = ()
    sanitizers: tuple[SanitizerRule, ...] = ()

    def __post_init__(self) -> None:
        labels = _typed_tuple(self.labels, Label, "labels", MAX_LABELS_PER_RULESET)
        names: set[str] = set()
        for label in labels:
            if label.name in names:
                raise ModelError(f"label {label.name!r} is defined twice")
            names.add(label.name)
        sources = _typed_tuple(self.sources, SourceRule, "sources", MAX_RULES_PER_SECTION)
        for rule in sources:
            if rule.label not in names:
                raise ModelError(f"source {rule.func_name_pattern[:60]!r} uses undefined label {rule.label!r}")
        propagators = _typed_tuple(self.propagators, PropagatorRule, "propagators", MAX_RULES_PER_SECTION)
        sinks = _typed_tuple(self.sinks, SinkRule, "sinks", MAX_RULES_PER_SECTION)
        for rule in sinks:
            for name in rule.labels:
                if name not in names:
                    raise ModelError(f"sink {rule.display_name[:60]!r} uses undefined label {name!r}")
        sanitizers = _typed_tuple(self.sanitizers, SanitizerRule, "sanitizers", MAX_RULES_PER_SECTION)
        for rule in sanitizers:
            for name in rule.labels:
                if name not in names:
                    raise ModelError(f"sanitizer {rule.func_name_pattern[:60]!r} uses undefined label {name!r}")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "propagators", propagators)
        object.__setattr__(self, "sinks", sinks)
        object.__setattr__(self, "sanitizers", sanitizers)

    def label(self, name: str) -> Label | None:
        for label in self.labels:
            if label.name == name:
                return label
        return None

    @property
    def label_names(self) -> tuple[str, ...]:
        return tuple(label.name for label in self.labels)

    @property
    def sink_kinds(self) -> frozenset[str]:
        """The sink kinds the rules check (the extractor records pseudo sites only for these)."""
        return frozenset(rule.kind for rule in self.sinks)

    def priority(self, label: Label) -> int:
        """Position of ``label`` in the rule set (earlier labels win when colors compete)."""
        for position, candidate in enumerate(self.labels):
            if candidate == label:
                return position
        return len(self.labels)

    def writer(self, manual_sources: Iterable[ManualSource] = ()) -> Any:
        """A ``writes(name, address, position, count)`` predicate: may a call write the memory of that argument?

        True where a rule or manual source can label (or clean) the memory
        an argument points to after the call: ``args`` sources, propagator
        destinations, sanitizer arguments, and manual ``arg``/``defs``
        sources at that address.  The extractor models a call's writes only
        where this says so (calls to analysed functions always write).
        """
        return self._writer(manual_sources, deep=False)

    def deep_writer(self, manual_sources: Iterable[ManualSource] = ()) -> Any:
        """Like :meth:`writer`, for the arguments whose *reachable* memory a call fills.

        True where an ``args`` source or a manual ``arg``/``defs`` source
        labels what the argument points to: such a call (``WSARecv`` with an
        array of ``WSABUF``) fills the buffers whose pointers are stored in
        the argument's memory too.  Propagators and sanitizers copy into or
        clean only the memory the argument points to.
        """
        return self._writer(manual_sources, deep=True)

    def _writer(self, manual_sources: Iterable[ManualSource], *, deep: bool) -> Any:
        manual = _typed_tuple(manual_sources, ManualSource, "manual sources", MAX_MANUAL_SOURCES)
        manual_args = {(source.address, source.index) for source in manual if source.target == "arg"}
        manual_defs = {source.address for source in manual if source.target == "defs"}
        arg_sources = [rule for rule in self.sources if rule.target == "args"]
        propagators = () if deep else self.propagators
        sanitizers = () if deep else self.sanitizers
        cache: dict[tuple[str, int], frozenset[int]] = {}

        def writes(name: str, address: int, position: int, count: int) -> bool:
            if address in manual_defs or (address, position) in manual_args:
                return True
            key = (name, count)
            positions = cache.get(key)
            if positions is None:
                candidates = name_candidates(name)
                found: set[int] = set()
                if candidates:
                    for rule in arg_sources:
                        if rule.pattern.matches_any(candidates):
                            found.update(p for p in range(count) if rule.selects(p))
                    for propagator in propagators:
                        if propagator.pattern.matches_any(candidates):
                            found.update(propagator.destinations(count))
                    for sanitizer in sanitizers:
                        if sanitizer.pattern.matches_any(candidates):
                            found.update(sanitizer.cleaned(count))
                positions = cache[key] = frozenset(found)
            return position in positions

        return writes

    def mentions(self, name: str) -> bool:
        """A source or sink rule matches the function name ``name`` (used to rank functions)."""
        candidates = name_candidates(name)
        if not candidates:
            return False
        if any(rule.pattern.matches_any(candidates) for rule in self.sources):
            return True
        return any(rule.kind == "call" and rule.pattern.matches_any(candidates) for rule in self.sinks)


# ------------------------------------------------------------------ parsing


def _build(factory: Any, path: str, *args: Any, **kwargs: Any) -> Any:
    try:
        return factory(*args, **kwargs)
    except DataflowError as exc:
        raise ParseError(str(exc), path) from None


def _indices(value: Any, path: str) -> tuple[tuple[int, ...], int | None]:
    """Positions: integers, plus at most one ``"N.."`` (N and every later position)."""
    return positions_from_json(value, path)


def _comment(obj: dict[str, Any], path: str) -> None:
    if "comment" in obj:
        expect_str(obj["comment"], child(path, "comment"), max_length=MAX_COMMENT_LENGTH, allow_empty=True, multiline=True)


def _label_names(value: Any, path: str) -> tuple[str, ...]:
    items = expect_list(value, path, max_items=MAX_LABELS_PER_RULESET)
    return tuple(expect_str(item, child(path, i), max_length=64) for i, item in enumerate(items))


def _label_from(value: Any, path: str) -> Label:
    obj = expect_object(value, path, required=("name",), optional=("color", "comment"))
    _comment(obj, path)
    name = expect_str(obj["name"], child(path, "name"), max_length=64)
    color = expect_str(obj.get("color", "red"), child(path, "color"), max_length=16)
    return _build(Label, path, name, color)


def _source_from(value: Any, path: str) -> SourceRule:
    obj = expect_object(value, path, required=("function", "label"), optional=("target", "indices", "comment"))
    _comment(obj, path)
    function = expect_str(obj["function"], child(path, "function"), max_length=MAX_PATTERN_LENGTH)
    label = expect_str(obj["label"], child(path, "label"), max_length=64)
    target = expect_str(obj.get("target", "return"), child(path, "target"), max_length=16)
    indices, indices_from = _indices(obj.get("indices", []), child(path, "indices"))
    return _build(SourceRule, path, function, label, target, indices, indices_from)


def _propagator_from(value: Any, path: str) -> PropagatorRule:
    obj = expect_object(value, path, required=("function",), optional=("from", "to", "return", "replace", "comment"))
    _comment(obj, path)
    function = expect_str(obj["function"], child(path, "function"), max_length=MAX_PATTERN_LENGTH)
    from_args, from_args_from = _indices(obj.get("from", []), child(path, "from"))
    to_args, to_args_from = _indices(obj.get("to", []), child(path, "to"))
    to_return = expect_bool(obj.get("return", False), child(path, "return"))
    replace = expect_bool(obj.get("replace", False), child(path, "replace"))
    return _build(PropagatorRule, path, function, from_args, to_args, to_return, from_args_from, to_args_from, replace)


def _sanitizer_from(value: Any, path: str) -> SanitizerRule:
    obj = expect_object(value, path, required=("function",), optional=("labels", "return", "args", "comment"))
    _comment(obj, path)
    function = expect_str(obj["function"], child(path, "function"), max_length=MAX_PATTERN_LENGTH)
    labels = _label_names(obj.get("labels", []), child(path, "labels"))
    args, args_from = _indices(obj.get("args", []), child(path, "args"))
    default_return = not args and args_from is None
    to_return = expect_bool(obj.get("return", default_return), child(path, "return"))
    return _build(SanitizerRule, path, function, labels, to_return, args, args_from)


def _sink_from(value: Any, path: str) -> SinkRule:
    obj = expect_object(value, path, optional=("function", "kind", "params", "severity", "labels", "name", "comment"))
    _comment(obj, path)
    kind = expect_str(obj.get("kind", "call"), child(path, "kind"), max_length=32)
    if kind not in SINK_KINDS:
        raise ParseError(f"unknown sink kind {kind!r}: use one of {', '.join(SINK_KINDS)}", child(path, "kind"))
    if kind == "call" and "function" not in obj:
        raise ParseError("missing key 'function'", path)
    if kind != "call" and "function" in obj:
        raise ParseError(f"{article(kind)} sink has no 'function'", path)
    function = expect_str(obj.get("function", "*"), child(path, "function"), max_length=MAX_PATTERN_LENGTH)
    params, params_from = _indices(obj.get("params", []), child(path, "params"))
    severity = expect_str(obj.get("severity", "medium"), child(path, "severity"), max_length=16)
    labels = _label_names(obj.get("labels", []), child(path, "labels"))
    name = expect_str(obj.get("name", ""), child(path, "name"), max_length=128, allow_empty=True)
    return _build(SinkRule, path, function, params, severity, labels, name, kind, params_from)


def rules_from_dict(document: Any, path: str = "$") -> RuleSet:
    """A :class:`RuleSet` from an already-parsed rules document."""
    obj = expect_object(
        document,
        path,
        required=("version",),
        optional=("format", "comment", "labels", "sources", "propagators", "sanitizers", "sinks"),
    )
    if "format" in obj and obj["format"] != RULES_FORMAT:
        raise ParseError(f"expected format {RULES_FORMAT!r}", child(path, "format"))
    expect_int(obj["version"], child(path, "version"), minimum=FORMAT_VERSION, maximum=FORMAT_VERSION)
    _comment(obj, path)
    sections = {}
    for key, reader, limit in (
        ("labels", _label_from, MAX_LABELS_PER_RULESET),
        ("sources", _source_from, MAX_RULES_PER_SECTION),
        ("propagators", _propagator_from, MAX_RULES_PER_SECTION),
        ("sinks", _sink_from, MAX_RULES_PER_SECTION),
        ("sanitizers", _sanitizer_from, MAX_RULES_PER_SECTION),
    ):
        section_path = child(path, key)
        items = expect_list(obj.get(key, []), section_path, max_items=limit)
        sections[key] = tuple(reader(item, child(section_path, i)) for i, item in enumerate(items))
    return _build(RuleSet, path, **sections)


def parse_rules(data: Any) -> RuleSet:
    """Parse a rules document (``str`` or UTF-8 bytes)."""
    return rules_from_dict(load_json(data, max_bytes=MAX_RULES_BYTES, what="rules"))


def _sink_to_dict(rule: SinkRule) -> dict[str, Any]:
    result: dict[str, Any] = {
        "params": format_positions(rule.param_indices, rule.params_from),
        "severity": rule.severity,
        "labels": list(rule.labels),
        "name": rule.name,
    }
    if rule.kind == "call":
        result["function"] = rule.func_name_pattern
    else:
        result["kind"] = rule.kind
    return result


def rules_to_dict(rules: RuleSet) -> dict[str, Any]:
    if not isinstance(rules, RuleSet):
        raise ModelError(f"expected a RuleSet, not {type(rules).__name__}")
    propagators = []
    for r in rules.propagators:
        item: dict[str, Any] = {
            "function": r.func_name_pattern,
            "from": format_positions(r.from_args, r.from_args_from),
            "to": format_positions(r.to_args, r.to_args_from),
            "return": r.to_return,
        }
        if r.replace:
            item["replace"] = True
        propagators.append(item)
    for rule in rules.sinks:
        if rule.address is not None:
            raise ModelError("manual sinks are not part of a rules file")
    return {
        "format": RULES_FORMAT,
        "version": FORMAT_VERSION,
        "labels": [{"name": label.name, "color": label.color} for label in rules.labels],
        "sources": [
            {
                "function": r.func_name_pattern,
                "label": r.label,
                "target": r.target,
                "indices": format_positions(r.indices, r.indices_from),
            }
            for r in rules.sources
        ],
        "propagators": propagators,
        "sanitizers": [
            {
                "function": r.func_name_pattern,
                "labels": list(r.labels),
                "return": r.to_return,
                "args": format_positions(r.args, r.args_from),
            }
            for r in rules.sanitizers
        ],
        "sinks": [_sink_to_dict(rule) for rule in rules.sinks],
    }


def dump_rules(rules: RuleSet) -> str:
    """Canonical JSON text of ``rules``."""
    return dump_json(rules_to_dict(rules))


def parse_manual_sources(data: Any) -> tuple[ManualSource, ...]:
    """Parse the manual-sources document stored in a view; sorted and duplicate-free."""
    document = load_json(data, max_bytes=MAX_MANUAL_BYTES, what="manual sources")
    obj = expect_object(document, "$", required=("format", "version", "sources"))
    if obj["format"] != MANUAL_FORMAT:
        raise ParseError(f"expected format {MANUAL_FORMAT!r}", "$.format")
    expect_int(obj["version"], "$.version", minimum=FORMAT_VERSION, maximum=FORMAT_VERSION)
    items = expect_list(obj["sources"], "$.sources", max_items=MAX_MANUAL_SOURCES)
    result: set[ManualSource] = set()
    for i, item in enumerate(items):
        path = child("$.sources", i)
        entry = expect_object(item, path, required=("address", "label"), optional=("target", "index"))
        address = expect_address(entry["address"], child(path, "address"))
        label = expect_str(entry["label"], child(path, "label"), max_length=64)
        target = expect_str(entry.get("target", "defs"), child(path, "target"), max_length=16)
        index = entry.get("index")
        if index is not None:
            index = expect_int(index, child(path, "index"), minimum=0, maximum=MAX_INDEX)
        result.add(_build(ManualSource, path, address, label, target, index))
    return tuple(sorted(result))


def dump_manual_sources(sources: Iterable[ManualSource]) -> str:
    items = sorted(set(_typed_tuple(sources, ManualSource, "manual sources", MAX_MANUAL_SOURCES)))
    entries = []
    for s in items:
        entry: dict[str, Any] = {"address": format_address(s.address), "label": s.label}
        if s.target != "defs":
            entry["target"] = s.target
        if s.index is not None:
            entry["index"] = s.index
        entries.append(entry)
    return dump_json({"format": MANUAL_FORMAT, "version": FORMAT_VERSION, "sources": entries})


def parse_manual_sinks(data: Any) -> tuple[ManualSink, ...]:
    """Parse the manual-sinks document stored in a view; sorted and duplicate-free."""
    document = load_json(data, max_bytes=MAX_MANUAL_BYTES, what="manual sinks")
    obj = expect_object(document, "$", required=("format", "version", "sinks"))
    if obj["format"] != MANUAL_SINKS_FORMAT:
        raise ParseError(f"expected format {MANUAL_SINKS_FORMAT!r}", "$.format")
    expect_int(obj["version"], "$.version", minimum=FORMAT_VERSION, maximum=FORMAT_VERSION)
    items = expect_list(obj["sinks"], "$.sinks", max_items=MAX_MANUAL_SOURCES)
    result: set[ManualSink] = set()
    for i, item in enumerate(items):
        path = child("$.sinks", i)
        entry = expect_object(item, path, required=("address", "params", "severity", "name"))
        address = expect_address(entry["address"], child(path, "address"))
        params_path = child(path, "params")
        params = tuple(
            expect_int(value, child(params_path, j), minimum=0, maximum=MAX_INDEX)
            for j, value in enumerate(expect_list(entry["params"], params_path, max_items=MAX_RULE_INDICES))
        )
        severity = expect_str(entry["severity"], child(path, "severity"), max_length=16)
        name = expect_str(entry["name"], child(path, "name"), max_length=128, allow_empty=True)
        result.add(_build(ManualSink, path, address, params, severity, name))
    return tuple(sorted(result))


def dump_manual_sinks(sinks: Iterable[ManualSink]) -> str:
    items = sorted(set(_typed_tuple(sinks, ManualSink, "manual sinks", MAX_MANUAL_SOURCES)))
    return dump_json(
        {
            "format": MANUAL_SINKS_FORMAT,
            "version": FORMAT_VERSION,
            "sinks": [
                {"address": format_address(s.address), "params": list(s.params), "severity": s.severity, "name": s.name}
                for s in items
            ],
        }
    )


# ------------------------------------------------------------------ seeding


@dataclass(frozen=True)
class Origin:
    """Where a seeded label comes from: a source rule at a call, a manual source, a parameter rule."""

    text: str
    func: int
    address: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", check_text(self.text, "origin text", max_length=MAX_ORIGIN_TEXT))
        object.__setattr__(self, "func", check_int(self.func, "origin function"))
        if self.address is not None:
            object.__setattr__(self, "address", check_int(self.address, "origin address"))


@dataclass(frozen=True, eq=False)
class Seeds:
    """What :func:`seed` derived: initial labels, flow edges, filters and diagnostics.

    ``origins[var]`` lists ``(label name, Origin)`` for every seeded label of
    ``var``; ``filters`` maps variables to the labels sanitizers remove there,
    ``opaque`` lists call outputs that ignore the unknown-call default.
    ``unmatched_manual`` lists the manual sources that labeled nothing.
    """

    initial_labels: Mapping[SSAVar, LabelSet]
    flows: tuple[Flow, ...] = ()
    unknown_manual_labels: tuple[str, ...] = ()
    unmatched_manual_addresses: tuple[int, ...] = ()
    flows_truncated: bool = False
    filters: Mapping[SSAVar, LabelSet] = field(default_factory=dict)
    opaque: frozenset[SSAVar] = frozenset()
    origins: Mapping[SSAVar, tuple[tuple[str, Origin], ...]] = field(default_factory=dict)
    unmatched_manual: tuple[ManualSource, ...] = ()


def _unique(items: Iterable[SSAVar]) -> list[SSAVar]:
    return list(dict.fromkeys(items))


def _positions_text(fixed: tuple[int, ...], open_from: int | None, *, limit: int = 8) -> str:
    """``1, 2, 5..`` for an origin text; more than ``limit`` fixed positions are summarized (``... 56 more``).

    The result is at most about 63 characters, so origin texts built from it
    stay within :data:`MAX_ORIGIN_TEXT`.
    """
    parts = [str(position) for position in fixed[:limit]]
    if len(fixed) > limit:
        parts.append(f"{len(fixed) - limit} more")
    if open_from is not None:
        parts.append(f"{open_from}..")
    return ", ".join(parts) if parts else "every argument"


def seed(
    program: Program,
    rules: RuleSet,
    manual_sources: Iterable[ManualSource] = (),
    *,
    max_flows: int = DEFAULT_MAX_FLOWS,
    unknown_writes: bool = False,
) -> Seeds:
    """Apply the sources, propagators and sanitizers of ``rules`` (and manual sources) to ``program``.

    With ``unknown_writes``, a call to code that is not analysed and that no
    propagator or ``args`` source describes passes the labels of all its
    arguments to the memory it writes (``CallSite.writes``: the extractor
    decides which arguments a call may write through).
    """
    if not isinstance(program, Program):
        raise ModelError(f"expected a Program, not {type(program).__name__}")
    if not isinstance(rules, RuleSet):
        raise ModelError(f"expected a RuleSet, not {type(rules).__name__}")
    if not isinstance(unknown_writes, bool):
        raise ModelError(f"unknown_writes must be true or false, not {short_repr(unknown_writes)}")
    manual = _typed_tuple(manual_sources, ManualSource, "manual sources", MAX_MANUAL_SOURCES)
    max_flows = check_int(max_flows, "max_flows", maximum=100_000_000)
    by_name = {label.name: label for label in rules.labels}
    initial: dict[SSAVar, set[Label]] = {}
    origins: dict[SSAVar, dict[str, Origin]] = {}

    def add(var: SSAVar, label: Label, origin: Origin) -> None:
        bucket = initial.get(var)
        if bucket is None:
            bucket = initial[var] = set()
        bucket.add(label)
        origins.setdefault(var, {}).setdefault(label.name, origin)

    params: dict[int, dict[int, list[SSAVar]]] = {}
    by_address: dict[int, list[SSAVar]] = {}
    for definition in program.defs.values():
        if definition.kind is Kind.PARAM:
            params.setdefault(definition.var.func, {}).setdefault(definition.index, []).append(definition.var)
        if definition.address is not None:
            by_address.setdefault(definition.address, []).append(definition.var)

    for func, info in program.functions.items():
        for position, var in info.param_contents:
            # A parameter source labels the parameter and the memory it points to on entry.
            params.setdefault(func, {}).setdefault(position, []).append(var)

    param_rules = [rule for rule in rules.sources if rule.target == "params"]
    if param_rules:
        for func, info in program.functions.items():
            positions = params.get(func)
            if not positions or not info.name:
                continue
            candidates = name_candidates(info.name)
            for rule in param_rules:
                if not rule.pattern.matches_any(candidates):
                    continue
                for position in sorted(positions):
                    if rule.selects(position):
                        origin = Origin(f"parameter {position} of {info.name[:80]} (source rule {rule.func_name_pattern[:60]})", func, func)
                        for var in positions[position]:
                            add(var, by_name[rule.label], origin)

    call_rules = [rule for rule in rules.sources if rule.target != "params"]
    flows: set[Flow] = set()
    filters: dict[SSAVar, set[Label]] = {}
    opaque: set[SSAVar] = set()
    truncated = False
    cache: dict[str, tuple[list[SourceRule], list[PropagatorRule], list[SanitizerRule]]] = {}
    all_labels = tuple(rules.labels)
    sites_at: dict[int, list[Any]] = {}
    for site in program.call_sites:
        if site.is_call:
            sites_at.setdefault(site.address, []).append(site)
    def add_flows(sources: Iterable[SSAVar], targets: Iterable[SSAVar]) -> None:
        nonlocal truncated
        if truncated:
            return  # the set is full: no later pair can be added
        sources = list(sources)
        for target in _unique(targets):
            for source in sources:
                if source == target:
                    continue
                flow = Flow(source, target)
                if flow in flows:
                    continue
                if len(flows) >= max_flows:
                    truncated = True
                    return
                flows.add(flow)

    if call_rules or rules.propagators or rules.sanitizers or unknown_writes:
        for site in program.call_sites:
            if not site.is_call:
                continue
            matching = cache.get(site.callee_name) if site.callee_name else ([], [], [])
            if matching is None:
                candidates = name_candidates(site.callee_name)
                matching = cache[site.callee_name] = (
                    [rule for rule in call_rules if rule.pattern.matches_any(candidates)],
                    [rule for rule in rules.propagators if rule.pattern.matches_any(candidates)],
                    [rule for rule in rules.sanitizers if rule.pattern.matches_any(candidates)],
                )
            if (
                unknown_writes
                and site.writes
                and site.callee not in program.functions
                and not matching[1]
                and not any(rule.target == "args" for rule in matching[0])
            ):
                # Unanalysed code the rules do not describe: what it writes may come from any argument.
                add_flows(_unique(var for group in site.args for var in group), (var for group in site.writes for var in group))
            if not site.callee_name:
                continue
            shown = site.callee_name[:80]
            for rule in matching[0]:
                label = by_name[rule.label]
                if rule.target == "return":
                    origin = Origin(f"{shown} result (source rule)", site.func, site.address)
                    for var in site.outputs:
                        add(var, label, origin)
                    continue
                origin = Origin(
                    f"{shown} argument {_positions_text(rule.indices, rule.indices_from)} (source rule)", site.func, site.address
                )
                for position in range(len(site.args)):
                    if rule.selects(position):
                        for var in site.written(position):
                            add(var, label, origin)
                if site.memory_out is not None:
                    add(site.memory_out, label, origin)
            for propagator in matching[1]:
                if propagator.replace:
                    opaque.update(site.outputs)
                sources = _unique(
                    var for position, group in enumerate(site.args) if propagator.selects_from(position) for var in group
                )
                targets = [var for position in propagator.destinations(len(site.args)) for var in site.written(position)]
                if propagator.to_return:
                    targets.extend(site.outputs)
                add_flows(sources, targets)
            for sanitizer in matching[2]:
                removed = [by_name[name] for name in sanitizer.labels] if sanitizer.labels else list(all_labels)
                cleaned: list[SSAVar] = list(site.outputs) if sanitizer.to_return else []
                for position in sanitizer.cleaned(len(site.args)):
                    cleaned.extend(site.written(position))
                for var in cleaned:
                    filters.setdefault(var, set()).update(removed)

    unknown: set[str] = set()
    unmatched: list[ManualSource] = []
    for source in manual:
        label = by_name.get(source.label)
        if label is None:
            unknown.add(source.label)
            continue
        variables: list[SSAVar] = []
        if source.target == "defs":
            variables = list(by_address.get(source.address, ()))
        elif source.target == "arg":
            for site in sites_at.get(source.address, ()):
                variables.extend(site.written(source.index))
        else:
            positions = params.get(source.address, {})
            for position in sorted(positions):
                if source.index is None or position == source.index:
                    variables.extend(positions[position])
        if not variables:
            unmatched.append(source)
            continue
        func = variables[0].func
        origin = Origin(f"manual source ({source.describe()[:150]})", func, source.address)
        for var in variables:
            add(var, label, origin)

    initial_labels = {var: LabelSet(initial[var]) for var in sorted(initial)}
    origin_map = {var: tuple(sorted(origins[var].items())) for var in sorted(origins)}
    return Seeds(
        initial_labels=types.MappingProxyType(initial_labels),
        # The same order as the dataclass ordering (Flow, then SSAVar fields), without Python-level comparisons.
        flows=tuple(sorted(flows, key=lambda f: (f.src.func, f.src.name, f.src.version, f.dst.func, f.dst.name, f.dst.version))),
        unknown_manual_labels=tuple(sorted(unknown)),
        unmatched_manual_addresses=tuple(sorted({source.address for source in unmatched})),
        flows_truncated=truncated,
        filters=types.MappingProxyType({var: LabelSet(filters[var]) for var in sorted(filters)}),
        opaque=frozenset(opaque),
        origins=types.MappingProxyType(origin_map),
        unmatched_manual=tuple(sorted(set(unmatched))),
    )


# ----------------------------------------------------------------- defaults

DEFAULT_RULES_TEXT = r"""{
  "format": "dataflow-labels-rules",
  "version": 1,
  "comment": "Built-in Dataflow Labels rules: common C runtime, secure CRT, POSIX, OpenSSL and Win32 sources, propagators and sinks. Argument positions follow the documented prototypes. Heuristic starting point; export them with 'Export Active Rules...' and adapt them to the binary.",
  "labels": [
    {"name": "network", "color": "red"},
    {"name": "argv", "color": "magenta"},
    {"name": "environment", "color": "yellow"},
    {"name": "console", "color": "cyan"},
    {"name": "file", "color": "orange"}
  ],
  "sources": [
    {"function": "recv|recvfrom|recvmsg|WSARecv|WSARecvFrom|WSARecvEx|SSL_read|SSL_read_ex|SSL_peek|BIO_read|InternetReadFile|InternetReadFileExA|InternetReadFileExW|WinHttpReadData|gnutls_record_recv|mbedtls_ssl_read", "label": "network", "target": "args", "indices": [1]},
    {"function": "recv|recvfrom|recvmsg|SSL_read|BIO_read", "label": "network", "target": "return"},
    {"function": "main|wmain", "label": "argv", "target": "params", "indices": [1]},
    {"function": "main|wmain", "label": "environment", "target": "params", "indices": [2]},
    {"function": "WinMain|wWinMain", "label": "argv", "target": "params", "indices": [2]},
    {"function": "GetCommandLineA|GetCommandLineW|CommandLineToArgvW", "label": "argv", "target": "return"},
    {"function": "getenv|secure_getenv|_wgetenv|GetEnvironmentStringsA|GetEnvironmentStringsW", "label": "environment", "target": "return"},
    {"function": "GetEnvironmentVariableA|GetEnvironmentVariableW|getenv_s|_wgetenv_s", "label": "environment", "target": "args", "indices": [1]},
    {"function": "_dupenv_s|_wdupenv_s", "label": "environment", "target": "args", "indices": [0]},
    {"function": "RegQueryValueExA|RegQueryValueExW", "label": "environment", "target": "args", "indices": [4]},
    {"function": "RegGetValueA|RegGetValueW", "label": "environment", "target": "args", "indices": [5]},
    {"function": "RegQueryValueA|RegQueryValueW", "label": "environment", "target": "args", "indices": [2]},
    {"function": "RegEnumValueA|RegEnumValueW", "label": "environment", "target": "args", "indices": [2, 6]},
    {"function": "gets|gets_s|_getws|_getws_s", "label": "console", "target": "args", "indices": [0]},
    {"function": "gets|_getws|getchar|_getch|_getwch|getwchar|readline|getpass", "label": "console", "target": "return"},
    {"function": "scanf|wscanf|scanf_s|wscanf_s|vscanf|vwscanf", "label": "console", "target": "args", "indices": ["1.."]},
    {"function": "ReadConsoleA|ReadConsoleW|ReadConsoleInputA|ReadConsoleInputW", "label": "console", "target": "args", "indices": [1]},
    {"function": "GetDlgItemTextA|GetDlgItemTextW", "label": "console", "target": "args", "indices": [2]},
    {"function": "GetWindowTextA|GetWindowTextW", "label": "console", "target": "args", "indices": [1]},
    {"function": "read|pread|pread64|ReadFile|ReadFileEx", "label": "file", "target": "args", "indices": [1]},
    {"function": "NtReadFile|ZwReadFile", "label": "file", "target": "args", "indices": [5]},
    {"function": "fread|fread_unlocked|fgets|fgetws|getline|getdelim", "label": "file", "target": "args", "indices": [0]},
    {"function": "fread_s", "label": "file", "target": "args", "indices": [0]},
    {"function": "fgets|fgetws|fgetc|getc|fgetc_unlocked|getc_unlocked|fgetwc|getwc", "label": "file", "target": "return"},
    {"function": "fscanf|fwscanf|vfscanf|vfwscanf|fscanf_s|fwscanf_s", "label": "file", "target": "args", "indices": ["2.."]}
  ],
  "propagators": [
    {"function": "strcpy|strncpy|stpcpy|stpncpy|strcat|strncat|strlcpy|strlcat|wcscpy|wcsncpy|wcscat|wcsncat|lstrcpyA|lstrcpyW|lstrcpynA|lstrcpynW|lstrcatA|lstrcatW|StrCpyW|StrCatW|StrCpyNW|StrNCatW|_mbscpy|_mbscat", "from": [1], "to": [0], "return": true},
    {"function": "memcpy|memmove|mempcpy|wmemcpy|wmemmove|memccpy|RtlCopyMemory|RtlMoveMemory|CopyMemory|MoveMemory", "from": [1], "to": [0], "return": true},
    {"function": "__memcpy_chk|__memmove_chk|__mempcpy_chk|__strcpy_chk|__strncpy_chk|__strcat_chk|__strncat_chk|__stpcpy_chk", "from": [1], "to": [0], "return": true},
    {"function": "strcpy_s|wcscpy_s|strcat_s|wcscat_s|_mbscpy_s|_mbscat_s|strncpy_s|wcsncpy_s|strncat_s|wcsncat_s|_mbsncpy_s|memcpy_s|memmove_s|wmemcpy_s|wmemmove_s", "from": [2], "to": [0]},
    {"function": "StringCchCopyA|StringCchCopyW|StringCbCopyA|StringCbCopyW|StringCchCopyNA|StringCchCopyNW|StringCbCopyNA|StringCbCopyNW|StringCchCopyExA|StringCchCopyExW|StringCbCopyExA|StringCbCopyExW|StringCchCatA|StringCchCatW|StringCbCatA|StringCbCatW|StringCchCatNA|StringCchCatNW|StringCbCatNA|StringCbCatNW|StringCchCatExA|StringCchCatExW|StringCbCatExA|StringCbCatExW", "from": [2], "to": [0]},
    {"function": "bcopy", "from": [0], "to": [1]},
    {"function": "sprintf|vsprintf|swprintf|vswprintf|wsprintfA|wsprintfW|wvsprintfA|wvsprintfW|asprintf|vasprintf", "from": ["1.."], "to": [0]},
    {"function": "snprintf|vsnprintf|_snprintf|_vsnprintf|_snwprintf|_vsnwprintf|sprintf_s|swprintf_s|vsprintf_s|vswprintf_s|StringCchPrintfA|StringCchPrintfW|StringCbPrintfA|StringCbPrintfW|StringCchVPrintfA|StringCchVPrintfW|StringCbVPrintfA|StringCbVPrintfW", "from": ["2.."], "to": [0]},
    {"function": "_snprintf_s|_snwprintf_s|_vsnprintf_s|_vsnwprintf_s|__sprintf_chk|__vsprintf_chk", "from": ["3.."], "to": [0]},
    {"function": "__snprintf_chk|__vsnprintf_chk", "from": ["4.."], "to": [0]},
    {"function": "StringCchPrintfExA|StringCchPrintfExW|StringCbPrintfExA|StringCbPrintfExW", "from": ["5.."], "to": [0]},
    {"function": "sscanf|swscanf|vsscanf|vswscanf|sscanf_s|swscanf_s", "from": [0], "to": ["2.."]},
    {"function": "MultiByteToWideChar|WideCharToMultiByte", "from": [2], "to": [4]},
    {"function": "mbstowcs|wcstombs|mbsrtowcs|wcsrtombs", "from": [1], "to": [0]},
    {"function": "mbstowcs_s|wcstombs_s", "from": [3], "to": [1]},
    {"function": "ExpandEnvironmentStringsA|ExpandEnvironmentStringsW|realpath", "from": [0], "to": [1], "return": true},
    {"function": "strdup|strndup|_strdup|wcsdup|_wcsdup|strtok|strtok_r|strtok_s|wcstok|strsep|strstr|strchr|strrchr|strpbrk|wcsstr|wcschr|wcsrchr|basename|dirname|atoi|atol|atoll|_wtoi|strtol|strtoul|strtoll|strtoull|wcstol|wcstoul|htons|htonl|ntohs|ntohl", "from": [0], "return": true}
  ],
  "sinks": [
    {"name": "command execution", "function": "system|_wsystem|popen|_popen|_wpopen|WinExec", "params": [0], "severity": "critical"},
    {"name": "command execution", "function": "execl|execlp|execle", "params": ["0.."], "severity": "critical"},
    {"name": "command execution", "function": "execv|execvp|execve|execvpe|fexecve", "params": [0, 1], "severity": "critical"},
    {"name": "command execution", "function": "posix_spawn|posix_spawnp", "params": [1, 4], "severity": "critical"},
    {"name": "command execution", "function": "CreateProcessA|CreateProcessW", "params": [0, 1], "severity": "critical"},
    {"name": "command execution", "function": "CreateProcessAsUserA|CreateProcessAsUserW", "params": [1, 2], "severity": "critical"},
    {"name": "command execution", "function": "CreateProcessWithTokenW", "params": [2, 3], "severity": "critical"},
    {"name": "command execution", "function": "CreateProcessWithLogonW", "params": [4, 5], "severity": "critical"},
    {"name": "command execution", "function": "ShellExecuteA|ShellExecuteW", "params": [2, 3], "severity": "critical"},
    {"name": "command execution", "function": "ShellExecuteExA|ShellExecuteExW", "params": [0], "severity": "critical"},
    {"name": "format string", "function": "printf|vprintf|wprintf|vwprintf|printf_s|wprintf_s|vprintf_s|vwprintf_s|warn|warnx|vwarn|vwarnx", "params": [0], "severity": "high"},
    {"name": "format string", "function": "fprintf|vfprintf|fwprintf|vfwprintf|fprintf_s|fwprintf_s|vfprintf_s|vfwprintf_s|dprintf|vdprintf|syslog|vsyslog|sprintf|vsprintf|wsprintfA|wsprintfW|wvsprintfA|wvsprintfW|asprintf|vasprintf|err|errx|verr|verrx|__printf_chk|__vprintf_chk", "params": [1], "severity": "high"},
    {"name": "format string", "function": "snprintf|vsnprintf|_snprintf|_vsnprintf|_snwprintf|_vsnwprintf|sprintf_s|swprintf_s|vsprintf_s|vswprintf_s|StringCchPrintfA|StringCchPrintfW|StringCbPrintfA|StringCbPrintfW|StringCchVPrintfA|StringCchVPrintfW|StringCbVPrintfA|StringCbVPrintfW|__fprintf_chk|__vfprintf_chk|__dprintf_chk|__syslog_chk", "params": [2], "severity": "high"},
    {"name": "format string", "function": "_snprintf_s|_snwprintf_s|_vsnprintf_s|_vsnwprintf_s|__sprintf_chk|__vsprintf_chk", "params": [3], "severity": "high"},
    {"name": "format string", "function": "__snprintf_chk|__vsnprintf_chk", "params": [4], "severity": "high"},
    {"name": "format string", "function": "StringCchPrintfExA|StringCchPrintfExW|StringCbPrintfExA|StringCbPrintfExW", "params": [5], "severity": "high"},
    {"name": "copy length", "function": "memcpy|memmove|mempcpy|wmemcpy|wmemmove|memset|bcopy|strncpy|strncat|wcsncpy|wcsncat|RtlCopyMemory|RtlMoveMemory|CopyMemory|MoveMemory|__memcpy_chk|__memmove_chk", "params": [2], "severity": "high"},
    {"name": "copy length", "function": "memcpy_s|memmove_s|wmemcpy_s|wmemmove_s|strncpy_s|wcsncpy_s|strncat_s|wcsncat_s|memccpy|StringCchCopyNA|StringCchCopyNW|StringCbCopyNA|StringCbCopyNW", "params": [3], "severity": "high"},
    {"name": "unbounded copy", "function": "strcpy|strcat|stpcpy|wcscpy|wcscat|lstrcpyA|lstrcpyW|lstrcatA|lstrcatW|StrCpyW|StrCatW|_mbscpy|_mbscat", "params": [1], "severity": "high"},
    {"name": "SQL query", "function": "sqlite3_exec|sqlite3_prepare|sqlite3_prepare_v2|sqlite3_prepare_v3|sqlite3_prepare16|sqlite3_prepare16_v2|mysql_query|mysql_real_query|PQexec|PQexecParams|SQLExecDirectA|SQLExecDirectW|SQLPrepareA|SQLPrepareW", "params": [1], "severity": "high"},
    {"name": "allocation size", "function": "malloc|valloc|pvalloc|alloca|_alloca|_Znwm|_Znam|_Znwj|_Znaj|operator new|operator new[]", "params": [0], "severity": "medium"},
    {"name": "allocation size", "function": "calloc", "params": [0, 1], "severity": "medium"},
    {"name": "allocation size", "function": "realloc|aligned_alloc|memalign|VirtualAlloc|LocalAlloc|GlobalAlloc", "params": [1], "severity": "medium"},
    {"name": "allocation size", "function": "HeapAlloc|RtlAllocateHeap", "params": [2], "severity": "medium"},
    {"name": "allocation size", "function": "HeapReAlloc", "params": [3], "severity": "medium"},
    {"name": "file path", "function": "fopen|fopen64|_wfopen|freopen|open|open64|_open|_wopen|creat|unlink|remove|rmdir|mkdir|chmod|chown|truncate|opendir|CreateFileA|CreateFileW|DeleteFileA|DeleteFileW|CreateDirectoryA|CreateDirectoryW|RemoveDirectoryA|RemoveDirectoryW", "params": [0], "severity": "medium"},
    {"name": "file path", "function": "openat|unlinkat|mkdirat|fopen_s|_wfopen_s", "params": [1], "severity": "medium"},
    {"name": "file path", "function": "rename|link|symlink|MoveFileA|MoveFileW|MoveFileExA|MoveFileExW|CopyFileA|CopyFileW|CopyFileExA|CopyFileExW", "params": [0, 1], "severity": "medium"},
    {"name": "library load", "function": "dlopen|LoadLibraryA|LoadLibraryW|LoadLibraryExA|LoadLibraryExW", "params": [0], "severity": "high"},
    {"name": "symbol lookup", "function": "dlsym|GetProcAddress", "params": [1], "severity": "medium"},
    {"name": "unresolved call target", "kind": "indirect-call", "severity": "high"},
    {"name": "unresolved jump target", "kind": "indirect-jump", "severity": "high"},
    {"name": "write address", "kind": "store-address", "severity": "medium"}
  ]
}
"""


def default_rules() -> RuleSet:
    """The built-in rule set (parsed from :data:`DEFAULT_RULES_TEXT`)."""
    return parse_rules(DEFAULT_RULES_TEXT)
