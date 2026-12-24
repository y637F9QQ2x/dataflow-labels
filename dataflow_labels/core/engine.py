"""Worklist propagation of labels over SSA definitions, with call summaries.

Semantics
---------
Every SSA variable ``v`` gets the least set of labels satisfying

* ``labels(v)`` contains ``initial(v)`` (the sources),
* ``labels(v)`` contains ``labels(o)`` for every operand ``o`` of an ``ASSIGN``, ``PHI``,
  ``LOAD`` or ``STORE`` definition of ``v`` (a PHI joins all incoming values),
* ``labels(v)`` contains ``labels(s)`` for every user-defined :class:`~.models.Flow` ``s -> v``,
* for a ``PARAM`` definition: the labels the calling context passes for that
  parameter position,
* for a ``CALL`` definition whose callee is an analyzed function (it has a
  :class:`~.models.FunctionInfo`): the *return labels of the callee's summary*
  for the labels of the actual arguments; for any other call, the join of all
  arguments (``unknown_calls="propagate"``, the default) or nothing (``"drop"``),
* variables whose name starts with :data:`~.models.GLOBAL_PREFIX` stand for
  one global object: every such variable of the same name, in every function,
  ends up with the same labels,
* ``labels(v)`` never contains the labels ``filters[v]`` blocks (sanitizers),
  and a call output listed in ``opaque`` ignores the unknown-call default.

Interprocedural summaries
-------------------------
A summary maps the labels a function receives in each parameter position (its
*context*) to the labels it returns, the labels it leaves in the memory its
parameters point to (``FunctionInfo.param_writes``) and the labels it stores
into tracked memory (``FunctionInfo.memory_writes``).  Summaries are computed
on demand and cached per ``(function, context)``.  After a call to an analyzed
function, the labels written through parameter ``i`` reach the call site's
``CallSite.writes[i]`` (the caller's buffer after the call).  Arguments at or
beyond a variadic callee's ``varargs`` position all reach its ``<varargs>``
parameter.

At most ``Budget.max_contexts`` contexts (counting the empty one) are kept per
function.  When the arguments of one call site grow (labels arrive one after
the other), the context that call site alone uses grows in place instead of
using up another slot.  Further contexts share one *widened* context that
receives the union of their labels, which over-approximates them (every
transfer function is monotone).  Recursion is handled by iterating summaries
to a fixpoint.

Provenance
----------
For every label a variable gains, the engine remembers where it came from
(an operand, a flow, a parameter, a call's return, a callee's write, a global,
or the sources).  :meth:`PropagationEngine.witness` follows these links back
to a source and returns one concrete path, across functions.

Budgets
-------
``max_iterations`` bounds the number of node evaluations.  When it is reached,
the engine stops and returns what it has: the result is a subset of what a
complete run computes (nothing extra, but labels may be missing).
``max_vars`` bounds the number of variables: functions are admitted in
``priority`` order (then address order) while they fit, the others are
skipped (their variables keep their initial labels and calls to them are
treated as calls to unknown code).  ``stats`` tells whether the result is
complete.

Everything is deterministic: the same input always produces the same output,
regardless of the insertion order of the input mappings.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .errors import ModelError
from .lattice import MAX_LABELS, LabelLattice
from .models import (
    EMPTY,
    CallSite,
    Flow,
    Kind,
    Label,
    LabelSet,
    SSAVar,
    check_int,
    index_defs,
    index_functions,
    is_global_name,
    short_repr,
)

__all__ = [
    "UNKNOWN_CALL_POLICIES",
    "WITNESS_VIAS",
    "Budget",
    "PropagationEngine",
    "PropagationStats",
    "Summary",
]

UNKNOWN_CALL_POLICIES = ("propagate", "drop")
WITNESS_VIAS = ("source", "flow", "parameter", "return", "call", "write", "memory", "global", "unknown")
"""How a witness step got its label from the step before it:

* ``source``: the variable is labeled by a source (the first step),
* ``flow``: an operand, PHI input or rule flow in the same function,
* ``parameter``: the caller passed it in this parameter (the step before is the argument),
* ``return``: an analyzed callee returned it (the step before is the callee's return value),
* ``call``: an unanalyzed call passed an argument's labels on to its result,
* ``write``: an analyzed callee wrote it through a pointer parameter,
* ``memory``: an analyzed callee stored it into tracked memory,
* ``global``: another function wrote it into a global object,
* ``unknown``: the provenance was not recorded (budget); the path starts here."""

MAX_WITNESS_STEPS = 256
MAX_PROVENANCE = 4_000_000
"""Provenance records kept per run (one per gain of labels); beyond it traces may stop early."""
_CANCEL_INTERVAL = 1024

_LEAF, _JOIN, _CONST, _PARAM, _CALL_OUT = range(5)
_JOIN_KINDS = (Kind.ASSIGN, Kind.PHI, Kind.LOAD, Kind.STORE)


@dataclass(frozen=True)
class Budget:
    """Hard limits of one propagation run."""

    max_iterations: int = 5_000_000
    max_vars: int = 2_000_000
    max_contexts: int = 8
    max_labels: int = MAX_LABELS

    def __post_init__(self) -> None:
        check_int(self.max_iterations, "Budget.max_iterations", minimum=1, maximum=10**12)
        check_int(self.max_vars, "Budget.max_vars", minimum=1, maximum=10**9)
        check_int(self.max_contexts, "Budget.max_contexts", minimum=1, maximum=4096)
        check_int(self.max_labels, "Budget.max_labels", minimum=1, maximum=1 << 20)


@dataclass(frozen=True)
class PropagationStats:
    """What a run did.  ``complete`` is False when a budget or cancellation cut it short."""

    iterations: int = 0
    variables: int = 0
    functions: int = 0
    contexts: int = 0
    summary_hits: int = 0
    widened_functions: int = 0
    complete: bool = True
    reason: str = ""
    skipped_functions: tuple[int, ...] = ()
    grown_contexts: int = 0
    # Provenance records not kept once MAX_PROVENANCE ran out (traces through those label gains end early).
    dropped_provenance: int = 0

    def as_dict(self) -> dict[str, int | bool | str]:
        return {
            "iterations": self.iterations,
            "variables": self.variables,
            "functions": self.functions,
            "contexts": self.contexts,
            "summary_hits": self.summary_hits,
            "widened_functions": self.widened_functions,
            "complete": self.complete,
            "reason": self.reason,
            "skipped_functions": len(self.skipped_functions),
        }


@dataclass(frozen=True)
class Summary:
    """One cached summary: the context a function was analyzed in and what came out."""

    func: int
    params: tuple[tuple[int, LabelSet], ...]
    returns: LabelSet
    params_out: tuple[tuple[int, LabelSet], ...]
    widened: bool = False
    memory_out: LabelSet = EMPTY


class _Stop(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _CallNode:
    __slots__ = ("callee", "args", "flat", "outputs", "writes", "legacy", "memory", "values", "contents")

    def __init__(
        self,
        callee: int | None,
        args: tuple[tuple[int, ...], ...],
        flat: tuple[int, ...],
        content_nodes: frozenset[int] = frozenset(),
    ) -> None:
        self.callee = callee
        self.args = args
        self.flat = flat
        # Per argument: the pointer/value variables and the pointed-to memory, kept apart for contexts.
        self.values = tuple(tuple(item for item in group if item not in content_nodes) for group in args)
        self.contents = tuple(tuple(item for item in group if item in content_nodes) for group in args)
        self.outputs: list[int] = []
        self.writes: dict[int, list[int]] = {}
        self.legacy = True
        self.memory: list[int] = []


class _Model:
    """One function compiled to index-based arrays.  Node ids: variables first, then calls."""

    __slots__ = (
        "address",
        "vars",
        "index",
        "size",
        "kind",
        "operands",
        "param_of",
        "call_of",
        "flow_in",
        "initial",
        "calls",
        "users",
        "params",
        "returns",
        "keep",
        "opaque",
        "globals",
        "global_nodes",
        "param_writes",
        "varargs",
        "memory_writes",
    )


class _Entry:
    """The analysis of one function in one context."""

    __slots__ = (
        "id",
        "func",
        "model",
        "key",
        "params_in",
        "values",
        "call_ret",
        "ret",
        "params_out",
        "memory_out",
        "readers",
        "pending",
        "in_pending",
        "queued",
        "widened",
        "root",
        "prov",
        "param_prov",
        "call_prov",
    )

    def __init__(self, ident: int, model: _Model, key: tuple[tuple[int, int], ...], params_in: dict[int, int], widened: bool, root: bool) -> None:
        self.id = ident
        self.func = model.address
        self.model = model
        self.key = key
        self.params_in = params_in
        self.values = list(model.initial)
        self.call_ret = [0] * len(model.calls)
        self.ret = 0
        self.params_out: dict[int, int] = {}
        self.memory_out = 0
        self.readers: set[tuple[int, int]] = set()
        total = model.size + len(model.calls)
        self.pending: deque[int] = deque(range(total))
        self.in_pending = bytearray(b"\x01") * total
        self.queued = False
        self.widened = widened
        self.root = root
        self.prov: dict[int, list[tuple[int, tuple[Any, ...]]]] = {}
        self.param_prov: dict[tuple[int, int], tuple[int, int]] = {}
        self.call_prov: dict[tuple[int, int], tuple[Any, ...]] = {}


def _bits(mask: int) -> Iterable[int]:
    while mask:
        low = mask & -mask
        yield low
        mask ^= low


def _index_initial(initial: Any) -> dict[SSAVar, LabelSet]:
    if not isinstance(initial, Mapping):
        raise ModelError(f"initial_labels must be a mapping, not {type(initial).__name__}")
    result: dict[SSAVar, LabelSet] = {}
    for var, labels in initial.items():
        if not isinstance(var, SSAVar):
            raise ModelError(f"initial_labels keys must be SSAVar objects, not {type(var).__name__}")
        result[var] = labels if isinstance(labels, LabelSet) else LabelSet(labels)
    return result


def _index_filters(filters: Any) -> dict[SSAVar, LabelSet]:
    if not isinstance(filters, Mapping):
        raise ModelError(f"filters must be a mapping, not {type(filters).__name__}")
    result: dict[SSAVar, LabelSet] = {}
    for var, labels in filters.items():
        if not isinstance(var, SSAVar):
            raise ModelError(f"filters keys must be SSAVar objects, not {type(var).__name__}")
        result[var] = labels if isinstance(labels, LabelSet) else LabelSet(labels)
    return result


def _index_vars(values: Any, what: str) -> frozenset[SSAVar]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ModelError(f"{what} must be an iterable of SSAVar, not {type(values).__name__}")
    result = set()
    for item in values:
        if not isinstance(item, SSAVar):
            raise ModelError(f"{what} must contain SSAVar objects, not {type(item).__name__}")
        result.add(item)
    return frozenset(result)


def _index_priority(priority: Any) -> tuple[int, ...]:
    if isinstance(priority, (str, bytes)) or not isinstance(priority, Iterable):
        raise ModelError(f"priority must be an iterable of function addresses, not {type(priority).__name__}")
    seen: dict[int, None] = {}
    for item in priority:
        seen.setdefault(check_int(item, "priority entry"), None)
    return tuple(seen)


def _index_call_sites(call_sites: Any) -> tuple[CallSite, ...]:
    if isinstance(call_sites, (str, bytes)) or not isinstance(call_sites, Iterable):
        raise ModelError(f"call_sites must be an iterable of CallSite, not {type(call_sites).__name__}")
    unique: dict[CallSite, None] = {}
    for site in call_sites:
        if not isinstance(site, CallSite):
            raise ModelError(f"call_sites must contain CallSite objects, not {type(site).__name__}")
        unique.setdefault(site, None)
    return tuple(sorted(unique, key=CallSite.sort_key))


def _index_flows(flows: Any) -> tuple[Flow, ...]:
    if isinstance(flows, (str, bytes)) or not isinstance(flows, Iterable):
        raise ModelError(f"flows must be an iterable of Flow, not {type(flows).__name__}")
    unique: set[Flow] = set()
    for flow in flows:
        if not isinstance(flow, Flow):
            raise ModelError(f"flows must contain Flow objects, not {type(flow).__name__}")
        unique.add(flow)
    return tuple(sorted(unique))


class PropagationEngine:
    """Propagate labels from ``initial_labels`` along ``defs`` (see the module documentation).

    ``defs`` maps each SSA variable to its definition (an iterable of
    :class:`~.models.SSADef` is accepted too).  Keyword arguments:

    * ``functions``: :class:`~.models.FunctionInfo` of every analyzed function
      (a mapping address -> info, or an iterable).  Calls to these functions
      use summaries; calls to anything else follow ``unknown_calls``.
    * ``call_sites``: :class:`~.models.CallSite` objects.  Needed for calls that
      define no variable and for the memory a call writes, so the labels a
      callee stores through its parameters still reach the caller.  Pseudo
      sites (``kind != "call"``) are ignored here.
    * ``flows``: extra :class:`~.models.Flow` edges (user-defined propagators).
    * ``filters``: variable -> labels it may never carry (sanitizers).
    * ``opaque``: call outputs that ignore the unknown-call default.
    * ``priority``: function addresses in the order the variable budget admits them.
    * ``contents``: argument variables that stand for pointed-to memory
      (:attr:`~.models.Program.contents`); a callee with
      ``FunctionInfo.param_contents`` receives them in its parameter's
      memory instead of in the parameter itself.
    * ``budget``: a :class:`Budget`.
    * ``unknown_calls``: ``"propagate"`` or ``"drop"``.
    * ``cancel``: a callable polled during the run; returning True stops it.
    * ``trace``: record provenance for :meth:`witness` (default True).
    """

    def __init__(
        self,
        defs: Any,
        initial_labels: Any,
        *,
        functions: Any = (),
        call_sites: Any = (),
        flows: Any = (),
        filters: Any = None,
        opaque: Any = (),
        priority: Any = (),
        contents: Any = (),
        budget: Budget | None = None,
        unknown_calls: str = "propagate",
        cancel: Callable[[], bool] | None = None,
        trace: bool = True,
    ) -> None:
        if budget is None:
            budget = Budget()
        if not isinstance(budget, Budget):
            raise ModelError(f"budget must be a Budget, not {type(budget).__name__}")
        if unknown_calls not in UNKNOWN_CALL_POLICIES:
            raise ModelError(f"unknown_calls must be one of {', '.join(UNKNOWN_CALL_POLICIES)}, not {short_repr(unknown_calls)}")
        if cancel is not None and not callable(cancel):
            raise ModelError("cancel must be callable")
        if not isinstance(trace, bool):
            raise ModelError("trace must be true or false")
        self._budget = budget
        self._propagate_unknown = unknown_calls == "propagate"
        self._cancel = cancel
        self._trace = trace
        self._defs = index_defs(defs)
        self._initial = _index_initial(initial_labels)
        self._functions = index_functions(functions)
        self._call_sites = _index_call_sites(call_sites)
        self._flows = _index_flows(flows)
        self._filters = _index_filters({} if filters is None else filters)
        self._opaque = _index_vars(opaque, "opaque")
        self._priority = _index_priority(priority)
        self._contents = _index_vars(contents, "contents")
        self._by_func: dict[str, dict[int, list[Any]]] = {"contents": {}, "opaque": {}, "filters": {}}
        for var in self._contents:
            self._by_func["contents"].setdefault(var.func, []).append(var)
        for var in self._opaque:
            self._by_func["opaque"].setdefault(var.func, []).append(var)
        for var, labels in self._filters.items():
            self._by_func["filters"].setdefault(var.func, []).append((var, labels))
        universe: set[Any] = set()
        for labels in self._initial.values():
            universe.update(labels)
        self._lattice = LabelLattice(universe, max_labels=budget.max_labels)
        self._result: dict[SSAVar, LabelSet] | None = None
        self._stats = PropagationStats()
        self._summaries: tuple[Summary, ...] = ()
        self._run_state: _Run | None = None

    # -- public API -------------------------------------------------------------

    @property
    def lattice(self) -> LabelLattice:
        return self._lattice

    @property
    def budget(self) -> Budget:
        return self._budget

    @property
    def stats(self) -> PropagationStats:
        """Statistics of the run (runs the propagation if needed)."""
        self._ensure()
        return self._stats

    @property
    def summaries(self) -> tuple[Summary, ...]:
        """Every cached summary, sorted by function then context (runs the propagation if needed)."""
        self._ensure()
        return self._summaries

    def _ensure(self) -> dict[SSAVar, LabelSet]:
        if self._result is None:
            self._result = self._run()
        return self._result

    def propagate(self) -> dict[SSAVar, LabelSet]:
        """Labels of every variable mentioned in the input, sorted by variable (a new dict on every call)."""
        return dict(self._ensure())

    def witness(self, var: SSAVar, label: Label) -> tuple[tuple[SSAVar, str], ...]:
        """One path by which ``var`` got ``label``: ``(variable, via)`` steps from a source to ``var``.

        ``via`` (see :data:`WITNESS_VIAS`) says how each step got the label
        from the step before it; the first step is the source (``"source"``).
        Empty when ``var`` does not carry ``label`` or provenance was not
        recorded (``trace=False``).
        """
        self._ensure()
        if not isinstance(var, SSAVar) or not isinstance(label, Label) or label not in self._lattice:
            return ()
        run = self._run_state
        if run is None or not run.trace:
            return ()
        bit = self._lattice.mask_of(label)
        model = run.models.get(var.func)
        if model is None:
            return ((var, "source"),) if label in self._initial.get(var, EMPTY) else ()
        position = model.index.get(var)
        if position is None:
            return ()
        start = next((entry for entry in run.by_func.get(var.func, ()) if entry.values[position] & bit), None)
        if start is None:
            return ()
        return run.walk(start, position, bit)

    # -- implementation -----------------------------------------------------------

    def _run(self) -> dict[SSAVar, LabelSet]:
        lattice = self._lattice
        per_func: dict[int, set[SSAVar]] = {}

        def note(var: SSAVar) -> None:
            bucket = per_func.get(var.func)
            if bucket is None:
                bucket = per_func[var.func] = set()
            bucket.add(var)

        defs_by_func: dict[int, list[Any]] = {}
        for var, definition in self._defs.items():
            note(var)
            defs_by_func.setdefault(var.func, []).append(definition)
            for operand in definition.operands:
                note(operand)
            for group in definition.args:
                for item in group:
                    note(item)
        for var in self._initial:
            note(var)
        flows_by_func: dict[int, list[Flow]] = {}
        for flow in self._flows:
            note(flow.src)
            note(flow.dst)
            flows_by_func.setdefault(flow.src.func, []).append(flow)
        sites_by_func: dict[int, list[CallSite]] = {}
        for site in self._call_sites:
            per_func.setdefault(site.func, set())
            for group in site.args:
                for item in group:
                    note(item)
            if not site.is_call:
                continue
            sites_by_func.setdefault(site.func, []).append(site)
            for item in site.outputs:
                note(item)
            if site.memory_out is not None:
                note(site.memory_out)
            for group in site.writes:
                for item in group:
                    note(item)
        for info in self._functions.values():
            per_func.setdefault(info.address, set())
            for var in info.returns:
                note(var)
            for _, group in info.param_writes or ():
                for var in group:
                    note(var)
            for var in info.memory_writes:
                note(var)
            for _, var in info.param_contents:
                note(var)

        order = [func for func in self._priority if func in per_func]
        ranked = set(order)
        order.extend(func for func in sorted(per_func) if func not in ranked)
        kept_set: set[int] = set()
        skipped: list[int] = []
        total = 0
        for func in order:
            count = len(per_func[func])
            if total + count > self._budget.max_vars:
                skipped.append(func)
                continue
            total += count
            kept_set.add(func)
        kept = sorted(kept_set)
        skipped.sort()

        global_ids: dict[str, int] = {}
        models: dict[int, _Model] = {}
        for func in kept:
            models[func] = self._compile(
                func,
                sorted(per_func[func]),
                defs_by_func.get(func, []),
                flows_by_func.get(func, []),
                sites_by_func.get(func, []),
                global_ids,
            )
        analyzable = {func for func in kept if func in self._functions}
        run = _Run(models, analyzable, self._budget, self._propagate_unknown, self._cancel, self._trace, len(global_ids))
        self._run_state = run
        complete, reason = True, ""
        try:
            for func in kept:
                run.create(func, (), {}, False, root=True)
            run.drain()
        except _Stop as stop:
            complete, reason = False, stop.reason
        if skipped and complete:
            complete, reason = False, "max_vars"

        result: dict[SSAVar, LabelSet] = {}
        for func in sorted(per_func):
            model = models.get(func)
            if model is None:
                for var in sorted(per_func[func]):
                    labels = self._initial.get(var, EMPTY)
                    blocked = self._filters.get(var)
                    result[var] = labels - blocked if blocked else labels
                continue
            masks = list(model.initial)
            for entry in run.by_func.get(func, ()):
                values = entry.values
                for position in range(model.size):
                    masks[position] |= values[position]
            for position, var in enumerate(model.vars):
                result[var] = lattice.decode(masks[position])

        summaries = []
        for entry in sorted(run.entries, key=lambda e: (e.func, e.widened, e.key, e.id)):
            summaries.append(
                Summary(
                    func=entry.func,
                    params=tuple((j, lattice.decode(m)) for j, m in sorted(entry.params_in.items()) if m),
                    returns=lattice.decode(entry.ret),
                    params_out=tuple((j, lattice.decode(m)) for j, m in sorted(entry.params_out.items()) if m),
                    widened=entry.widened,
                    memory_out=lattice.decode(entry.memory_out),
                )
            )
        self._summaries = tuple(summaries)
        self._stats = PropagationStats(
            iterations=run.iterations,
            variables=total,
            functions=len(kept),
            contexts=len(run.entries),
            summary_hits=run.hits,
            widened_functions=len(run.wide),
            complete=complete,
            reason=reason,
            skipped_functions=tuple(skipped),
            grown_contexts=run.grown,
            dropped_provenance=run.provenance_dropped,
        )
        return result

    def _compile(
        self,
        func: int,
        variables: list[SSAVar],
        definitions: list[Any],
        flows: list[Flow],
        sites: list[CallSite],
        global_ids: dict[str, int],
    ) -> _Model:
        encode = self._lattice.encode
        top = (1 << len(self._lattice)) - 1
        index = {var: position for position, var in enumerate(variables)}
        size = len(variables)
        kind = [_LEAF] * size
        operands: list[tuple[int, ...]] = [()] * size
        param_of = [-1] * size
        call_of = [-1] * size
        initial = [encode(self._initial.get(var, EMPTY)) for var in variables]
        calls: list[_CallNode] = []
        call_ids: dict[tuple[Any, ...], int] = {}
        params: dict[int, list[int]] = {}
        content_nodes = frozenset(index[var] for var in self._by_func["contents"].get(func, ()) if var in index)

        def call_node(callee: int | None, groups: tuple[tuple[Any, ...], ...], extra: Iterable[Any]) -> int:
            args = tuple(tuple(index[item] for item in group) for group in groups)
            flat_set = {item for group in args for item in group}
            flat_set.update(index[item] for item in extra)
            flat = tuple(sorted(flat_set))
            key = (callee, args, flat)
            ident = call_ids.get(key)
            if ident is None:
                ident = call_ids[key] = len(calls)
                calls.append(_CallNode(callee, args, flat, content_nodes))
            return ident

        for definition in definitions:
            position = index[definition.var]
            if definition.kind in _JOIN_KINDS:
                kind[position] = _JOIN
                operands[position] = tuple(sorted({index[item] for item in definition.operands}))
            elif definition.kind is Kind.CONST:
                kind[position] = _CONST
            elif definition.kind is Kind.PARAM:
                kind[position] = _PARAM
                param_of[position] = definition.index
                params.setdefault(definition.index, []).append(position)
            else:
                ident = call_node(definition.callee, definition.args, definition.operands)
                kind[position] = _CALL_OUT
                call_of[position] = ident
                calls[ident].outputs.append(position)
        for site in sites:
            node = calls[call_node(site.callee, site.args, ())]
            if site.writes:
                node.legacy = False
                for position, group in enumerate(site.writes):
                    bucket = node.writes.setdefault(position, [])
                    for item in group:
                        if index[item] not in bucket:
                            bucket.append(index[item])
            if site.memory_out is not None and index[site.memory_out] not in node.memory:
                node.memory.append(index[site.memory_out])

        flow_in: list[tuple[int, ...]] = [()] * size
        incoming: dict[int, set[int]] = {}
        for flow in flows:
            incoming.setdefault(index[flow.dst], set()).add(index[flow.src])
        for position, sources in incoming.items():
            flow_in[position] = tuple(sorted(sources))

        users: list[set[int]] = [set() for _ in range(size + len(calls))]
        for position in range(size):
            for item in operands[position]:
                users[item].add(position)
            for item in flow_in[position]:
                users[item].add(position)
            if call_of[position] >= 0:
                users[size + call_of[position]].add(position)
        for ident, node in enumerate(calls):
            for item in node.flat:
                users[item].add(size + ident)

        keep: dict[int, int] = {}
        for var, labels in self._by_func["filters"].get(func, ()):
            position = index.get(var)
            if position is None:
                continue
            blocked = 0
            for label in labels:
                if label in self._lattice:
                    blocked |= self._lattice.mask_of(label)
            keep[position] = top & ~blocked
            initial[position] &= keep[position]  # a sanitizer wins over sources at the same variable
        globals_: dict[int, int] = {}
        global_nodes: dict[int, list[int]] = {}
        for position, var in enumerate(variables):
            if is_global_name(var.name):
                gid = global_ids.setdefault(var.name, len(global_ids))
                globals_[position] = gid
                global_nodes.setdefault(gid, []).append(position)

        info = self._functions.get(func)
        if info is not None:
            for position, var in info.param_contents:
                # The memory a parameter points to on entry: a parameter of its own (slot -1 - position).
                node = index[var]
                if kind[node] == _LEAF:
                    kind[node] = _PARAM
                    param_of[node] = -1 - position
                    params.setdefault(-1 - position, []).append(node)
        model = _Model()
        model.address = func
        model.vars = tuple(variables)
        model.index = index
        model.size = size
        model.kind = kind
        model.operands = operands
        model.param_of = param_of
        model.call_of = call_of
        model.flow_in = flow_in
        model.initial = initial
        model.calls = calls
        model.users = [tuple(sorted(group)) for group in users]
        model.params = {key: tuple(params[key]) for key in sorted(params)}
        model.returns = tuple(sorted({index[var] for var in info.returns})) if info is not None else ()
        model.keep = keep
        model.opaque = frozenset(index[var] for var in self._by_func["opaque"].get(func, ()) if var in index)
        model.globals = globals_
        model.global_nodes = {gid: tuple(nodes) for gid, nodes in global_nodes.items()}
        if info is not None and info.param_writes is not None:
            model.param_writes = {position: tuple(sorted({index[var] for var in group})) for position, group in info.param_writes}
        else:
            model.param_writes = None
        model.varargs = info.varargs if info is not None else None
        model.memory_writes = tuple(sorted({index[var] for var in info.memory_writes})) if info is not None else ()
        return model


class _Run:
    """Mutable state of one propagation run (never shared between runs)."""

    def __init__(
        self,
        models: dict[int, _Model],
        analyzable: set[int],
        budget: Budget,
        propagate_unknown: bool,
        cancel: Callable[[], bool] | None,
        trace: bool,
        global_count: int,
    ) -> None:
        self.models = models
        self.analyzable = analyzable
        self.max_iterations = budget.max_iterations
        self.max_contexts = budget.max_contexts
        self.propagate_unknown = propagate_unknown
        self.cancel = cancel
        self.trace = trace
        self.entries: list[_Entry] = []
        self.by_key: dict[tuple[int, tuple[tuple[int, int], ...]], _Entry] = {}
        self.by_func: dict[int, list[_Entry]] = {}
        self.counts: dict[int, int] = {}
        self.wide: dict[int, _Entry] = {}
        self.reader_target: dict[tuple[int, int], _Entry] = {}
        self.queue: deque[_Entry] = deque()
        self.iterations = 0
        self.hits = 0
        self.grown = 0
        self.global_values = [0] * global_count
        self.global_prov: dict[tuple[int, int], tuple[int, int]] = {}
        self.provenance_left = MAX_PROVENANCE
        self.provenance_dropped = 0
        self.global_funcs: dict[int, list[int]] = {}
        for func in sorted(models):
            for gid in models[func].global_nodes:
                self.global_funcs.setdefault(gid, []).append(func)

    # -- entries -------------------------------------------------------------------

    def create(
        self,
        func: int,
        key: tuple[tuple[int, int], ...],
        params_in: dict[int, int],
        widened: bool,
        *,
        root: bool = False,
        reader: tuple[int, int] | None = None,
    ) -> _Entry:
        entry = _Entry(len(self.entries), self.models[func], key, params_in, widened, root)
        if self.trace and reader is not None:
            for position, mask in params_in.items():
                for bit in _bits(mask):
                    entry.param_prov[(position, bit)] = reader
        self.entries.append(entry)
        self.by_func.setdefault(func, []).append(entry)
        if widened:
            self.wide[func] = entry
        else:
            self.by_key[(func, key)] = entry
            self.counts[func] = self.counts.get(func, 0) + 1
        self.enqueue(entry)
        return entry

    def enqueue(self, entry: _Entry) -> None:
        if not entry.queued:
            entry.queued = True
            self.queue.append(entry)

    def grow(self, target: _Entry, key: tuple[tuple[int, int], ...], reader: tuple[int, int]) -> bool:
        """Add the masks of ``key`` to ``target``'s parameters; True when something was new."""
        grown = False
        for position, mask in key:
            old = target.params_in.get(position, 0)
            new = mask & ~old
            if new:
                target.params_in[position] = old | mask
                grown = True
                if self.trace:
                    for bit in _bits(new):
                        target.param_prov.setdefault((position, bit), reader)
                for node in target.model.params.get(position, ()):
                    self.push(target, node)
        if grown:
            self.enqueue(target)
        return grown

    @staticmethod
    def _covers(key: tuple[tuple[int, int], ...], smaller: tuple[tuple[int, int], ...]) -> bool:
        masks = dict(key)
        return all(masks.get(position, 0) & mask == mask for position, mask in smaller)

    def request(self, func: int, key: tuple[tuple[int, int], ...], reader: tuple[int, int]) -> _Entry:
        target = self.by_key.get((func, key))
        previous = self.reader_target.get(reader)
        if target is not None:
            self.hits += 1
        elif (
            previous is not None
            and previous.func == func
            and not previous.widened
            and not previous.root
            and previous.readers == {reader}
            and self._covers(key, previous.key)
        ):
            # The arguments of this call site grew: grow its own context in place.
            del self.by_key[(func, previous.key)]
            previous.key = key
            self.by_key[(func, key)] = previous
            self.grow(previous, key, reader)
            self.grown += 1
            target = previous
        elif self.counts.get(func, 0) < self.max_contexts:
            target = self.create(func, key, dict(key), False, reader=reader)
        else:
            target = self.wide.get(func)
            if target is None:
                target = self.create(func, key, dict(key), True, reader=reader)
            elif not self.grow(target, key, reader):
                self.hits += 1
        if previous is not None and previous is not target:
            previous.readers.discard(reader)
        target.readers.add(reader)
        self.reader_target[reader] = target
        return target

    # -- solving -------------------------------------------------------------------

    def drain(self) -> None:
        if self.cancel is not None and self.cancel():
            raise _Stop("cancelled")
        while self.queue:
            entry = self.queue.popleft()
            entry.queued = False
            self.solve(entry)
            self.publish(entry)

    def tick(self) -> None:
        if self.iterations >= self.max_iterations:
            raise _Stop("max_iterations")
        self.iterations += 1
        if self.cancel is not None and self.iterations % _CANCEL_INTERVAL == 0 and self.cancel():
            raise _Stop("cancelled")

    @staticmethod
    def push(entry: _Entry, node: int) -> None:
        if not entry.in_pending[node]:
            entry.in_pending[node] = 1
            entry.pending.append(node)

    @staticmethod
    def push_users(entry: _Entry, node: int) -> None:
        in_pending = entry.in_pending
        pending = entry.pending
        for user in entry.model.users[node]:
            if not in_pending[user]:
                in_pending[user] = 1
                pending.append(user)

    def _blocked_call(self, model: _Model, node: int) -> bool:
        return node in model.opaque and model.calls[model.call_of[node]].callee not in self.analyzable

    def solve(self, entry: _Entry) -> None:
        model = entry.model
        size = model.size
        values = entry.values
        pending = entry.pending
        in_pending = entry.in_pending
        kinds = model.kind
        keep = model.keep
        globals_ = model.globals
        while pending:
            self.tick()
            node = pending.popleft()
            in_pending[node] = 0
            if node >= size:
                self.evaluate_call(entry, node - size)
                continue
            new = model.initial[node]
            kind = kinds[node]
            if kind == _JOIN:
                for item in model.operands[node]:
                    new |= values[item]
            elif kind == _PARAM:
                new |= entry.params_in.get(model.param_of[node], 0)
            elif kind == _CALL_OUT:
                if not model.opaque or not self._blocked_call(model, node):
                    new |= entry.call_ret[model.call_of[node]]
            for item in model.flow_in[node]:
                new |= values[item]
            gid = globals_.get(node) if globals_ else None
            if gid is not None:
                new |= self.global_values[gid]
            if keep:
                allowed = keep.get(node)
                if allowed is not None:
                    new &= allowed
            gained = new & ~values[node]
            if gained:
                if self.trace:
                    self.explain(entry, node, gained, gid)
                values[node] |= gained
                self.push_users(entry, node)
                if gid is not None:
                    self.share(entry, node, gid)

    def record(self, entry: _Entry, node: int, mask: int, why: tuple[Any, ...]) -> None:
        """Remember that ``node`` gained ``mask`` because of ``why`` (within the provenance budget)."""
        if self.provenance_left <= 0:
            self.provenance_dropped += 1
            return
        self.provenance_left -= 1
        bucket = entry.prov.get(node)
        if bucket is None:
            entry.prov[node] = [(mask, why)]
        else:
            bucket.append((mask, why))

    @staticmethod
    def cause(entry: _Entry, node: int, bit: int) -> tuple[Any, ...] | None:
        for mask, why in entry.prov.get(node, ()):
            if mask & bit:
                return why
        return None

    def explain(self, entry: _Entry, node: int, gained: int, gid: int | None) -> None:
        model = entry.model
        values = entry.values
        kind = model.kind[node]
        grouped: dict[tuple[Any, ...], int] = {}
        for bit in _bits(gained):
            if model.initial[node] & bit:
                why: tuple[Any, ...] = ("source",)
            else:
                why = ()
                if kind == _JOIN:
                    for item in model.operands[node]:
                        if values[item] & bit:
                            why = ("node", item)
                            break
                elif kind == _PARAM and entry.params_in.get(model.param_of[node], 0) & bit:
                    why = ("param", model.param_of[node])
                elif kind == _CALL_OUT and entry.call_ret[model.call_of[node]] & bit:
                    why = ("call", model.call_of[node])
                if not why:
                    for item in model.flow_in[node]:
                        if values[item] & bit:
                            why = ("node", item)
                            break
                if not why and gid is not None:
                    why = ("global", gid)
            grouped[why] = grouped.get(why, 0) | bit
        for why, mask in grouped.items():
            self.record(entry, node, mask, why)

    def share(self, entry: _Entry, node: int, gid: int) -> None:
        added = entry.values[node] & ~self.global_values[gid]
        if not added:
            return
        if self.trace:
            for bit in _bits(added):
                self.global_prov.setdefault((gid, bit), (entry.id, node))
        self.global_values[gid] |= added
        for func in self.global_funcs.get(gid, ()):
            for other in self.by_func.get(func, ()):
                if other is entry:
                    continue
                for position in other.model.global_nodes[gid]:
                    self.push(other, position)
                self.enqueue(other)

    def inject(self, entry: _Entry, node: int, mask: int, why: Callable[[int], tuple[Any, ...]]) -> None:
        """Add ``mask`` to a variable from outside its definition (a callee's write)."""
        allowed = entry.model.keep.get(node)
        if allowed is not None:
            mask &= allowed
        gained = mask & ~entry.values[node]
        if not gained:
            return
        if self.trace:
            grouped: dict[tuple[Any, ...], int] = {}
            for bit in _bits(gained):
                cause = why(bit)
                grouped[cause] = grouped.get(cause, 0) | bit
            for cause, part in grouped.items():
                self.record(entry, node, part, cause)
        entry.values[node] |= gained
        self.push_users(entry, node)
        gid = entry.model.globals.get(node)
        if gid is not None:
            self.share(entry, node, gid)

    def evaluate_call(self, entry: _Entry, ident: int) -> None:
        call = entry.model.calls[ident]
        values = entry.values
        callee = call.callee
        source: Any = None
        if callee is not None and callee in self.analyzable:
            callee_model = self.models[callee]
            callee_params = callee_model.params
            varargs = callee_model.varargs
            context: dict[int, int] = {}
            for position in range(len(call.args)):
                value = 0
                for item in call.values[position]:
                    value |= values[item]
                content = 0
                for item in call.contents[position]:
                    content |= values[item]
                if not value and not content:
                    continue
                if varargs is not None and position >= varargs:
                    slot, content_slot = varargs, None
                elif position in callee_params:
                    slot, content_slot = position, (-1 - position if -1 - position in callee_params else None)
                else:
                    continue
                if content_slot is None:
                    value |= content
                elif content:
                    context[content_slot] = context.get(content_slot, 0) | content
                if value:
                    context[slot] = context.get(slot, 0) | value
            target = self.request(callee, tuple(sorted(context.items())), (entry.id, ident))
            ret = target.ret
            source = ("callee", target.id)
            for position, out in sorted(target.params_out.items()):
                if position < 0 or (varargs is not None and position == varargs):
                    continue
                if call.legacy:
                    nodes: Iterable[int] = call.args[position] if position < len(call.args) else ()
                else:
                    nodes = call.writes.get(position, ())
                for item in nodes:
                    self.inject(entry, item, out, lambda bit, t=target.id, p=position: ("write", t, p))
            if target.memory_out:
                for item in call.memory:
                    self.inject(entry, item, target.memory_out, lambda bit, t=target.id: ("memory", t))
        elif self.propagate_unknown:
            ret = 0
            for item in call.flat:
                ret |= values[item]
            source = "args"
            for item in call.memory:
                self.inject(entry, item, ret, lambda bit, c=call: ("node", self._first_with(entry, c.flat, bit)))
        else:
            ret = 0
        gained = ret & ~entry.call_ret[ident]
        if gained:
            if self.trace:
                for bit in _bits(gained):
                    if source == "args":
                        entry.call_prov[(ident, bit)] = ("args", self._first_with(entry, call.flat, bit))
                    else:
                        entry.call_prov[(ident, bit)] = source
            entry.call_ret[ident] |= ret
            for output in call.outputs:
                self.push(entry, output)

    @staticmethod
    def _first_with(entry: _Entry, nodes: Iterable[int], bit: int) -> int:
        for item in nodes:
            if entry.values[item] & bit:
                return item
        return -1

    def publish(self, entry: _Entry) -> None:
        model = entry.model
        values = entry.values
        changed = False
        ret = 0
        for item in model.returns:
            ret |= values[item]
        if ret & ~entry.ret:
            entry.ret |= ret
            changed = True
        sources = model.param_writes if model.param_writes is not None else model.params
        for position, nodes in sources.items():
            if position < 0:
                continue
            out = 0
            for item in nodes:
                out |= values[item]
            old = entry.params_out.get(position, 0)
            if out & ~old:
                entry.params_out[position] = old | out
                changed = True
        memory = 0
        for item in model.memory_writes:
            memory |= values[item]
        if memory & ~entry.memory_out:
            entry.memory_out |= memory
            changed = True
        if not changed:
            return
        for reader_id, ident in sorted(entry.readers):
            reader = self.entries[reader_id]
            self.push(reader, reader.model.size + ident)
            self.enqueue(reader)

    # -- provenance ----------------------------------------------------------------

    def walk(self, entry: _Entry, node: int, bit: int) -> tuple[tuple[SSAVar, str], ...]:
        """Follow the provenance of ``bit`` at ``node`` back to a source."""
        steps: list[tuple[SSAVar, str]] = []
        seen: set[tuple[int, int]] = set()
        current: tuple[_Entry, int] | None = (entry, node)
        while current is not None and len(steps) < MAX_WITNESS_STEPS:
            here, position = current
            if (here.id, position) in seen:
                break
            seen.add((here.id, position))
            var = here.model.vars[position]
            why = self.cause(here, position, bit)
            if why is None and here.model.initial[position] & bit:
                why = ("source",)  # labeled from the start: values begin with the initial labels
            if why is None:
                # No record (budget exhausted): the path is cut here.
                steps.append((var, "unknown"))
                break
            current = None
            via = "source" if why[0] == "source" else "unknown"
            if why[0] == "node" and why[1] >= 0:
                via, current = "flow", (here, why[1])
            elif why[0] == "param":
                reader = here.param_prov.get((why[1], bit))
                if reader is not None:
                    caller = self.entries[reader[0]]
                    call = caller.model.calls[reader[1]]
                    varargs = here.model.varargs
                    slot = why[1] if why[1] >= 0 else -1 - why[1]
                    positions = [slot] if varargs is None or slot != varargs else list(range(varargs, len(call.args)))
                    for item in (item for p in positions if p < len(call.args) for item in call.args[p]):
                        if caller.values[item] & bit:
                            via, current = "parameter", (caller, item)
                            break
            elif why[0] == "call":
                cause = here.call_prov.get((why[1], bit))
                if cause is not None and cause[0] == "callee":
                    callee = self.entries[cause[1]]
                    item = self._first_with(callee, callee.model.returns, bit)
                    if item >= 0:
                        via, current = "return", (callee, item)
                elif cause is not None and cause[0] == "args" and cause[1] >= 0:
                    via, current = "call", (here, cause[1])
            elif why[0] in ("write", "memory"):
                callee = self.entries[why[1]]
                if why[0] == "write":
                    sources = callee.model.param_writes if callee.model.param_writes is not None else callee.model.params
                    nodes = sources.get(why[2], ())
                else:
                    nodes = callee.model.memory_writes
                item = self._first_with(callee, nodes, bit)
                if item >= 0:
                    via, current = why[0], (callee, item)
            elif why[0] == "global":
                origin = self.global_prov.get((why[1], bit))
                if origin is not None and origin != (here.id, position):
                    via, current = "global", (self.entries[origin[0]], origin[1])
            # ``via`` says how ``var`` got the label from ``current``, the step before it.
            steps.append((var, via))
        steps.reverse()
        return tuple(steps)
