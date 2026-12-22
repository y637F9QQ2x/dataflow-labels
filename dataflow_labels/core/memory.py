"""The memory model's pure algorithms: CFG reachability, pointer bases, call-graph ranking.

Memory is modelled per *object*.  An object is one of

* ``("local", name)``: an address-taken local variable (``&buf``),
* ``("global", address)``: a global object in writable data,
* ``("root", key)``: whatever an SSA variable of unknown origin points to
  (a parameter, a call result),
* ``("deref", (base, offset))``: whatever the pointer stored in the slot at
  ``offset`` of object ``base`` points to (``offset`` None: an unknown
  offset).  Every load of a pointer from the same slot (``conn->buf``,
  ``[g_ptr]``) points into this one object, so data written through one
  load is seen through the next.  A ``deref`` object whose chain of bases
  ends in a global is *shared*: one object for the whole program
  (:func:`is_shared`, :func:`shared_name`).

:func:`resolve_bases` maps each SSA variable to the objects it may point
into, following assignments, pointer arithmetic and PHIs.  A write to an
object at one instruction is seen by a later use of the object at another
instruction when :class:`Reachability` says the first can reach the second in
the control flow graph, which makes "the buffer after ``recv``" a separate
value from "the buffer before ``recv``".

:func:`rank_by_proximity` orders functions by their call-graph distance to
interesting functions (those that call a source or sink), so budgets keep the
functions that matter.

Nothing here imports Binary Ninja.
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Hashable, Iterable, Mapping
from typing import Any

from .errors import ModelError
from .models import GLOBAL_PREFIX

__all__ = [
    "MAX_BASES",
    "MAX_BLOCKS",
    "MAX_DEREF_DEPTH",
    "MAX_REACH_ENTRIES",
    "Reachability",
    "anchor_of",
    "deref_depth",
    "global_name",
    "is_shared",
    "object_text",
    "rank_by_proximity",
    "reachable_functions",
    "resolve_bases",
    "shared_name",
]

MAX_BLOCKS = 20_000
"""Functions with more basic blocks are treated flow-insensitively."""

MAX_REACH_ENTRIES = 2_000_000
"""Work budget of one :class:`Reachability`: the blocks its searches may visit and cache in total.

When the next search could exceed it, the object turns flow-insensitive (see
:attr:`Reachability.degraded`).
"""

MAX_BASES = 8
"""A variable that may point into more objects than this is treated as pointing nowhere known."""

MAX_DEREF_DEPTH = 3
"""``deref`` objects nest at most this deep (``***p``); deeper loads point into objects of their own."""

OBJECT_KINDS = ("local", "global", "root", "deref")


def _check_object(item: Any, depth: int = 0) -> tuple[str, Any]:
    if not isinstance(item, tuple) or len(item) != 2 or item[0] not in OBJECT_KINDS:
        raise ModelError(f"a memory object is a (kind, key) pair with kind in {', '.join(OBJECT_KINDS)}")
    if item[0] == "deref":
        key = item[1]
        if not isinstance(key, tuple) or len(key) != 2:
            raise ModelError("a deref object's key is a (base object, offset) pair")
        offset = key[1]
        if offset is not None and (isinstance(offset, bool) or not isinstance(offset, int)):
            raise ModelError("a deref object's offset is an integer or None")
        if depth >= MAX_DEREF_DEPTH:
            raise ModelError(f"deref objects nest at most {MAX_DEREF_DEPTH} deep")
        _check_object(key[0], depth + 1)
    return item


def anchor_of(obj: tuple[str, Any]) -> tuple[str, Any]:
    """The object at the end of a ``deref`` chain (``obj`` itself for the other kinds)."""
    _check_object(obj)
    while obj[0] == "deref":
        obj = obj[1][0]
    return obj


def deref_depth(obj: tuple[str, Any]) -> int:
    """How many ``deref`` levels ``obj`` has (0 for locals, globals and roots)."""
    _check_object(obj)
    depth = 0
    while obj[0] == "deref":
        obj = obj[1][0]
        depth += 1
    return depth


def is_shared(obj: tuple[str, Any]) -> bool:
    """``obj`` is one object for the whole program: a global, or what a pointer stored in a global points to."""
    return anchor_of(obj)[0] == "global"


class Reachability:
    """Whether one instruction can execute after another, from basic blocks and edges.

    ``blocks`` lists ``(start, end)`` instruction-index ranges (``end``
    exclusive), ``successors[i]`` the indices of the blocks block ``i`` can
    jump to.  Without blocks (or with more than :data:`MAX_BLOCKS`) every
    instruction is assumed to reach every other one, which is the safe,
    flow-insensitive answer.

    Each search caches the blocks reachable from one block.  The searches of
    one object may visit at most :data:`MAX_REACH_ENTRIES` blocks in total:
    when the next one could exceed that, the cache is dropped, ``exact``
    turns False and ``degraded`` True, and every later answer is the
    flow-insensitive one (an over-approximation, so labels are never lost).
    """

    __slots__ = ("_starts", "_ends", "_successors", "_cache", "_spent", "exact", "degraded")

    def __init__(self, blocks: Iterable[tuple[int, int]] | None = None, successors: Iterable[Iterable[int]] | None = None) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._successors: list[tuple[int, ...]] = []
        self._cache: dict[int, frozenset[int]] = {}
        self._spent = 0
        self.exact = False
        self.degraded = False
        if blocks is None:
            return
        try:
            ranges = [tuple(item) for item in blocks]
            links = [tuple(item) for item in (successors or [() for _ in ranges])]
        except TypeError:
            raise ModelError("Reachability needs iterable block ranges and successor lists") from None
        if len(links) != len(ranges):
            raise ModelError("Reachability needs one successor list per block")
        if not ranges or len(ranges) > MAX_BLOCKS:
            return
        for item in ranges:
            if len(item) != 2 or not all(isinstance(value, int) and not isinstance(value, bool) for value in item):
                raise ModelError("block ranges are pairs of instruction indices")
        order = sorted(range(len(ranges)), key=lambda i: ranges[i][0])
        position = {old: new for new, old in enumerate(order)}
        previous_end = None
        for old in order:
            start, end = ranges[old]
            if start < 0 or end <= start or (previous_end is not None and start < previous_end):
                return  # overlapping or empty blocks: stay flow-insensitive
            previous_end = end
            self._starts.append(start)
            self._ends.append(end)
        for old in order:
            targets = set()
            for target in links[old]:
                if isinstance(target, int) and not isinstance(target, bool) and 0 <= target < len(ranges):
                    targets.add(position[target])
            self._successors.append(tuple(sorted(targets)))
        self.exact = True

    def block_of(self, index: int) -> int | None:
        if not self.exact:
            return None
        slot = bisect.bisect_right(self._starts, index) - 1
        if slot < 0 or index >= self._ends[slot]:
            return None
        return slot

    def _after(self, block: int) -> frozenset[int] | None:
        """Blocks reachable from the end of ``block`` (through at least one edge); None once the budget is spent."""
        cached = self._cache.get(block)
        if cached is not None:
            return cached
        if self._spent + len(self._successors) > MAX_REACH_ENTRIES:
            # One more search could exceed the budget: answer flow-insensitively from now on.
            self.exact = False
            self.degraded = True
            self._cache.clear()
            return None
        seen: set[int] = set()
        queue = deque(self._successors[block])
        while queue:
            item = queue.popleft()
            if item in seen:
                continue
            seen.add(item)
            queue.extend(self._successors[item])
        result = frozenset(seen)
        self._spent += len(result)
        self._cache[block] = result
        return result

    def block_reaches(self, source: int, target: int) -> bool:
        """The end of block ``source`` leads to block ``target`` (through at least one edge; True when not exact)."""
        if not self.exact:
            return True
        if not 0 <= source < len(self._successors) or not 0 <= target < len(self._successors):
            return False
        after = self._after(source)
        return True if after is None else target in after

    def reaches(self, source: int, target: int) -> bool:
        """The instruction at index ``source`` may execute before the one at ``target``.

        An instruction reaches itself only through a loop.
        """
        if not self.exact:
            return source != target
        first, second = self.block_of(source), self.block_of(target)
        if first is None or second is None:
            return source != target
        if first == second and source < target:
            return True
        after = self._after(first)
        return source != target if after is None else second in after


def resolve_bases(
    atoms: Mapping[Hashable, Iterable[tuple[str, Any]]],
    *,
    max_bases: int = MAX_BASES,
) -> dict[Hashable, frozenset[tuple[str, Any]]]:
    """The memory objects each variable may point into.

    ``atoms[v]`` describes how ``v`` is defined, as a set of atoms:
    ``("var", u)`` (``v`` is derived from ``u``: a copy, pointer arithmetic,
    a PHI input), ``("local", name)``, ``("global", address)``.  A variable
    without atoms (or absent from ``atoms``) is a root: it points into
    ``("root", v)``.  The result is the least solution of
    ``bases(v) = union of bases of its atoms``; cycles (loops through PHIs)
    are handled, and a variable with more than ``max_bases`` objects gets the
    empty set (nothing is known about it).
    """
    graph: dict[Hashable, list[Hashable]] = {}
    direct: dict[Hashable, set[tuple[str, Any]]] = {}
    for var, items in atoms.items():
        uses: list[Hashable] = []
        found: set[tuple[str, Any]] = set()
        try:
            items = tuple(items)
        except TypeError:
            raise ModelError("the pointer atoms of a variable must be iterable") from None
        for atom in items:
            if not isinstance(atom, tuple) or len(atom) != 2:
                raise ModelError("a pointer atom is a (kind, key) pair")
            kind, key = atom
            try:
                hash(key)
            except TypeError:
                raise ModelError("a pointer atom key must be hashable") from None
            if kind == "var":
                if key != var:
                    uses.append(key)
            elif kind in ("local", "global"):
                found.add((kind, key))
            else:
                raise ModelError(f"unknown pointer atom kind {kind!r}")
        if not uses and not found:
            found.add(("root", var))
        graph[var] = uses
        direct[var] = found
    users: dict[Hashable, list[Hashable]] = {}
    for var, uses in list(graph.items()):
        for used in uses:
            users.setdefault(used, []).append(var)
            if used not in direct:
                direct[used] = {("root", used)}
                graph[used] = []
    result: dict[Hashable, set[tuple[str, Any]]] = {var: set(found) for var, found in direct.items()}
    overflow: set[Hashable] = set()
    queue = deque(result)
    queued = set(result)
    while queue:
        var = queue.popleft()
        queued.discard(var)
        if var in overflow:
            continue
        current = set(direct[var])
        for used in graph[var]:
            if used in overflow:
                overflow.add(var)
                break
            current |= result[used]
        if var not in overflow and len(current) > max_bases:
            overflow.add(var)
        if var in overflow or current != result[var]:
            result[var] = current
            for user in users.get(var, ()):
                if user not in queued and user not in overflow:
                    queue.append(user)
                    queued.add(user)
    final: dict[Hashable, frozenset[tuple[str, Any]]] = {}
    for var, objects in result.items():
        final[var] = frozenset() if var in overflow else frozenset(objects)
    return final


def _offset_text(offset: int | None) -> str:
    if offset is None:
        return "+?"
    if offset == 0:
        return ""
    return f"+{offset:#x}" if offset > 0 else f"-{-offset:#x}"


def object_text(obj: tuple[str, Any], display: Any = None) -> str:
    """How a memory object is named in synthetic variable names.

    ``*buf#1`` (what ``buf#1`` points to), ``var_108``, ``[0x404000]``, and for
    ``deref`` objects what the pointer in a slot points to: ``*[0x404010]``
    (the slot is a global), ``*(*ctx#0+0x8)`` (the slot is at offset 8 of
    what ``ctx#0`` points to).  ``display`` names the key of a ``root``: a
    text (for ``obj`` itself), or a callable applied to the key of every
    ``root`` in the chain.
    """
    kind, key = _check_object(obj)
    if kind == "global":
        return f"[{key:#x}]" if isinstance(key, int) else f"[{key}]"
    if kind == "local":
        return str(key)
    if kind == "deref":
        base, offset = key
        if base[0] == "global" and isinstance(base[1], int) and offset is not None:
            return f"*[{base[1] + offset:#x}]"
        inner = object_text(base, display if callable(display) else None)
        return f"*({inner}{_offset_text(offset)})"
    if callable(display):
        return f"*{display(key)}"
    return f"*{display if display is not None else key}"


def global_name(address: int) -> str:
    """The name of the variable standing for the global object at ``address`` in every function."""
    return f"{GLOBAL_PREFIX}{address:#x}>"


def shared_name(obj: tuple[str, Any]) -> str:
    """The name of the variable standing for the shared object ``obj`` in every function (see :func:`is_shared`)."""
    if not is_shared(obj):
        raise ModelError("only globals and what pointers stored in globals point to are shared")
    if obj[0] == "global":
        return global_name(obj[1]) if isinstance(obj[1], int) else f"{GLOBAL_PREFIX}{obj[1]}>"
    return f"{GLOBAL_PREFIX}{object_text(obj)}>"


def reachable_functions(edges: Mapping[int, Iterable[int]], roots: Iterable[int], *, limit: int | None = None) -> list[int]:
    """Functions reachable from ``roots`` through ``edges`` (caller -> callees), roots first, BFS order."""
    order: list[int] = []
    seen: set[int] = set()
    queue = deque(sorted(set(roots)))
    while queue:
        func = queue.popleft()
        if func in seen:
            continue
        seen.add(func)
        order.append(func)
        if limit is not None and len(order) >= limit:
            break
        queue.extend(sorted(set(edges.get(func, ())) - seen))
    return order


def rank_by_proximity(functions: Iterable[int], edges: Mapping[int, Iterable[int]], interesting: Iterable[int]) -> list[int]:
    """``functions`` ordered by call-graph distance to an ``interesting`` one (either direction), then address.

    Interesting functions come first (distance 0); functions not connected to
    any interesting one come last, in address order.
    """
    nodes = sorted(set(functions))
    known = set(nodes)
    neighbours: dict[int, set[int]] = {func: set() for func in nodes}
    for caller, callees in edges.items():
        if caller not in known:
            continue
        for callee in callees:
            if callee in known and callee != caller:
                neighbours[caller].add(callee)
                neighbours[callee].add(caller)
    distance: dict[int, int] = {}
    queue = deque()
    for func in sorted(set(interesting) & known):
        distance[func] = 0
        queue.append(func)
    while queue:
        func = queue.popleft()
        for other in sorted(neighbours[func]):
            if other not in distance:
                distance[other] = distance[func] + 1
                queue.append(other)
    unreachable = len(nodes) + 1
    return sorted(nodes, key=lambda func: (distance.get(func, unreachable), func))
