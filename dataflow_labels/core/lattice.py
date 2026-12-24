"""The powerset lattice of labels.

Bottom is the empty set, top is the set of every label in the universe and
join is union.  Values only ever move up: once a label is added it is never
removed, which is what makes the propagation terminate (every chain has at most
``len(universe) + 1`` elements).

For speed the engine works on integer bit masks; :meth:`LabelLattice.encode`
and :meth:`LabelLattice.decode` convert between masks and :class:`LabelSet`.
Bit ``i`` stands for the ``i``-th label in sorted order, so encodings are
deterministic.
"""

from __future__ import annotations

from typing import Any, Iterable

from .errors import ModelError
from .models import EMPTY, Label, LabelSet, short_repr

__all__ = ["MAX_LABELS", "LabelLattice"]

MAX_LABELS = 4096
_DECODE_CACHE_LIMIT = 65536


class LabelLattice:
    """Powerset lattice over a finite universe of labels."""

    __slots__ = ("_labels", "_bits", "_top", "_top_mask", "_decoded")

    def __init__(self, universe: Iterable[Label] = (), *, max_labels: int = MAX_LABELS) -> None:
        if isinstance(max_labels, bool) or not isinstance(max_labels, int) or max_labels < 0:
            raise ModelError(f"max_labels must be a non-negative integer, not {short_repr(max_labels)}")
        labels = LabelSet(universe)
        if len(labels) > max_labels:
            raise ModelError(f"too many distinct labels ({len(labels)} > {max_labels})")
        self._labels = labels.sorted()
        self._bits = {label: 1 << position for position, label in enumerate(self._labels)}
        self._top = labels
        self._top_mask = (1 << len(self._labels)) - 1
        self._decoded: dict[int, LabelSet] = {0: EMPTY}

    # -- the lattice ------------------------------------------------------------

    @property
    def bottom(self) -> LabelSet:
        return EMPTY

    @property
    def top(self) -> LabelSet:
        return self._top

    @property
    def universe(self) -> tuple[Label, ...]:
        """Every label, sorted (bit ``i`` of a mask is ``universe[i]``)."""
        return self._labels

    @property
    def height(self) -> int:
        """Length of the longest chain bottom < ... < top."""
        return len(self._labels) + 1

    def __len__(self) -> int:
        return len(self._labels)

    def __contains__(self, label: object) -> bool:
        return label in self._bits

    def contains(self, labels: Iterable[Label]) -> bool:
        """``labels`` is an element of this lattice (a subset of top)."""
        return LabelSet(labels).leq(self._top)

    def _element(self, labels: Iterable[Label]) -> LabelSet:
        value = LabelSet(labels)
        if not value.leq(self._top):
            missing = ", ".join(label.name for label in (value - self._top).sorted())
            raise ModelError(f"labels outside the lattice: {missing}")
        return value

    def join(self, *values: Iterable[Label]) -> LabelSet:
        """Least upper bound (union); the join of nothing is bottom."""
        return EMPTY.join(*(self._element(value) for value in values))

    def meet(self, *values: Iterable[Label]) -> LabelSet:
        """Greatest lower bound (intersection); the meet of nothing is top."""
        if not values:
            return self._top
        return self._top.meet(*(self._element(value) for value in values))

    def leq(self, a: Iterable[Label], b: Iterable[Label]) -> bool:
        """``a`` is below or equal to ``b``."""
        return self._element(a).leq(self._element(b))

    def update(self, old: Iterable[Label], new: Iterable[Label]) -> tuple[LabelSet, bool]:
        """The monotone update (``old`` joined with ``new``) and whether it differs from ``old``."""
        before = self._element(old)
        after = before.join(self._element(new))
        return after, after != before

    # -- bit masks --------------------------------------------------------------

    def mask_of(self, label: Label) -> int:
        try:
            return self._bits[label]
        except (KeyError, TypeError):
            raise ModelError(f"{short_repr(label)} is not a label of this lattice") from None

    def encode(self, labels: Iterable[Label]) -> int:
        mask = 0
        for label in LabelSet(labels):
            bit = self._bits.get(label)
            if bit is None:
                raise ModelError(f"label {label.name!r} is not part of this lattice")
            mask |= bit
        return mask

    def decode(self, mask: Any) -> LabelSet:
        cached = self._decoded.get(mask) if isinstance(mask, int) and not isinstance(mask, bool) else None
        if cached is not None:
            return cached
        if isinstance(mask, bool) or not isinstance(mask, int) or mask < 0 or mask & ~self._top_mask:
            raise ModelError(f"{short_repr(mask)} is not a mask of this lattice")
        labels = []
        remaining = mask
        while remaining:
            low = remaining & -remaining
            labels.append(self._labels[low.bit_length() - 1])
            remaining ^= low
        value = LabelSet(labels)
        if len(self._decoded) < _DECODE_CACHE_LIMIT:
            self._decoded[mask] = value
        return value
