"""The label lattice: laws, bit-mask encoding and error handling."""

from __future__ import annotations

import itertools
import random

import pytest

from dataflow_labels.core import lattice as lattice_module
from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.lattice import LabelLattice
from dataflow_labels.core.models import EMPTY, Label, LabelSet

UNIVERSE = [Label(name, color) for name, color in [("net", "red"), ("file", "blue"), ("env", "green"), ("argv", "cyan"), ("cli", "orange"), ("db", "#102030")]]


@pytest.fixture
def lattice() -> LabelLattice:
    return LabelLattice(reversed(UNIVERSE))


def all_elements() -> list[LabelSet]:
    return [LabelSet(combo) for size in range(len(UNIVERSE) + 1) for combo in itertools.combinations(UNIVERSE, size)]


def test_structure(lattice):
    assert lattice.universe == tuple(sorted(UNIVERSE))
    assert lattice.bottom == EMPTY
    assert lattice.top == set(UNIVERSE)
    assert lattice.height == len(UNIVERSE) + 1
    assert len(lattice) == len(UNIVERSE)
    assert UNIVERSE[0] in lattice and Label("other") not in lattice and "net" not in lattice
    assert lattice.contains(UNIVERSE[:2]) and not lattice.contains([Label("other")])
    empty = LabelLattice()
    assert empty.top == EMPTY == empty.bottom and empty.height == 1 and empty.decode(0) == EMPTY


def test_join_meet_leq_update(lattice):
    a, b = LabelSet(UNIVERSE[:2]), LabelSet(UNIVERSE[1:3])
    assert lattice.join() == EMPTY
    assert lattice.join(a, b) == set(UNIVERSE[:3])
    assert lattice.meet() == lattice.top
    assert lattice.meet(a, b) == {UNIVERSE[1]}
    assert lattice.leq(EMPTY, a) and lattice.leq(a, a) and not lattice.leq(a, b)
    joined, changed = lattice.update(a, b)
    assert joined == set(UNIVERSE[:3]) and changed
    same, unchanged = lattice.update(joined, a)
    assert same == joined and not unchanged


def test_elements_outside_the_lattice_are_rejected(lattice):
    outsider = [Label("outsider")]
    for call in (
        lambda: lattice.join(outsider),
        lambda: lattice.meet(outsider),
        lambda: lattice.leq(outsider, UNIVERSE),
        lambda: lattice.update(EMPTY, outsider),
        lambda: lattice.encode(outsider),
        lambda: lattice.mask_of(Label("outsider")),
        lambda: lattice.mask_of("net"),
        lambda: lattice.mask_of([1]),
    ):
        with pytest.raises(ModelError):
            call()


def test_encode_decode_is_a_bijection(lattice):
    seen = {}
    for element in all_elements():
        mask = lattice.encode(element)
        assert 0 <= mask < 1 << len(UNIVERSE)
        assert lattice.decode(mask) == element
        assert lattice.decode(mask) is lattice.decode(mask)  # cached
        seen[mask] = element
    assert len(seen) == 2 ** len(UNIVERSE)
    for label in UNIVERSE:
        assert lattice.encode([label]) == lattice.mask_of(label)
    # bit i is the i-th label in sorted order
    assert [lattice.mask_of(label) for label in lattice.universe] == [1 << i for i in range(len(UNIVERSE))]


@pytest.mark.parametrize("mask", [-1, 1 << 6, 1 << 60, True, 1.0, "1", None])
def test_decode_rejects_foreign_masks(lattice, mask):
    with pytest.raises(ModelError):
        lattice.decode(mask)


def test_label_limit_and_arguments():
    with pytest.raises(ModelError):
        LabelLattice(UNIVERSE, max_labels=5)
    LabelLattice(UNIVERSE, max_labels=6)
    for bad in (-1, True, 2.0, "8"):
        with pytest.raises(ModelError):
            LabelLattice(UNIVERSE, max_labels=bad)
    with pytest.raises(ModelError):
        LabelLattice(["net"])


def test_decode_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(lattice_module, "_DECODE_CACHE_LIMIT", 3)
    lattice = LabelLattice(UNIVERSE)
    for mask in range(1, 10):
        assert lattice.decode(mask) == lattice.decode(mask)
    assert len(lattice._decoded) == 3


def test_lattice_laws_hold_for_random_elements(lattice):
    """Powerset-lattice axioms (commutativity, associativity, idempotence,
    absorption, identities, partial order, least upper bound)."""
    rng = random.Random(42)
    elements = all_elements()
    bottom, top = lattice.bottom, lattice.top
    for _ in range(2000):
        a, b, c = (rng.choice(elements) for _ in range(3))
        assert lattice.join(a, b) == lattice.join(b, a)
        assert lattice.meet(a, b) == lattice.meet(b, a)
        assert lattice.join(a, lattice.join(b, c)) == lattice.join(lattice.join(a, b), c)
        assert lattice.meet(a, lattice.meet(b, c)) == lattice.meet(lattice.meet(a, b), c)
        assert lattice.join(a, a) == a and lattice.meet(a, a) == a
        assert lattice.join(a, lattice.meet(a, b)) == a
        assert lattice.meet(a, lattice.join(a, b)) == a
        assert lattice.join(a, bottom) == a and lattice.meet(a, top) == a
        assert lattice.join(a, top) == top and lattice.meet(a, bottom) == bottom
        assert lattice.leq(a, a)
        if lattice.leq(a, b) and lattice.leq(b, a):
            assert a == b
        if lattice.leq(a, b) and lattice.leq(b, c):
            assert lattice.leq(a, c)
        upper = lattice.join(a, b)
        assert lattice.leq(a, upper) and lattice.leq(b, upper)
        if lattice.leq(a, c) and lattice.leq(b, c):
            assert lattice.leq(upper, c)
        updated, changed = lattice.update(a, b)
        assert lattice.leq(a, updated)  # monotone: nothing is ever removed
        assert changed == (updated != a)
        assert lattice.encode(lattice.join(a, b)) == lattice.encode(a) | lattice.encode(b)
        assert lattice.encode(lattice.meet(a, b)) == lattice.encode(a) & lattice.encode(b)
