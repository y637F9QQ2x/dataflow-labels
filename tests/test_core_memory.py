"""CFG reachability, pointer-base resolution and call-graph ranking (core/memory.py)."""

from __future__ import annotations

import random

import pytest

from dataflow_labels.core import memory
from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.memory import (
    Reachability,
    global_name,
    object_text,
    rank_by_proximity,
    reachable_functions,
    resolve_bases,
)

# ---------------------------------------------------------------- reachability


def test_straight_line_and_self():
    reach = Reachability([(0, 5)], [[]])
    assert reach.exact
    assert reach.reaches(0, 4) and reach.reaches(1, 2)
    assert not reach.reaches(3, 1) and not reach.reaches(2, 2)


def test_branches_and_loops():
    # 0: entry -> 1, 2;  1 -> 3;  2 -> 3;  3 -> 1 (loop through 1 and 3)
    reach = Reachability([(0, 2), (2, 4), (4, 6), (6, 8)], [[1, 2], [3], [3], [1]])
    assert reach.reaches(0, 3) and reach.reaches(0, 5) and reach.reaches(0, 7)
    assert not reach.reaches(2, 4)  # sibling branches: block 1 never leads to block 2
    assert reach.reaches(4, 2)  # block 2 -> 3 -> 1 (the loop)
    assert reach.reaches(6, 2)  # back through the loop
    assert reach.reaches(3, 2)  # the loop brings block 1 back to itself
    assert not reach.reaches(5, 4)  # block 2 is not in a loop
    assert reach.block_of(5) == 2 and reach.block_of(100) is None


def test_blocks_are_sorted_by_start():
    reach = Reachability([(4, 6), (0, 4)], [[], [0]])
    assert reach.block_of(5) == 1 and reach.reaches(1, 5) and not reach.reaches(5, 1)


@pytest.mark.parametrize(
    ("blocks", "successors"),
    [
        (None, None),
        ([], []),
        ([(0, 4), (2, 6)], [[], []]),  # overlapping
        ([(3, 3)], [[]]),  # empty block
        ([(-1, 2)], [[]]),
    ],
)
def test_unusable_blocks_are_flow_insensitive(blocks, successors):
    reach = Reachability(blocks, successors)
    assert not reach.exact
    assert reach.reaches(5, 1) and reach.reaches(1, 5) and not reach.reaches(3, 3)
    assert reach.block_of(1) is None


def test_reachability_validation():
    with pytest.raises(ModelError):
        Reachability([(0, 1)], [[], []])
    with pytest.raises(ModelError):
        Reachability([("a", 2)], [[]])
    with pytest.raises(ModelError):
        Reachability([(True, 2)], [[]])
    ignored = Reachability([(0, 2), (2, 4)], [[5, True, -1, "x"], []])
    assert ignored.exact and not ignored.reaches(1, 3)
    assert Reachability([(0, 2)]).reaches(0, 1)


def test_instructions_outside_every_block():
    reach = Reachability([(0, 2), (4, 6)], [[1], []])
    assert reach.block_of(3) is None
    assert reach.reaches(3, 1) and not reach.reaches(3, 3)


def test_too_many_blocks(monkeypatch):
    monkeypatch.setattr(memory, "MAX_BLOCKS", 2)
    assert not Reachability([(0, 1), (1, 2), (2, 3)], [[], [], []]).exact


def test_reachability_matches_brute_force_on_random_graphs():
    rng = random.Random(42)
    for _ in range(200):
        count = rng.randint(1, 8)
        sizes = [rng.randint(1, 3) for _ in range(count)]
        blocks, start = [], 0
        for size in sizes:
            blocks.append((start, start + size))
            start += size
        successors = [rng.sample(range(count), rng.randint(0, min(3, count))) for _ in range(count)]
        reach = Reachability(blocks, successors)
        # Brute force: instruction-level graph.
        edges = {}
        for block, (first, end) in enumerate(blocks):
            for index in range(first, end - 1):
                edges[index] = {index + 1}
            edges[end - 1] = {blocks[target][0] for target in successors[block]}
        for source in range(start):
            seen, stack = set(), list(edges.get(source, ()))
            while stack:
                node = stack.pop()
                if node not in seen:
                    seen.add(node)
                    stack.extend(edges.get(node, ()))
            for target in range(start):
                assert reach.reaches(source, target) == (target in seen), (blocks, successors, source, target)


# --------------------------------------------------------------- pointer bases


def test_bases_follow_copies_arithmetic_and_phis():
    atoms = {
        "p": [],  # a root (a parameter)
        "q": [("var", "p")],  # q = p + 8
        "r": [("var", "q"), ("var", "r2")],  # r = phi(q, r2)
        "r2": [("var", "r")],  # r2 = r + 1 (a loop)
        "s": [("local", "buf")],  # s = &buf
        "g": [("global", 0x404000)],
        "mix": [("var", "s"), ("var", "g")],
        "self": [("var", "self")],
    }
    bases = resolve_bases(atoms)
    assert bases["p"] == {("root", "p")}
    assert bases["q"] == bases["r"] == bases["r2"] == {("root", "p")}
    assert bases["s"] == {("local", "buf")} and bases["g"] == {("global", 0x404000)}
    assert bases["mix"] == {("local", "buf"), ("global", 0x404000)}
    assert bases["self"] == {("root", "self")}
    assert resolve_bases({"x": [("var", "unknown")]})["unknown"] == {("root", "unknown")}


def test_too_many_bases_means_unknown():
    atoms = {f"v{i}": [("local", f"l{i}")] for i in range(5)}
    atoms["all"] = [("var", f"v{i}") for i in range(5)]
    atoms["user"] = [("var", "all")]
    bases = resolve_bases(atoms, max_bases=3)
    assert bases["all"] == frozenset() and bases["user"] == frozenset()
    assert bases["v0"] == {("local", "l0")}


def test_bases_validation():
    with pytest.raises(ModelError):
        resolve_bases({"x": ["local"]})
    with pytest.raises(ModelError):
        resolve_bases({"x": [("heap", 1)]})


@pytest.mark.parametrize(
    "atoms",
    [{"x": [("var", ["unhashable"])]}, {"x": [("local", {"a": 1})]}, {"x": 5}, {"x": None}],
)
def test_malformed_bases_raise_model_errors(atoms):
    with pytest.raises(ModelError):
        resolve_bases(atoms)


@pytest.mark.parametrize(
    ("blocks", "successors"),
    [
        ([()], None),
        ([(1,)], None),
        ([(0, 1, 2)], None),
        ([("a", 2), (1, 3)], None),
        ([(1, 2), (0, None)], None),
        ([(0, 1)], [5]),
        ([5], None),
        (5, None),
        ([(0, 1)], 7),
    ],
)
def test_malformed_blocks_raise_model_errors(blocks, successors):
    with pytest.raises(ModelError):
        Reachability(blocks, successors)


def test_object_names():
    assert object_text(("root", "buf#1")) == "*buf#1"
    assert object_text(("root", "key"), display="p#0") == "*p#0"
    assert object_text(("local", "var_108")) == "var_108"
    assert object_text(("global", 0x404000)) == "[0x404000]" and object_text(("global", "g")) == "[g]"
    assert global_name(0x404000) == "<global 0x404000>"
    with pytest.raises(ModelError):
        object_text(("heap", 1))


# ------------------------------------------------------------------- call graph


def test_reachable_functions():
    edges = {1: [2, 3], 2: [4], 3: [4], 4: [1], 5: [6]}
    assert reachable_functions(edges, [1]) == [1, 2, 3, 4]
    assert reachable_functions(edges, [5, 2]) == [2, 5, 4, 6, 1, 3]
    assert reachable_functions(edges, [1], limit=2) == [1, 2]
    assert reachable_functions(edges, []) == []


def test_rank_by_proximity():
    functions = [1, 2, 3, 4, 5, 6]
    edges = {1: [2], 2: [3], 4: [3], 6: [99]}  # 99 is not a function
    ranked = rank_by_proximity(functions, edges, [3])
    assert ranked[0] == 3 and set(ranked[1:3]) == {2, 4} and ranked[3] == 1 and ranked[4:] == [5, 6]
    assert rank_by_proximity(functions, edges, []) == functions
    assert rank_by_proximity([2, 1], {7: [1]}, [1]) == [1, 2]


def test_block_level_reachability():
    reach = Reachability([(0, 2), (2, 4), (4, 6), (6, 8)], [[1, 2], [3], [3], [1]])
    assert reach.block_reaches(0, 3) and reach.block_reaches(3, 1) and reach.block_reaches(1, 1)
    assert not reach.block_reaches(1, 2) and not reach.block_reaches(2, 2) and not reach.block_reaches(3, 0)
    assert not reach.block_reaches(0, 9) and not reach.block_reaches(-1, 0)
    assert Reachability().block_reaches(5, 7)  # flow-insensitive: everything may reach everything
    assert not reach.degraded


def _ring(count: int, size: int = 2) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """``count`` blocks in one loop (a flattened control flow): every block reaches every block."""
    blocks = [(index * size, (index + 1) * size) for index in range(count)]
    successors = [[(index + 1) % count] for index in range(count)]
    return blocks, successors


def test_reachability_work_is_bounded_on_a_large_loop(monkeypatch):
    """Each search of a 5000-block ring caches 5000 blocks; the budget stops the searches, never the answers."""
    monkeypatch.setattr(memory, "MAX_REACH_ENTRIES", 20_000)
    blocks, successors = _ring(5000)
    reach = Reachability(blocks, successors)
    answers = []
    for block in range(5000):
        source, target = blocks[block][0], blocks[(block + 2500) % 5000][0]
        answers.append((reach.exact, reach.reaches(source, target), reach.reaches(target, source)))
        cached = sum(len(value) for value in reach._cache.values())
        assert cached <= 20_000 and reach._spent <= 20_000
    assert reach.degraded and not reach.exact and reach._cache == {}
    # Before the budget ran out the answers were exact (a ring reaches everything); after it, flow-insensitive.
    assert all(forward and backward for _, forward, backward in answers)
    exact_answers = sum(1 for exact, _, _ in answers if exact)
    assert 0 < exact_answers < 5000
    assert reach.reaches(1, 1) is False and reach.reaches(0, 1) and reach.block_reaches(3, 3)
    assert reach.block_of(0) is None


def test_reachability_budget_keeps_answers_sound_on_random_graphs(monkeypatch):
    """Answers given before degradation match the exact ones; afterwards they are the flow-insensitive ones.

    Flow-insensitively every instruction reaches every other one (as for a
    function with more than MAX_BLOCKS blocks), so no flow between distinct
    instructions is lost.
    """
    rng = random.Random(3)
    for _ in range(100):
        count = rng.randint(2, 12)
        blocks = [(2 * index, 2 * index + 2) for index in range(count)]
        successors = [rng.sample(range(count), rng.randint(0, min(3, count))) for _ in range(count)]
        monkeypatch.setattr(memory, "MAX_REACH_ENTRIES", 10**9)
        oracle = Reachability(blocks, successors)
        truth = {(s, t): oracle.reaches(s, t) for s in range(2 * count) for t in range(2 * count)}
        monkeypatch.setattr(memory, "MAX_REACH_ENTRIES", rng.randint(0, 3 * count))
        reach = Reachability(blocks, successors)
        for (source, target), expected in truth.items():
            exact = reach.exact
            answer = reach.reaches(source, target)
            if exact and reach.exact:
                assert answer == expected, (blocks, successors, source, target)
            else:
                assert answer == (source != target)
        assert reach.degraded == (not reach.exact)


def test_block_reaches_after_the_budget(monkeypatch):
    monkeypatch.setattr(memory, "MAX_REACH_ENTRIES", 0)
    reach = Reachability([(0, 2), (2, 4)], [[1], []])
    assert reach.exact
    assert reach.block_reaches(1, 0)  # the search would exceed the budget: flow-insensitive answer
    assert reach.degraded and not reach.exact and reach.block_reaches(0, 1)
