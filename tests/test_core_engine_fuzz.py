"""Seeded random SSA programs checked against independent oracles.

* Intraprocedural programs: the result must equal plain graph reachability
  (a variable gets exactly the initial labels of every variable that reaches it).
* Interprocedural programs: the result must equal a naive round-robin solver of
  the same context-sensitive equations, and must be contained in a
  context-insensitive reachability over-approximation.
* Budget cut-offs only ever lose labels; widening (fewer contexts) only ever
  adds labels; more sources never remove labels; input order never matters.
* Malformed engine inputs only ever raise ModelError.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import pytest

from dataflow_labels.core.engine import Budget, PropagationEngine
from dataflow_labels.core.errors import ModelError
from dataflow_labels.core.models import (
    EMPTY,
    CallSite,
    Flow,
    FunctionInfo,
    Kind,
    Label,
    LabelSet,
    SSADef,
    SSAVar,
)

LABELS = [Label(f"l{i}", "red") for i in range(5)]
JOIN = (Kind.ASSIGN, Kind.PHI, Kind.LOAD, Kind.STORE)
UNLIMITED = Budget(max_contexts=4096)


@dataclass
class RandomProgram:
    defs: dict[SSAVar, SSADef] = field(default_factory=dict)
    initial: dict[SSAVar, LabelSet] = field(default_factory=dict)
    functions: list[FunctionInfo] = field(default_factory=list)
    sites: list[CallSite] = field(default_factory=list)
    flows: list[Flow] = field(default_factory=list)

    def engine(self, **kwargs) -> PropagationEngine:
        kwargs.setdefault("budget", UNLIMITED)
        return PropagationEngine(
            self.defs, self.initial, functions=self.functions, call_sites=self.sites, flows=self.flows, **kwargs
        )


def random_program(rng: random.Random, *, interprocedural: bool, max_functions: int = 3, max_vars: int = 10) -> RandomProgram:
    program = RandomProgram()
    funcs = [0x1000 * (i + 1) for i in range(rng.randint(1, max_functions))]
    for func in funcs:
        count = rng.randint(1, max_vars)
        variables = [SSAVar(func, f"v{i}", rng.randint(0, 2)) for i in range(count)]
        param_count = rng.randint(0, min(2, count))
        for index, var in enumerate(variables[:param_count]):
            program.defs[var] = SSADef(var, Kind.PARAM, index=index)
        for var in variables[param_count:]:
            choice = rng.random()
            operands = rng.sample(variables, rng.randint(0, min(3, count)))
            if choice < 0.15:
                continue  # no definition: a leaf
            if choice < 0.25:
                program.defs[var] = SSADef(var, Kind.CONST)
            elif choice < 0.7 or not operands:
                program.defs[var] = SSADef(var, rng.choice(JOIN), operands)
            else:
                targets = [None, 0xDEAD] + (funcs if interprocedural else [])
                callee = rng.choice(targets)
                args = [rng.sample(variables, rng.randint(0, min(2, count))) for _ in range(rng.randint(0, 3))]
                extra = operands if rng.random() < 0.3 else []
                program.defs[var] = SSADef(var, Kind.CALL, extra, callee=callee, args=args, address=rng.randrange(1 << 20))
        for var in rng.sample(variables, rng.randint(0, min(3, count))):
            program.initial[var] = LabelSet(rng.sample(LABELS, rng.randint(1, 2)))
        returns = rng.sample(variables, rng.randint(0, min(2, count)))
        if interprocedural or rng.random() < 0.5:
            program.functions.append(FunctionInfo(func, f"f{func:x}", returns))
        for _ in range(rng.randint(0, 2)):
            callee = rng.choice([None, 0xDEAD] + (funcs if interprocedural else []))
            args = [rng.sample(variables, rng.randint(0, min(2, count))) for _ in range(rng.randint(0, 3))]
            program.sites.append(CallSite(func, rng.randrange(1 << 20), callee, "", args))
        for _ in range(rng.randint(0, 2)):
            program.flows.append(Flow(rng.choice(variables), rng.choice(variables)))
    return program


def all_vars(program: RandomProgram) -> set[SSAVar]:
    result: set[SSAVar] = set(program.initial)
    for var, definition in program.defs.items():
        result.add(var)
        result.update(definition.operands)
        for group in definition.args:
            result.update(group)
    for flow in program.flows:
        result.update((flow.src, flow.dst))
    for site in program.sites:
        for group in site.args:
            result.update(group)
    for info in program.functions:
        result.update(info.returns)
    return result


def reachability(program: RandomProgram, edges: dict[SSAVar, set[SSAVar]]) -> dict[SSAVar, LabelSet]:
    """labels(v) = union of initial(u) over every u with a path u -> v."""
    result = {}
    reverse: dict[SSAVar, set[SSAVar]] = {}
    for src, targets in edges.items():
        for dst in targets:
            reverse.setdefault(dst, set()).add(src)
    for var in all_vars(program):
        seen = {var}
        queue = deque([var])
        while queue:
            node = queue.popleft()
            for pred in reverse.get(node, ()):
                if pred not in seen:
                    seen.add(pred)
                    queue.append(pred)
        result[var] = EMPTY.join(*(program.initial.get(node, EMPTY) for node in seen))
    return result


def intraprocedural_oracle(program: RandomProgram, propagate_unknown: bool) -> dict[SSAVar, LabelSet]:
    edges: dict[SSAVar, set[SSAVar]] = {}
    for var, definition in program.defs.items():
        if definition.kind in JOIN or (definition.kind is Kind.CALL and propagate_unknown):
            sources = set(definition.operands)
            for group in definition.args:
                sources.update(group)
            for src in sources:
                edges.setdefault(src, set()).add(var)
    for flow in program.flows:
        edges.setdefault(flow.src, set()).add(flow.dst)
    return reachability(program, edges)


def insensitive_oracle(program: RandomProgram) -> dict[SSAVar, LabelSet]:
    """Context-insensitive over-approximation of the interprocedural semantics."""
    analyzable = {info.address: info for info in program.functions}
    params: dict[int, dict[int, list[SSAVar]]] = {}
    for var, definition in program.defs.items():
        if definition.kind is Kind.PARAM:
            params.setdefault(var.func, {}).setdefault(definition.index, []).append(var)
    edges: dict[SSAVar, set[SSAVar]] = {}

    def edge(src: SSAVar, dst: SSAVar) -> None:
        edges.setdefault(src, set()).add(dst)

    def call(callee, args, flat, outputs):
        if callee in analyzable:
            for position, group in enumerate(args):
                for formal in params.get(callee, {}).get(position, ()):
                    for actual in group:
                        edge(actual, formal)
                        edge(formal, actual)
            for output in outputs:
                for ret in analyzable[callee].returns:
                    edge(ret, output)
        else:
            for output in outputs:
                for src in flat:
                    edge(src, output)

    for var, definition in program.defs.items():
        if definition.kind in JOIN:
            for src in definition.operands:
                edge(src, var)
        elif definition.kind is Kind.CALL:
            flat = set(definition.operands) | {x for group in definition.args for x in group}
            call(definition.callee, definition.args, flat, [var])
    for site in program.sites:
        call(site.callee, site.args, {x for group in site.args for x in group}, [])
    for flow in program.flows:
        edge(flow.src, flow.dst)
    return reachability(program, edges)


def reference_solver(program: RandomProgram, propagate_unknown: bool = True) -> dict[SSAVar, LabelSet]:
    """Round-robin Kleene iteration of the context-sensitive equations (no worklists, no widening)."""
    analyzable = {info.address: info for info in program.functions}
    variables = all_vars(program)
    by_func: dict[int, list[SSAVar]] = {}
    for var in variables:
        by_func.setdefault(var.func, []).append(var)
    funcs = set(by_func) | {site.func for site in program.sites} | set(analyzable)
    params: dict[int, dict[int, list[SSAVar]]] = {}
    for var, definition in program.defs.items():
        if definition.kind is Kind.PARAM:
            params.setdefault(var.func, {}).setdefault(definition.index, []).append(var)
    calls: dict[int, list[tuple]] = {}
    for var, definition in program.defs.items():
        if definition.kind is Kind.CALL:
            flat = set(definition.operands) | {x for group in definition.args for x in group}
            calls.setdefault(var.func, []).append((definition.callee, definition.args, flat, var))
    for site in program.sites:
        calls.setdefault(site.func, []).append((site.callee, site.args, {x for g in site.args for x in g}, None))
    flow_in: dict[SSAVar, list[SSAVar]] = {}
    for flow in program.flows:
        flow_in.setdefault(flow.dst, []).append(flow.src)

    entries: dict[tuple, dict] = {}

    def entry(func: int, key: tuple) -> dict:
        if (func, key) not in entries:
            entries[(func, key)] = {
                "values": {var: program.initial.get(var, EMPTY) for var in by_func.get(func, [])},
                "params": dict(key),
            }
        return entries[(func, key)]

    def join(items) -> LabelSet:
        return EMPTY.join(*items)

    for func in funcs:
        entry(func, ())
    changed = True
    while changed:
        changed = False
        count = len(entries)
        for (func, key) in sorted(entries, key=repr):
            state = entries[(func, key)]
            values = state["values"]
            new = dict(values)
            outputs: dict[SSAVar, LabelSet] = {}
            for callee, args, flat, output in calls.get(func, []):
                if callee in analyzable:
                    callee_params = params.get(callee, {})
                    context = []
                    for position, group in enumerate(args):
                        if position in callee_params:
                            mask = join(values[x] for x in group)
                            if mask:
                                context.append((position, mask))
                    target = entry(callee, tuple(sorted(context, key=lambda item: item[0])))
                    ret = join(target["values"][r] for r in analyzable[callee].returns)
                    for position, group in enumerate(args):
                        out = join(target["values"][p] for p in callee_params.get(position, ()))
                        for x in group:
                            new[x] = new[x].join(out)
                else:
                    ret = join(values[x] for x in flat) if propagate_unknown else EMPTY
                if output is not None:
                    outputs[output] = outputs.get(output, EMPTY).join(ret)
            for var in by_func.get(func, []):
                value = program.initial.get(var, EMPTY)
                definition = program.defs.get(var)
                if definition is not None:
                    if definition.kind in JOIN:
                        value = value.join(*(values[o] for o in definition.operands))
                    elif definition.kind is Kind.PARAM:
                        value = value.join(state["params"].get(definition.index, EMPTY))
                    elif definition.kind is Kind.CALL:
                        value = value.join(outputs.get(var, EMPTY))
                value = value.join(*(values[s] for s in flow_in.get(var, ())))
                new[var] = new[var].join(value)
            if new != values:
                state["values"] = new
                changed = True
        if len(entries) != count:
            changed = True
    result = {var: EMPTY for var in variables}
    for (func, _), state in entries.items():
        for var, value in state["values"].items():
            result[var] = result[var].join(value)
    return result


# ---------------------------------------------------------------------- tests


def test_intraprocedural_equals_reachability():
    rng = random.Random(42)
    for iteration in range(2000):
        program = random_program(rng, interprocedural=False)
        policy = rng.choice(["propagate", "drop"])
        result = program.engine(unknown_calls=policy).propagate()
        expected = intraprocedural_oracle(program, policy == "propagate")
        assert result == expected, iteration


def test_interprocedural_equals_reference_and_is_bounded_by_insensitive_oracle():
    rng = random.Random(42)
    for iteration in range(2000):
        program = random_program(rng, interprocedural=True)
        engine = program.engine()
        result = engine.propagate()
        assert engine.stats.complete, iteration
        assert result == reference_solver(program), iteration
        upper = insensitive_oracle(program)
        for var, labels in result.items():
            assert labels.leq(upper[var]), (iteration, var)
            assert program.initial.get(var, EMPTY).leq(labels), (iteration, var)


def test_drop_policy_matches_reference():
    rng = random.Random(42)
    for iteration in range(500):
        program = random_program(rng, interprocedural=True)
        result = program.engine(unknown_calls="drop").propagate()
        assert result == reference_solver(program, propagate_unknown=False), iteration


def test_budget_cutoff_only_loses_labels():
    rng = random.Random(42)
    for iteration in range(800):
        program = random_program(rng, interprocedural=True, max_vars=14)
        full = program.engine().propagate()
        limit = rng.randint(1, 40)
        engine = program.engine(budget=Budget(max_iterations=limit, max_contexts=4096))
        partial = engine.propagate()
        assert set(partial) == set(full)
        for var in full:
            assert partial[var].leq(full[var]), (iteration, var)
            assert program.initial.get(var, EMPTY).leq(partial[var])
        if not engine.stats.complete:
            assert engine.stats.reason == "max_iterations" and engine.stats.iterations == limit
        else:
            assert partial == full


def test_fewer_contexts_only_add_labels():
    rng = random.Random(42)
    for iteration in range(800):
        program = random_program(rng, interprocedural=True)
        precise = program.engine().propagate()
        for contexts in (1, 2):
            coarse = program.engine(budget=Budget(max_contexts=contexts)).propagate()
            upper = insensitive_oracle(program)
            for var in precise:
                assert precise[var].leq(coarse[var]), (iteration, contexts, var)
                assert coarse[var].leq(upper[var]), (iteration, contexts, var)


def test_more_sources_never_remove_labels():
    rng = random.Random(42)
    for iteration in range(1000):
        program = random_program(rng, interprocedural=True)
        before = program.engine().propagate()
        variables = sorted(all_vars(program))
        extra = rng.choice(variables)
        program.initial[extra] = program.initial.get(extra, EMPTY).join([rng.choice(LABELS)])
        after = program.engine().propagate()
        for var in before:
            assert before[var].leq(after[var]), (iteration, var)


def test_input_order_never_matters():
    rng = random.Random(42)
    for iteration in range(500):
        program = random_program(rng, interprocedural=True)
        engine = program.engine()
        expected = list(engine.propagate().items())
        shuffled = RandomProgram(
            defs=dict(rng.sample(list(program.defs.items()), len(program.defs))),
            initial=dict(rng.sample(list(program.initial.items()), len(program.initial))),
            functions=rng.sample(program.functions, len(program.functions)),
            sites=rng.sample(program.sites, len(program.sites)),
            flows=rng.sample(program.flows, len(program.flows)),
        )
        other = shuffled.engine()
        assert list(other.propagate().items()) == expected, iteration
        assert other.stats == engine.stats and other.summaries == engine.summaries, iteration


def test_large_random_program_terminates_quickly():
    rng = random.Random(42)
    program = random_program(rng, interprocedural=True, max_functions=40, max_vars=60)
    engine = program.engine(budget=Budget())
    result = engine.propagate()
    assert engine.stats.complete
    assert len(result) == len(all_vars(program))


JUNK = [None, True, 0, -1, 1.5, "", "x", b"x", [], [None], {}, {"a": 1}, object(), LABELS[0], Kind.CALL]


@pytest.mark.parametrize("seed", [42])
def test_malformed_engine_inputs_only_raise_model_errors(seed):
    rng = random.Random(seed)
    good = random_program(rng, interprocedural=True)
    for _ in range(2000):
        kwargs = {
            "functions": good.functions,
            "call_sites": good.sites,
            "flows": good.flows,
        }
        defs, initial = good.defs, good.initial
        target = rng.randrange(6)
        bad = rng.choice(JUNK)
        if target == 0:
            defs = bad
        elif target == 1:
            initial = bad
        elif target == 2:
            kwargs["functions"] = bad
        elif target == 3:
            kwargs["call_sites"] = bad if rng.random() < 0.5 else [bad]
        elif target == 4:
            kwargs["flows"] = bad if rng.random() < 0.5 else [bad]
        else:
            initial = {rng.choice(list(all_vars(good))): bad}
        try:
            PropagationEngine(defs, initial, **kwargs).propagate()
        except ModelError:
            pass
