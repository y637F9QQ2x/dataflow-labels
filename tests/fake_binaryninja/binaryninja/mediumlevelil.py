"""Fake MLIL SSA objects and builders.

The objects expose the attribute surface the adapter reads from the real
``binaryninja.mediumlevelil`` classes: ``operation`` (with ``.name``),
``address``, ``instr_index``, ``operands`` and the named operands (``dest``,
``src``, ``prev``, ``high``, ``low``, ``output``, ``output_dest_memory``,
``params``, ``src_memory``, ``dest_memory``, ``constant``, ``intrinsic``).
A call's ``output`` is the list of ``SSAVariable`` it defines, like
``MediumLevelILCallSsa.output``.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Iterable, Iterator

from .enums import MediumLevelILOperation

__all__ = [
    "ILIntrinsic",
    "MediumLevelILBasicBlock",
    "MediumLevelILFunction",
    "MediumLevelILInstruction",
    "ParameterVariables",
    "SSAVariable",
    "Variable",
]

_identifiers = itertools.count(1)


class Variable:
    """A function variable (``name``, ``identifier`` and, when given, ``type``)."""

    def __init__(self, name: Any, identifier: int | None = None, type: Any = None) -> None:
        self.name = name
        self.identifier = next(_identifiers) if identifier is None else identifier
        if type is not None:
            self.type = type

    def __repr__(self) -> str:
        return f"<var {self.name}>"

    def __str__(self) -> str:
        return str(self.name)


class SSAVariable:
    def __init__(self, var: Variable, version: int) -> None:
        self.var = var
        self.version = version

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SSAVariable) and other.var is self.var and other.version == self.version

    def __hash__(self) -> int:
        return hash((id(self.var), self.version))

    def __repr__(self) -> str:
        return f"<ssa {self.var.name}#{self.version}>"


class ParameterVariables(list):
    """``Function.parameter_vars``: iterable and indexable like the real class."""

    @property
    def vars(self) -> list[Variable]:
        return list(self)


class ILIntrinsic:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<intrinsic {self.name}>"


class MediumLevelILInstruction:
    def __init__(self, operation: Any, address: int = 0, **fields: Any) -> None:
        if isinstance(operation, str):
            operation = MediumLevelILOperation[operation]
        self.operation = operation
        self.address = address
        self.instr_index: int | None = None
        self.expr_index: int | None = None
        self._fields = dict(fields)
        for key, value in fields.items():
            setattr(self, key, value)

    @property
    def operands(self) -> list[Any]:
        return list(self._fields.values())

    def traverse(self, callback: Callable[[Any], Any]) -> Iterator[Any]:
        stack: list[Any] = [self]
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(reversed(node))
                continue
            if not isinstance(node, MediumLevelILInstruction):
                continue
            result = callback(node)
            if result is not None:
                yield result
            stack.extend(reversed(node.operands))

    def __repr__(self) -> str:
        inner = ", ".join(f"{key}={value!r}" for key, value in self._fields.items())
        return f"<{self.operation.name} @ {self.address:#x}: {inner}>"


class BasicBlockEdge:
    """Mirror of ``binaryninja.basicblock.BasicBlockEdge`` (only ``source``/``target``/``back_edge``)."""

    def __init__(self, source: "MediumLevelILBasicBlock", target: "MediumLevelILBasicBlock", back_edge: bool = False) -> None:
        self.source = source
        self.target = target
        self.back_edge = back_edge


class MediumLevelILBasicBlock:
    """A block of instructions ``[start, end)`` (instruction indices) with outgoing edges."""

    def __init__(self, instructions: Iterable[MediumLevelILInstruction], start: int = 0, end: int | None = None) -> None:
        self._instructions = list(instructions)
        self.start = start
        self.end = start + len(self._instructions) if end is None else end
        self.outgoing_edges: list[BasicBlockEdge] = []

    def __iter__(self) -> Iterator[MediumLevelILInstruction]:
        return iter(self._instructions)

    def __len__(self) -> int:
        return len(self._instructions)


class MediumLevelILFunction:
    """A function's MLIL; ``ssa_form`` reaches the SSA function.

    ``expose_instructions=False`` hides the ``instructions`` property (it then
    raises ``AttributeError``), so only basic-block iteration works.
    ``fail_after`` makes instruction iteration raise after that many items.
    ``blocks`` lists ``(start, end, successors)``: the instruction-index range
    of each basic block and the indices of the blocks it jumps to (default:
    one block holding every instruction).
    """

    def __init__(
        self,
        source_function: Any,
        instructions: Iterable[MediumLevelILInstruction] = (),
        *,
        ssa_form: MediumLevelILFunction | None = None,
        is_ssa: bool = False,
        expose_instructions: bool = True,
        fail_after: int | None = None,
        blocks: Any = None,
    ) -> None:
        self.source_function = source_function
        self.blocks = None if blocks is None else [(start, end, list(successors)) for start, end, successors in blocks]
        self._instructions = list(instructions)
        for index, instruction in enumerate(self._instructions):
            instruction.instr_index = index
        self._ssa_form = ssa_form
        self.is_ssa = is_ssa
        self.expose_instructions = expose_instructions
        self.fail_after = fail_after

    def _iterate(self) -> Iterator[MediumLevelILInstruction]:
        for count, instruction in enumerate(self._instructions):
            if self.fail_after is not None and count >= self.fail_after:
                raise RuntimeError("IL iteration failed")
            yield instruction

    @property
    def instructions(self) -> Iterator[MediumLevelILInstruction]:
        if not self.expose_instructions:
            raise AttributeError("instructions")
        return self._iterate()

    @property
    def ssa_form(self) -> MediumLevelILFunction | None:
        return self if self.is_ssa else self._ssa_form

    @property
    def basic_blocks(self) -> list[MediumLevelILBasicBlock]:
        if self.blocks is None:
            return [MediumLevelILBasicBlock(self._iterate())]
        instructions = list(self._iterate())
        result = [MediumLevelILBasicBlock(instructions[start:end], start, end) for start, end, _ in self.blocks]
        for block, (_, _, successors) in zip(result, self.blocks):
            block.outgoing_edges = [BasicBlockEdge(block, result[target], result[target].start <= block.start) for target in successors]
        return result

    def __iter__(self) -> Iterator[MediumLevelILBasicBlock]:
        return iter(self.basic_blocks)

    def __len__(self) -> int:
        return len(self._instructions)

    def __getitem__(self, index: int) -> MediumLevelILInstruction:
        return self._instructions[index]


# ----------------------------------------------------------------- builders


def ssa(var: Variable, version: int) -> SSAVariable:
    return SSAVariable(var, version)


def _expr(name: str, **fields: Any) -> MediumLevelILInstruction:
    return MediumLevelILInstruction(name, 0, **fields)


def var_ssa(src: SSAVariable) -> MediumLevelILInstruction:
    return _expr("MLIL_VAR_SSA", src=src)


def var_field(src: SSAVariable, offset: int) -> MediumLevelILInstruction:
    return _expr("MLIL_VAR_SSA_FIELD", src=src, offset=offset)


def var_aliased(src: SSAVariable) -> MediumLevelILInstruction:
    return _expr("MLIL_VAR_ALIASED", src=src)


def var_split(high: SSAVariable, low: SSAVariable) -> MediumLevelILInstruction:
    return _expr("MLIL_VAR_SPLIT_SSA", high=high, low=low)


def const(value: int) -> MediumLevelILInstruction:
    return _expr("MLIL_CONST", constant=value)


def const_ptr(value: int) -> MediumLevelILInstruction:
    return _expr("MLIL_CONST_PTR", constant=value)


def imported(value: int) -> MediumLevelILInstruction:
    return _expr("MLIL_IMPORT", constant=value)


def extern_ptr(value: int) -> MediumLevelILInstruction:
    return _expr("MLIL_EXTERN_PTR", constant=value, offset=0)


def float_const(value: float) -> MediumLevelILInstruction:
    return _expr("MLIL_FLOAT_CONST", constant=value)


def address_of(var: Variable) -> MediumLevelILInstruction:
    return _expr("MLIL_ADDRESS_OF", src=var)


def binary(name: str, left: Any, right: Any) -> MediumLevelILInstruction:
    return _expr(name, left=left, right=right)


def add(left: Any, right: Any) -> MediumLevelILInstruction:
    return binary("MLIL_ADD", left, right)


def unary(name: str, src: Any) -> MediumLevelILInstruction:
    return _expr(name, src=src)


def load(src: Any, memory: int) -> MediumLevelILInstruction:
    return _expr("MLIL_LOAD_SSA", src=src, src_memory=memory)


def load_struct(src: Any, offset: int, memory: int) -> MediumLevelILInstruction:
    return _expr("MLIL_LOAD_STRUCT_SSA", src=src, offset=offset, src_memory=memory)


def set_var(dest: SSAVariable, src: Any, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_SET_VAR_SSA", address, dest=dest, src=src)


def set_var_field(dest: SSAVariable, prev: SSAVariable, offset: int, src: Any, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_SET_VAR_SSA_FIELD", address, dest=dest, prev=prev, offset=offset, src=src)


def set_var_split(high: SSAVariable, low: SSAVariable, src: Any, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_SET_VAR_SPLIT_SSA", address, high=high, low=low, src=src)


def set_var_aliased(dest: SSAVariable, prev: SSAVariable, src: Any, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_SET_VAR_ALIASED", address, dest=dest, prev=prev, src=src)


def phi(dest: SSAVariable, sources: Iterable[SSAVariable], address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_VAR_PHI", address, dest=dest, src=list(sources))


def mem_phi(dest_memory: int, src_memory: Iterable[int], address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_MEM_PHI", address, dest_memory=dest_memory, src_memory=list(src_memory))


def call(
    output: Iterable[SSAVariable],
    dest: Any,
    params: Iterable[Any],
    *,
    address: int = 0,
    src_memory: int | None = 0,
    output_dest_memory: int | None = None,
    operation: str = "MLIL_CALL_SSA",
) -> MediumLevelILInstruction:
    return MediumLevelILInstruction(
        operation,
        address,
        output=list(output),
        output_dest_memory=output_dest_memory,
        dest=dest,
        params=list(params),
        src_memory=src_memory,
    )


def tailcall(output: Iterable[SSAVariable], dest: Any, params: Iterable[Any], **kwargs: Any) -> MediumLevelILInstruction:
    return call(output, dest, params, operation="MLIL_TAILCALL_SSA", **kwargs)


def syscall(output: Iterable[SSAVariable], params: Iterable[Any], *, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction(
        "MLIL_SYSCALL_SSA", address, output=list(output), output_dest_memory=None, params=list(params), src_memory=0
    )


def call_untyped(
    output: Iterable[SSAVariable],
    dest: Any,
    params: Iterable[Any],
    *,
    address: int = 0,
    params_src_memory: int = 0,
    output_dest_memory: int | None = None,
    wrapped: bool = False,
) -> MediumLevelILInstruction:
    """Like Binary Ninja 6.0's ``MediumLevelILCallUntypedSsa``: no ``src_memory``; the memory version read is
    ``params_src_memory`` (kept on the ``MLIL_CALL_PARAM_SSA`` wrapper, which ``params`` unwraps).

    ``wrapped`` returns the wrapper itself from ``params`` and drops ``params_src_memory``: a shape Binary
    Ninja 6.0 does not have, kept only to exercise the adapter's defensive fallback.
    """
    wrapper = _expr("MLIL_CALL_PARAM_SSA", src=list(params), src_memory=params_src_memory)
    return MediumLevelILInstruction(
        "MLIL_CALL_UNTYPED_SSA",
        address,
        output=list(output),
        output_dest_memory=output_dest_memory,
        dest=dest,
        params=wrapper if wrapped else list(wrapper.src),
        **({} if wrapped else {"params_src_memory": params_src_memory}),
    )


def intrinsic(
    output: Iterable[SSAVariable],
    name: str,
    params: Iterable[Any],
    *,
    address: int = 0,
    dest_memory: int | None = None,
    src_memory: int | None = None,
) -> MediumLevelILInstruction:
    if dest_memory is None:
        return MediumLevelILInstruction(
            "MLIL_INTRINSIC_SSA", address, output=list(output), intrinsic=ILIntrinsic(name), params=list(params)
        )
    return MediumLevelILInstruction(
        "MLIL_MEMORY_INTRINSIC_SSA",
        address,
        output=list(output),
        intrinsic=ILIntrinsic(name),
        params=list(params),
        dest_memory=dest_memory,
        src_memory=src_memory,
    )


def store(dest: Any, src: Any, *, src_memory: int, dest_memory: int, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction(
        "MLIL_STORE_SSA", address, dest=dest, dest_memory=dest_memory, src_memory=src_memory, src=src
    )


def store_struct(dest: Any, offset: int, src: Any, *, src_memory: int, dest_memory: int, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction(
        "MLIL_STORE_STRUCT_SSA", address, dest=dest, offset=offset, dest_memory=dest_memory, src_memory=src_memory, src=src
    )


def ret(sources: Iterable[Any], address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_RET", address, src=list(sources))


def goto(dest: int, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_GOTO", address, dest=dest)


def if_(condition: Any, true: int, false: int, address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_IF", address, condition=condition, true=true, false=false)


def nop(address: int = 0) -> MediumLevelILInstruction:
    return MediumLevelILInstruction("MLIL_NOP", address)
