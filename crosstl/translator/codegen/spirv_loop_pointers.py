"""Pointers that a loop of the SPIR-V output moves.

A pointer into a buffer or a local array is a resource and an element offset. The offset gets a variable where the
pointer is first moved (:class:`~.spirv_values.PointerOffsetState`), and what stands before that reads the element at a
constant offset. In a loop, what stands before the step runs again after it: ``for (...) { s += *p; ++p; }`` read
the first element every time. So each pointer that a loop moves has its variable before the loop starts.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.declared_types import _nodes
from ..semantics.hub_types import call_name
from .spirv_values import PointerOffsetState

__all__ = ["offset_moved_pointers"]

_STEPS = frozenset({"++", "--"})


def offset_moved_pointers(gen, loop) -> None:
    """Give each pointer that ``loop`` moves an offset variable."""
    for name in _moved_names(gen, loop):
        pointer = gen.local_variables.get(name)
        if pointer is None or not gen.is_storage_buffer_pointer_arithmetic_base(
            pointer
        ):
            continue
        key = gen.storage_buffer_pointer_alias_key(pointer)
        state = gen.storage_buffer_pointer_offset_aliases.get(key)
        if state is None:
            domain = gen.storage_buffer_pointer_alias_domain(pointer)
            state = PointerOffsetState(pointer, None, domain)
        gen.materialize_storage_buffer_pointer_offset_alias(
            pointer, state, gen.register_primitive_type("int")
        )


def _moved_names(gen, loop):
    """The names that ``loop`` assigns to, steps or passes by reference, in their order."""
    names = {}
    for node in _nodes(loop):
        targets = ()
        if isinstance(node, A.AssignmentNode):
            targets = (node.target,)
        elif isinstance(node, A.UnaryOpNode) and node.operator in _STEPS:
            targets = (node.operand,)
        elif isinstance(node, A.FunctionCallNode):
            targets = _reference_arguments(gen, node)
        for target in targets:
            name = getattr(target, "name", target)
            if isinstance(name, str):
                names[name] = True
    return names


def _reference_arguments(gen, call):
    arguments = call.arguments or []
    for function in gen.function_nodes_by_name.get(call_name(call), ()):
        for parameter, argument in zip(gen.function_parameters(function), arguments):
            if gen.function_parameter_is_reference_like(parameter):
                yield argument
