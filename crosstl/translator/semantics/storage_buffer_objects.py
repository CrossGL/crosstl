"""HLSL's buffer objects as WGSL storage buffers.

A WGSL storage buffer is a variable that holds an array (WGSL, "Storage Address Space"). HLSL's buffers are objects
with methods, and three of them hold more than an array:

- ``ByteAddressBuffer`` and ``RWByteAddressBuffer`` address bytes. :mod:`.byte_address_buffers` makes them
  arrays of 32-bit words.
- ``AppendStructuredBuffer`` and ``ConsumeStructuredBuffer`` have a hidden counter of the elements they hold.
  ``buffer_append(b, v)`` stores ``v`` at the count before the increment, and ``buffer_consume(b)`` reads the element
  at the count after the decrement, so both are written as an ``RWStructuredBuffer`` indexed with its counter.
- ``RWStructuredBuffer`` has the counter ``IncrementCounter()`` returns.

:mod:`.structured_buffer_counters` then declares each counter as a storage buffer of its own, ``bCounter``,
which the host binds, as DXC does for SPIR-V.

The WGSL generator writes ``buffer_dimensions(b)`` as ``arrayLength(&b)``, so :func:`assign_buffer_dimensions` writes
the statement ``buffer_dimensions(b, count)`` as an assignment of it.
"""

from __future__ import annotations

from .. import ast as A
from ..refusals import WGSLRefusal
from .byte_address_buffers import lower_byte_address_buffers
from .hub_types import call_name
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .structured_buffer_counters import materialize_structured_buffer_counters

__all__ = ["assign_buffer_dimensions", "lower_buffer_objects"]

_QUEUES = frozenset({"AppendStructuredBuffer", "ConsumeStructuredBuffer"})
_TYPE_FIELDS = ("var_type", "param_type")


def _refuse(reason):
    raise WGSLRefusal(f"WGSL output cannot write {reason}")


def _element(buffer, counter):
    if not is_pure(buffer):
        _refuse("a call on a buffer whose index has side effects")
    return A.ArrayAccessNode(clone(buffer), call(counter, [buffer]))


def _queue_type(type_node):
    """``type_node`` with an append or consume buffer replaced by the buffer that holds its elements."""
    if isinstance(type_node, A.ArrayType):
        element = _queue_type(type_node.element_type)
        if element is not None:
            arrayed = clone(type_node)
            arrayed.element_type = element
            return arrayed
    if isinstance(type_node, A.NamedType) and type_node.name in _QUEUES:
        return A.NamedType("RWStructuredBuffer", list(type_node.generic_args or []))
    return None


def _written(node):
    """The assignment or the element that ``node``, a call of one of the queue functions, stands for."""
    if not isinstance(node, A.FunctionCallNode):
        return None
    name, arguments = call_name(node), list(node.arguments or [])
    if name == "buffer_append" and len(arguments) == 2:
        target = _element(arguments[0], "buffer_increment_counter")
        return A.AssignmentNode(target, arguments[1])
    if name == "buffer_consume" and len(arguments) == 1:
        return _element(arguments[0], "buffer_decrement_counter")
    return None


def _count_assignment(node):
    """``count = buffer_dimensions(b)`` for the call ``buffer_dimensions(b, count)``."""
    if isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_dimensions":
        arguments = list(node.arguments or [])
        if len(arguments) == 2:
            count = call("buffer_dimensions", arguments[:1])
            return A.AssignmentNode(arguments[1], count)
    return None


def assign_buffer_dimensions(program) -> None:
    """Write each statement that stores the element count of a buffer as an assignment, in place."""
    if not isinstance(program, A.ShaderNode):
        return
    _rewrite(program, _count_assignment)


def _become(program, changed):
    """Give ``program`` the contents of ``changed``, a rewritten copy of it."""
    if changed is not program:
        vars(program).update(vars(changed))


def _rewrite(program, written_as):
    declared = {
        node.name for node in program.walk() if isinstance(node, A.FunctionNode)
    }
    # Inner calls first: a rewritten call keeps its arguments.
    for node in reversed(list(program.walk())):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if call_name(child) in declared:
                continue
            written = written_as(child)
            if written is not None:
                written.source_location = getattr(child, "source_location", None)
                set_child(node, field, key, written)


def lower_buffer_objects(program, target) -> None:
    """Write the buffer objects of ``program`` as storage arrays and counters in place, for WGSL."""
    if str(target or "").lower() != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    _become(program, lower_byte_address_buffers(program, _refuse))
    _rewrite(program, _written)
    for node in program.walk():
        for field in _TYPE_FIELDS:
            replaced = _queue_type(getattr(node, field, None))
            if replaced is not None:
                setattr(node, field, replaced)
    _become(program, materialize_structured_buffer_counters(program, _refuse))
