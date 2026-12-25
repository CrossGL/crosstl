"""GLSL's atomic counters as storage buffers, for the targets that have no atomic counters.

An ``atomic_uint`` is a 32-bit counter in a buffer that the program binds to an atomic counter binding point, at the
``offset`` of its layout qualifier (GLSL 4.60 section 4.4.6.1). Only OpenGL has them: Vulkan does not allow the
``AtomicCounter`` storage class, and glslang compiles them for Vulkan as members of a storage block when it is asked
to relax its rules. The other languages have atomics on buffers.

:func:`lower_atomic_counters` declares one ``RWStructuredBuffer<uint>`` for each binding point and writes each counter
as the element at its offset, in place. The buffer has the name of its first counter:

- ``atomicCounter(c)`` reads the element;
- ``atomicCounterIncrement(c)`` adds one and returns the value before, ``atomicCounterDecrement(c)`` subtracts one and
  returns the value after (section 8.10);
- ``atomicCounterAdd``, ``Subtract``, ``Min``, ``Max``, ``And``, ``Or``, ``Xor``, ``Exchange`` and ``CompSwap`` are the
  atomic function of that name, which returns the value before.

A counter without an offset follows the last one of its binding point. The buffer keeps the number of the binding
point unless another resource has it, because atomic counters have a table of binding points of their own. Then it
takes the next free number.

A program that passes a counter to a function, or whose offsets or array sizes are not integer literals, is left alone,
and the target refuses it by name.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call, child_slot_list, get_child, set_child

__all__ = ["lower_atomic_counters"]

# OpenGL has atomic counters, and CrossGL output keeps the program.
_NATIVE_TARGETS = frozenset({"opengl", "glsl", "gles", "webgl", "cgl", "crossgl"})
_TYPE = "atomic_uint"
_WORD_BYTES = 4
_FUNCTIONS = {
    "atomicCounterAdd": "atomicAdd",
    "atomicCounterSubtract": "atomicAdd",
    "atomicCounterMin": "atomicMin",
    "atomicCounterMax": "atomicMax",
    "atomicCounterAnd": "atomicAnd",
    "atomicCounterOr": "atomicOr",
    "atomicCounterXor": "atomicXor",
    "atomicCounterExchange": "atomicExchange",
    "atomicCounterCompSwap": "atomicCompSwap",
}
_READ = "atomicCounter"
_INCREMENT = "atomicCounterIncrement"
_DECREMENT = "atomicCounterDecrement"


def _unsigned(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _counter_type(node):
    """``(is a counter, its array sizes)`` of a declaration."""
    declared, sizes = getattr(node, "var_type", None), []
    while isinstance(declared, A.ArrayType):
        sizes.append(declared.size)
        declared = declared.element_type
    return getattr(declared, "name", None) == _TYPE, sizes


def _integer(value):
    value = getattr(value, "value", value)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _argument(node, name):
    """The integer of ``node``'s attribute ``name``, ``None`` without one, and ``False`` for any other value."""
    for attribute in getattr(node, "attributes", None) or []:
        if str(attribute.name).lower() == name:
            arguments = attribute.arguments or []
            number = _integer(arguments[0]) if arguments else None
            return False if number is None else number
    return None


class _Counters:
    def __init__(self, program):
        self.program = program
        self.lists = [program.global_variables]
        self.lists += [
            stage.local_variables
            for stage in (getattr(program, "stages", None) or {}).values()
            if getattr(stage, "local_variables", None)
        ]
        self.declarations = [
            node
            for nodes in self.lists
            for node in nodes
            if isinstance(node, A.VariableNode) and _counter_type(node)[0]
        ]
        # Counter name -> (buffer name, first element, is an array).
        self.places = {}
        self.buffers = {}

    def place(self) -> bool:
        """Give every counter its element; ``False`` where a layout is not known."""
        ends = {}
        for node in self.declarations:
            binding, offset = _argument(node, "binding"), _argument(node, "offset")
            sizes = _counter_type(node)[1]
            count = _integer(sizes[0]) if len(sizes) == 1 else 1
            if binding is False or offset is False or len(sizes) > 1 or not count:
                return False
            if offset is None:
                offset = ends.get(binding, 0)
            if offset % _WORD_BYTES:
                return False
            ends[binding] = offset + count * _WORD_BYTES
            if node.name in self.places:
                continue
            buffer = self.buffers.setdefault(binding, node.name)
            self.places[node.name] = (buffer, offset // _WORD_BYTES, bool(sizes))
        return True

    def element(self, counter):
        """The buffer element of the counter ``counter`` names, or ``None``."""
        index = None
        if isinstance(counter, A.ArrayAccessNode):
            counter, index = counter.array_expr, counter.index_expr
        place = self.places.get(getattr(counter, "name", None))
        if place is None or place[2] != (index is not None):
            return None
        buffer, first, _array = place
        if index is None:
            index = _unsigned(first)
        elif first:
            index = A.BinaryOpNode(call("uint", [index]), "+", _unsigned(first))
        return A.ArrayAccessNode(A.IdentifierNode(buffer), index)

    def reads(self, node) -> bool:
        """Whether ``node`` calls a counter function on a placed counter."""
        name, arguments = call_name(node), list(node.arguments or [])
        operands = {_READ: 1, _INCREMENT: 1, _DECREMENT: 1, "atomicCounterCompSwap": 3}
        if name not in operands and name not in _FUNCTIONS:
            return False
        if len(arguments) != operands.get(name, 2):
            return False
        return self.element(arguments[0]) is not None

    def written(self, node):
        name, arguments = call_name(node), list(node.arguments)
        element = self.element(arguments[0])
        if name == _READ:
            return element
        if name == _INCREMENT:
            return call("atomicAdd", [element, _unsigned(1)])
        if name == _DECREMENT:
            before = call("atomicAdd", [element, _unsigned(0xFFFFFFFF)])
            return A.BinaryOpNode(before, "-", _unsigned(1))
        operands = arguments[1:]
        if name == "atomicCounterSubtract":
            operands = [A.UnaryOpNode("-", operands[0])]
        return call(_FUNCTIONS[name], [element, *operands])

    def numbers(self):
        """``{buffer: binding number}``, around the numbers of the program's other resources."""
        nodes = [node for nodes in self.lists for node in nodes]
        nodes += getattr(self.program, "cbuffers", None) or []
        counters = {id(node) for node in self.declarations}
        taken = {
            _argument(node, "binding") for node in nodes if id(node) not in counters
        }
        numbers = {}
        # The binding points that keep their number come first.
        for binding, buffer in sorted(
            self.buffers.items(), key=lambda item: item[0] in taken
        ):
            number = binding or 0
            while number in taken:
                number += 1
            taken.add(number)
            numbers[buffer] = number
        return numbers

    def declare(self):
        numbers, declared = self.numbers(), set()
        for nodes in self.lists:
            kept = []
            for node in nodes:
                if not isinstance(node, A.VariableNode) or not _counter_type(node)[0]:
                    kept.append(node)
                    continue
                buffer = self.places[node.name][0]
                if buffer != node.name or buffer in declared:
                    continue
                declared.add(buffer)
                node.var_type = A.NamedType(
                    "RWStructuredBuffer", [A.PrimitiveType("uint")]
                )
                number = A.LiteralNode(numbers[buffer], A.PrimitiveType("int"))
                node.attributes = [A.AttributeNode("binding", [number])]
                node.qualifiers = []
                kept.append(node)
            nodes[:] = kept


def lower_atomic_counters(program, target) -> int:
    """Write the atomic counters of ``program`` as buffer elements in place; returns how many buffers that takes."""
    if str(target or "").lower() in _NATIVE_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    counters = _Counters(program)
    if not counters.declarations or not counters.place():
        return 0
    replacements = []
    for node in list(program.walk()):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.FunctionCallNode):
                if counters.reads(child):
                    replacements.append((node, field, key, child))
    names = set(counters.places)
    lowered = {id(child) for _node, _field, _key, child in replacements}
    if any(
        isinstance(node, A.FunctionCallNode)
        and id(node) not in lowered
        and any(_named(argument) in names for argument in node.arguments or [])
        for node in program.walk()
    ):
        return 0
    # Inner calls first: a written call keeps the operands of the counter's call.
    for node, field, key, child in reversed(replacements):
        set_child(node, field, key, counters.written(child))
    counters.declare()
    return len(counters.buffers)


def _named(node):
    if isinstance(node, A.ArrayAccessNode):
        node = node.array_expr
    return getattr(node, "name", None) if isinstance(node, A.IdentifierNode) else None
