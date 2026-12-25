"""Atomic counters of desktop GLSL, as buffers of ``uint`` for the other targets.

An ``atomic_uint`` (GLSL 4.60 section 4.1.7.3) is a word of an atomic counter buffer: ``layout(binding = 0, offset = 4)
uniform atomic_uint hits`` is the second word of buffer 0. Vulkan GLSL, SPIR-V for Vulkan and the other languages have
only storage buffers. For the targets other than GLSL :func:`lower_atomic_counters` declares each atomic counter buffer as
``RWStructuredBuffer<uint> atomicCounters<binding>``, with no binding of its own, so that the target gives it a free one:
counter bindings are a table apart, and theirs may be in use. The host binds the same bytes.

``atomicCounterIncrement`` returns the value before and ``atomicCounterDecrement`` the value after (section 8.10), and
the other functions the value before, as the atomic functions of buffers do.

A parameter of the type ``atomic_uint`` becomes the ``uint`` index of the counter's word. A program that has such a parameter
and more than one atomic counter buffer is refused, because the index does not tell which one is meant.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions
from .rewrite import call
from .scoped_walk import ScopedWalker, parameter_type
from .storage_blocks import _parents, _replace

__all__ = ["AtomicCounterUnsupportedError", "lower_atomic_counters"]

_KEEPING_TARGETS = frozenset(
    {"", "cgl", "crossgl", "opengl", "glsl", "gles", "essl", "webgl"}
)
_TYPE = "atomic_uint"
_WORD = 4
_FUNCTIONS = {
    "atomicCounterAdd": "atomicAdd",
    "atomicCounterMin": "atomicMin",
    "atomicCounterMax": "atomicMax",
    "atomicCounterAnd": "atomicAnd",
    "atomicCounterOr": "atomicOr",
    "atomicCounterXor": "atomicXor",
    "atomicCounterExchange": "atomicExchange",
    "atomicCounterCompSwap": "atomicCompSwap",
}


class AtomicCounterUnsupportedError(TranslationDiagnostic):
    """An atomic counter whose word in a buffer is not known."""

    def __init__(self, name, reason, target, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = ("glsl.atomic-counter",)
        super().__init__(
            f"the atomic counter '{name}' has no place in a storage buffer: {reason}",
            target=str(target or "") or None,
            code=f"{CODE_PREFIX}atomic-counter-unsupported",
        )


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _is_counter(type_node):
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return getattr(type_node, "name", None) == _TYPE


def _layout_value(variable, name):
    for attribute in getattr(variable, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name and attribute.arguments:
            return getattr(attribute.arguments[0], "value", None)
    return None


def _word_count(type_node):
    """The number of counters of ``type_node``, or ``None`` when an array's size is not a number."""
    count = 1
    while isinstance(type_node, A.ArrayType):
        size = getattr(type_node.size, "value", type_node.size)
        if not isinstance(size, int):
            return None
        count *= size
        type_node = type_node.element_type
    return count


class _Counters(ScopedWalker):
    def __init__(self, program, places, buffers, target):
        super().__init__(program)
        self.places = places
        self.buffers = buffers
        self.target = target
        self.decrements = []

    def place(self, expression):
        """The buffer and the index of the counter that ``expression`` names, or ``None``."""
        indices = []
        base = expression
        while isinstance(base, A.ArrayAccessNode):
            indices.insert(0, base.index_expr)
            base = base.array_expr
        name = getattr(base, "name", None)
        declared = self.scope.lookup(name) if isinstance(name, str) else None
        if not _is_counter(declared):
            return None
        if declared is not self.places.get(name, (None,))[0]:
            # A parameter: the index of its counter.
            offset = A.IdentifierNode(name)
            if len(self.buffers) > 1:
                raise AtomicCounterUnsupportedError(
                    name,
                    "it is a parameter, and the program has several atomic counter buffers",
                    self.target,
                )
            buffer = next(iter(self.buffers.values()))
        else:
            _, buffer, first = self.places[name]
            offset = _uint(first) if first or not indices else None
        for index in indices:
            declared = declared.element_type
            scaled = call("uint", [index])
            count = _word_count(declared)
            if count != 1:
                scaled = A.BinaryOpNode(scaled, "*", _uint(count))
            offset = scaled if offset is None else A.BinaryOpNode(offset, "+", scaled)
        return buffer, offset

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        name = call_name(node)
        if name in self.scope.functions:
            for position, argument in enumerate(node.arguments):
                place = self.place(argument)
                if place is not None:
                    node.arguments[position] = place[1]
            return
        if not name.startswith("atomicCounter"):
            return
        place = self.place(node.arguments[0])
        if place is None:
            return
        word = A.ArrayAccessNode(A.IdentifierNode(place[0]), place[1])
        operands = node.arguments[1:]
        if name in _FUNCTIONS:
            _become(node, _FUNCTIONS[name], [word, *operands])
        elif name == "atomicCounterSubtract":
            negated = A.BinaryOpNode(_uint(0), "-", operands[0])
            _become(node, "atomicAdd", [word, negated])
        elif name == "atomicCounterIncrement":
            _become(node, "atomicAdd", [word, _uint(1)])
        elif name == "atomicCounterDecrement":
            # The new value, which the helper computes from the old one.
            _become(node, "atomicAdd", [word, _uint(0xFFFFFFFF)])
            self.decrements.append(node)
        elif name == "atomicCounter":
            _become(node, "atomicOr", [word, _uint(0)])


def _become(node, name, arguments):
    node.function = node.name = A.IdentifierNode(name)
    node.arguments[:] = arguments  # ``args`` is the same list.


def _places(program, target):
    """The type, the buffer and the first word of each counter of ``program``, by name, and the buffers by binding."""
    places, buffers, following = {}, {}, {}
    taken = {
        getattr(node, "name", None)
        for node in [*(program.global_variables or []), *iter_functions(program)]
    }
    for variable in program.global_variables or []:
        declared = parameter_type(variable)
        if not _is_counter(declared):
            continue
        binding = _layout_value(variable, "binding")
        offset = _layout_value(variable, "offset")
        binding = 0 if binding is None else binding
        if offset is None:
            offset = following.get(binding, 0)
        count = _word_count(declared)
        if not isinstance(offset, int) or offset % _WORD or count is None:
            raise AtomicCounterUnsupportedError(
                variable.name,
                "its offset or its array size is not a number that is known here",
                target,
                source_location=getattr(variable, "source_location", None),
            )
        following[binding] = offset + _WORD * count
        if binding not in buffers:
            name = f"atomicCounters{binding}"
            while name in taken:
                name += "_"
            buffers[binding] = name
        places[variable.name] = (declared, buffers[binding], offset // _WORD)
    return places, buffers


def lower_atomic_counters(program, target) -> None:
    """Replace the atomic counters of ``program`` with words of storage buffers, unless ``target`` has counters."""
    if str(target or "").lower() in _KEEPING_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    places, buffers = _places(program, target)
    if not places:
        return
    counters = _Counters(program, places, buffers, target)
    counters.run_program()
    parents = _parents(program) if counters.decrements else {}
    for node in counters.decrements:
        owner = parents[id(node)][0]
        if not isinstance(owner, A.ExpressionStatementNode):
            after = A.BinaryOpNode(node, "-", _uint(1))
            _replace(parents, node, after)
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            if _is_counter(parameter_type(parameter)):
                parameter.param_type = A.PrimitiveType("uint")
                if hasattr(parameter, "vtype"):
                    parameter.vtype = parameter.param_type
    declared = [
        A.VariableNode(
            name, A.NamedType("RWStructuredBuffer", [A.PrimitiveType("uint")])
        )
        for name in buffers.values()
    ]
    program.global_variables[:] = [
        variable
        for variable in program.global_variables
        if getattr(variable, "name", None) not in places
    ] + declared
