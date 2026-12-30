"""Operands and results of atomics, converted to the type of the memory and to the type of their place.

HLSL and Slang convert the operands of ``InterlockedAdd(memory, value)`` to the type of ``memory``, also from
``int64_t``, which the literal ``-2147483648`` is: the minus applies to 2147483648, which no ``int`` holds. GLSL,
HLSL's own typed buffers and MSL have no atomic with a wider operand than its memory, and WGSL has no wider integer.

``float3 seen = atomic_load_explicit(&count, order);`` converts the value read. HLSL's
``InterlockedAdd(memory, value, original)`` has no result to convert, since it writes ``original``, which has the type
of the memory, and GLSL makes no vector of a number. So the conversion is written out: ``vec3(atomicLoad(count))``.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_definitions import value_spelling
from .hub_types import BOOL, HubType, call_name, iter_functions, type_from_node
from .rewrite import call, set_child
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["convert_atomic_operands"]

_OPERATIONS = frozenset(
    {
        *("atomicAdd", "atomicSub", "atomicMin", "atomicMax", "atomicAnd", "atomicOr"),
        *("atomicXor", "atomicExchange", "atomicCompSwap", "atomicCompareExchange"),
    }
)
_READS = _OPERATIONS | {"atomicLoad"}
_INT_MIN = 2147483648
_MEMORY = frozenset({HubType("i", 32), HubType("u", 32), HubType("f", 32)})
# These convert as Metal does, and Metal output of a Metal program keeps its atomic functions.
_IMPLICIT = frozenset({"metal", "cuda", "hip", "opencl", "mojo"})


def convert_atomic_operands(program, target) -> None:
    if not isinstance(program, A.ShaderNode) or target in ("cgl", "crossgl"):
        return
    _Operands(program).run_program()
    if target not in _IMPLICIT:
        _Results(program).run_program()


def _is_int_min(node):
    return (
        isinstance(node, A.UnaryOpNode)
        and node.op == "-"
        and isinstance(node.operand, A.LiteralNode)
        and str(node.operand.value).rstrip("lL") == str(_INT_MIN)
    )


class _Operands(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in _OPERATIONS or name in self.scope.functions:
            return
        arguments = node.arguments
        memory = self.scope.infer(arguments[0]) if arguments else None
        if memory is None or memory.kind not in "iu" or memory.bits != 32:
            return
        count = 3 if name.startswith("atomicComp") else 2
        for index in range(1, min(count, len(arguments))):
            value = self.scope.infer(arguments[index])
            if value is None or value.kind not in "iu" or value.bits != 64:
                continue
            if memory.kind == "i" and _is_int_min(arguments[index]):
                integer = A.PrimitiveType("int")
                arguments[index] = A.BinaryOpNode(
                    A.LiteralNode(1 - _INT_MIN, integer),
                    "-",
                    A.LiteralNode(1, integer),
                )
                continue
            kind = "int" if memory.kind == "i" else "uint"
            arguments[index] = call(kind, [arguments[index]])


class _Results(ScopedWalker):
    """Writes the conversion of an atomic's result to the type of the variable, return value or parameter it is for."""

    def __init__(self, program):
        super().__init__(program)
        self.return_type = None
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
        super().run(function, stage)

    def visit_declaration(self, node):
        if node.initial_value is not None:
            node.initial_value = self.placed(node.initial_value, node.var_type)

    def visit(self, node):
        condition = getattr(node, "condition", None)
        if isinstance(condition, A.ASTNode):
            set_child(node, "condition", None, self.placed(condition, BOOL))
        elif isinstance(node, A.UnaryOpNode) and node.operator == "!":
            node.operand = self.placed(node.operand, BOOL)
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("&&", "||"):
            for side in ("left", "right"):
                set_child(node, side, None, self.placed(getattr(node, side), BOOL))
        elif isinstance(node, A.ReturnNode) and node.value is not None:
            node.value = self.placed(node.value, self.return_type)
        elif isinstance(node, A.AssignmentNode) and node.operator in (None, "="):
            place = self.scope.infer(node.target)
            if place is not None:
                set_child(node, "value", None, self.placed(node.value, place))
        elif call_name(node) == "buffer_store" and len(node.arguments) == 3:
            buffer, index, value = node.arguments
            place = self.scope.infer(A.ArrayAccessNode(buffer, index))
            node.arguments[2] = self.placed(value, place)
        elif isinstance(node, A.FunctionCallNode):
            called = self.functions.get(call_name(node), ())
            if len(called) == 1 and len(called[0].parameters) == len(node.arguments):
                types = map(parameter_type, called[0].parameters)
                node.arguments[:] = map(self.placed, node.arguments, types)

    def placed(self, value, kind):
        """``value`` as a value of the type ``kind``, or as it is where it is no atomic of another type."""
        if isinstance(value, A.TernaryOpNode):
            for field in ("true_expr", "false_expr"):
                set_child(value, field, None, self.placed(getattr(value, field), kind))
            return value
        if not isinstance(value, A.FunctionCallNode) or not value.arguments:
            return value
        name = call_name(value)
        if name not in _READS or name in self.scope.functions:
            return value
        memory = self.scope.infer(value.arguments[0])
        place = kind if isinstance(kind, HubType) else type_from_node(kind)
        if memory not in _MEMORY or place is None or memory == place:
            return value
        if memory != place.scalar:
            value = call(value_spelling(place.scalar), [value])
        return value if place.lanes == 1 else call(value_spelling(place), [value])
