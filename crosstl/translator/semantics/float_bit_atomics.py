"""HLSL's atomics on ``float`` memory as atomics on the bits, for targets with integer atomics only.

``InterlockedExchange`` on a ``float`` and shader model 6.6's ``InterlockedCompareExchangeFloatBitwise`` and
``InterlockedCompareStoreFloatBitwise`` move and compare bits, so an integer atomic on the same word does the same.

* The byte-address buffer methods ``InterlockedExchangeFloat``, ``InterlockedCompareExchangeFloatBitwise`` and
  ``InterlockedCompareStoreFloatBitwise`` become ``atomicExchange`` and ``atomicCompareExchange`` on the word.
* A structured buffer of ``float`` that one of these functions updates becomes a buffer of ``uint``, and every other
  read and write of an element converts it. SPIR-V and WGSL need this, and Rust does for the compared ones.

A structured buffer that is used in another way, for example passed to a function, stays as it is and the target
refuses the atomic.
"""

from __future__ import annotations

from .. import ast as A
from .byte_address_buffers import BYTE_ADDRESS_BUFFER_KINDS
from .hub_types import call_name
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_float_bit_atomics"]

# The targets with atomics on the words of byte-address buffers. HLSL and Slang have the methods themselves.
_TARGETS = frozenset(
    {"opengl", "glsl", "webgl", "vulkan", "spirv", "metal", "rust", "wgsl"}
)
_METHODS = {
    "InterlockedExchangeFloat": ("atomicExchange", 1),
    "InterlockedCompareExchangeFloatBitwise": ("atomicCompareExchange", 2),
    "InterlockedCompareStoreFloatBitwise": ("atomicCompareExchange", 2),
}
# Function -> the number of values it takes. An argument after them receives the previous value.
_FUNCTIONS = {
    "atomicExchange": 1,
    "atomicCompSwap": 2,
    "atomicCompareExchange": 2,
    "InterlockedCompareExchangeFloatBitwise": 2,
    "InterlockedCompareStoreFloatBitwise": 2,
}
_WORD_BUFFER_TARGETS = frozenset({"rust", "vulkan", "spirv", "wgsl"})


def _bits(value):
    return call("floatBitsToUint", [value])


def _value(word):
    return call("uintBitsToFloat", [word])


class _ByteAddressMethods(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.ExpressionStatementNode):
            return
        expression = node.expression
        if not isinstance(expression, A.FunctionCallNode):
            return
        method = expression.function
        if (
            not isinstance(method, A.MemberAccessNode)
            or str(method.member) not in _METHODS
        ):
            return
        buffer = method.object_expr
        declared = self.scope.node_type(buffer)
        if getattr(declared, "name", None) not in BYTE_ADDRESS_BUFFER_KINDS:
            return
        function, count = _METHODS[str(method.member)]
        address, *values = expression.arguments
        if len(values) not in (count, count + 1):
            return
        result = call(function, [buffer, address, *map(_bits, values[:count])])
        if len(values) > count:
            result = A.AssignmentNode(values[count], _value(result))
        set_child(node, "expression", None, result)


def _float_buffers(program):
    """The writable structured buffers of ``float`` that ``program`` declares, by name."""
    found = {}
    for node in getattr(program, "global_variables", None) or []:
        declared = getattr(node, "var_type", None)
        arguments = getattr(declared, "generic_args", None) or []
        if (
            getattr(declared, "name", None) == "RWStructuredBuffer"
            and len(arguments) == 1
            and getattr(arguments[0], "name", None) == "float"
        ):
            found[node.name] = node
    return found


def _element_of(node, names):
    """The name of the buffer in ``names`` that ``node`` is an element of."""
    if isinstance(node, A.ArrayAccessNode):
        name = getattr(node.array_expr, "name", None)
        if isinstance(node.array_expr, A.IdentifierNode) and name in names:
            return name
    return None


def _is_atomic(node, names):
    return (
        isinstance(node, A.FunctionCallNode)
        and call_name(node) in _FUNCTIONS
        and bool(node.arguments)
        and _element_of(node.arguments[0], names) is not None
    )


class _WordBuffers:
    """Rewrites the uses of the buffers ``names``; first :meth:`check` drops the ones it cannot rewrite."""

    def __init__(self, names):
        self.names = names

    def check(self, node):
        if isinstance(node, A.AssignmentNode):
            name = _element_of(node.target, self.names)
            if name and (node.operator or "=") != "=" and not is_pure(node.target):
                self.names.discard(name)
        if isinstance(node, A.UnaryOpNode) and str(node.operator).strip() in {
            "++",
            "--",
            "&",
        }:
            self.names.discard(_element_of(node.operand, self.names))
        if isinstance(node, A.FunctionCallNode):
            known = _is_atomic(node, self.names)
            if not known and str(call_name(node)).startswith(("atomic", "Interlocked")):
                for argument in node.arguments[:1]:
                    self.names.discard(_element_of(argument, self.names))
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.IdentifierNode):
                indexed = isinstance(node, A.ArrayAccessNode) and field == "array_expr"
                counted = (
                    isinstance(node, A.FunctionCallNode)
                    and call_name(node) == "buffer_dimensions"
                )
                if not indexed and not counted:
                    self.names.discard(child.name)
            elif isinstance(child, (A.VariableNode, A.ParameterNode)):
                # A local or a parameter of this name hides the buffer.
                self.names.discard(child.name)
            if child is not None:
                self.check(child)

    def rewrite(self, node):
        if isinstance(node, A.AssignmentNode) and _element_of(node.target, self.names):
            operator = node.operator or "="
            if operator != "=":
                node.value = A.BinaryOpNode(
                    clone(node.target), operator[:-1], node.value
                )
                node.operator = "="
            self.rewrite(node.target)
            holder = A.ExpressionStatementNode(node.value)
            self.rewrite(holder)
            node.value = _bits(holder.expression)
            return
        atomic = _is_atomic(node, self.names)
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if child is None:
                continue
            self.rewrite(child)
            if _is_atomic(child, self.names):
                self._atomic(node, field, key, child)
            elif _element_of(child, self.names):
                if not (atomic and child is node.arguments[0]):
                    set_child(node, field, key, _value(child))

    def _atomic(self, node, field, key, atomic):
        name, count = call_name(atomic), _FUNCTIONS[call_name(atomic)]
        target, *values = atomic.arguments
        operation = "atomicExchange" if count == 1 else "atomicCompSwap"
        result = call(operation, [target, *map(_bits, values[:count])])
        if len(values) > count:
            result = A.AssignmentNode(values[count], _value(result))
        elif not (
            isinstance(node, A.ExpressionStatementNode)
            or name == "InterlockedCompareStoreFloatBitwise"
        ):
            result = _value(result)
        result.source_location = atomic.source_location
        set_child(node, field, key, result)


def lower_float_bit_atomics(program, target) -> None:
    """Rewrite the atomics on ``float`` memory of ``program`` in place for ``target``."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    _ByteAddressMethods(program).run_program()
    if target not in _WORD_BUFFER_TARGETS:
        return
    buffers = _float_buffers(program)
    updated = {
        _element_of(node.arguments[0], buffers)
        for node in program.walk()
        if _is_atomic(node, buffers)
    }
    if target == "rust" and not any(
        _is_atomic(node, buffers) and call_name(node) != "atomicExchange"
        for node in program.walk()
    ):
        # rust-gpu exchanges a float itself (``OpAtomicExchange``).
        return
    if not updated:
        return
    uses = _WordBuffers(set(updated))
    roots = [
        *(getattr(program, "functions", None) or []),
        *(getattr(program, "stages", None) or {}).values(),
    ]
    for root in roots:
        uses.check(root)
    if not uses.names:
        return
    for name in uses.names:
        buffers[name].var_type.generic_args[0] = A.PrimitiveType("uint")
    for root in roots:
        uses.rewrite(root)
