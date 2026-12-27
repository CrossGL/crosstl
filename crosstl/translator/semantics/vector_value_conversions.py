"""Implicit conversions of vector values, written out for targets that have none.

HLSL, Slang and GLSL convert an ``int4`` to a ``float4`` where a value of one type meets the other: in an initializer,
an assignment, a ``return``, an argument of a function, and between the operands of an operator (HLSL "Type
conversion rules"; GLSL 4.60 section 4.1.10). CrossGL keeps such an expression as it is written, and the vector types
of CUDA, HIP, OpenCL C, Rust and Mojo convert to one another only by an explicit call.
:func:`write_vector_conversions` writes it: ``vec4 x = a / b;`` with two ``ivec4`` operands becomes
``vec4 x = vec4(a / b);``.

- The operands of an arithmetic, bitwise or relational operator with a vector take their common type, a scalar operand
  included, so ``ivec3 * float`` is a ``vec3``. Two integer types meet as in C. A shift converts neither operand.
- ``a op= b`` where ``a op b`` has another type than ``a`` becomes ``a = T(a op b)``: ``k *= 0.5`` on an ``ivec3``
  computes in ``float``. Metal, Slang, SPIR-V and WGSL output gets this rule too. Metal has no such operation on
  vectors, and the other three convert ``0.5`` to 0 first. All but Metal, CUDA, HIP and OpenCL C get it for scalars
  as well.
- slangc converts the right operand to the type of the left one, so ``k *= 0.5`` of a Slang source becomes
  ``k *= int(0.5)`` for every other target.
- An operand whose type cannot be inferred, values of different sizes, and calls of overloaded functions stay as they
  are.
- WGSL and Slang output converts a size, a level count or an integer texel beside a ``float`` in this way too.
"""

from __future__ import annotations

from .. import ast as A
from .compound_values import CompoundValueHoister
from .hub_types import (
    RESOURCE_VALUE_CALLS,
    HubType,
    arithmetic_result,
    call_name,
    iter_functions,
    type_from_node,
)
from .rewrite import call, clone, is_pure
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["write_vector_conversions"]

TARGETS = frozenset({"cuda", "hip", "opencl", "rust", "mojo"})
# Targets whose output converts the other values itself.
_ASSIGNING_TARGETS = frozenset({"metal", "slang", "vulkan", "wgsl"})
# Targets whose scalars do not convert either.
_STRICT_SCALARS = frozenset({"mojo", "rust", "slang", "vulkan", "wgsl"})
# Targets whose generators convert the other operands of an operator, but do not know the type of a texel or a size.
_RESOURCE_TARGETS = frozenset({"slang", "wgsl"})
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})
_BITWISE = frozenset({"&", "|", "^"})
_RELATIONS = frozenset({"<", ">", "<=", ">=", "==", "!="})
_VECTORS = {
    ("f", 16): ("f16vec", "float16"),
    ("f", 32): ("vec", "float"),
    ("f", 64): ("dvec", "double"),
    ("i", 32): ("ivec", "int"),
    ("u", 32): ("uvec", "uint"),
    ("b", 1): ("bvec", "bool"),
}


def _converted(value, target: HubType):
    """``value`` in a constructor of ``target``."""
    vector, scalar = _VECTORS[target.kind, target.bits]
    result = call(scalar if target.lanes == 1 else f"{vector}{target.lanes}", [value])
    result.annotations["cgl_rule_type"] = target
    return result


def _is_spelled(value):
    return value is not None and (value.kind, value.bits) in _VECTORS


def _names_a_resource_call(expression):
    return any(
        call_name(node) in RESOURCE_VALUE_CALLS
        for node in expression.walk()
        if isinstance(node, A.FunctionCallNode)
    )


class _Conversions(ScopedWalker):
    infers_locals = True

    def __init__(self, program, target, converts_right, keeps_assignments):
        super().__init__(program)
        self.keeps_assignments = keeps_assignments
        self.converts_right = converts_right
        self.converts_scalars = target in _STRICT_SCALARS
        self.converts_values = target in TARGETS
        self.converts_resource_values = target in _RESOURCE_TARGETS
        self.converted = 0
        self.result = None
        self.values = CompoundValueHoister(program)
        self.function = None
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)

    def run(self, function, stage):
        self.result = function.return_type
        self.function = function
        super().run(function, stage)

    def _to(self, value, declared):
        """``value`` as a vector of the declared type, or ``None`` when it is one or does not convert."""
        if value is None:
            return None
        target = type_from_node(declared)
        source = self.scope.infer(value)
        if (
            not _is_spelled(target)
            or not _is_spelled(source)
            or target.lanes == 1
            or target == source
            or source.lanes not in (1, target.lanes)
        ):
            return None
        self.converted += 1
        return _converted(value, target)

    def _elements(self, values, declared):
        element = getattr(declared, "element_type", None)
        if isinstance(declared, A.ArrayType) and isinstance(values, A.ArrayLiteralNode):
            for index, value in enumerate(values.elements):
                self._elements(value, element)
                values.elements[index] = self._to(value, element) or value

    def visit_declaration(self, node):
        if not self.converts_values:
            return
        value = node.initial_value
        self._elements(value, node.var_type)
        replacement = self._to(value, node.var_type)
        if replacement is not None:
            node.initial_value = replacement

    def _common(self, left, right):
        """The component type the operands of an operator convert to, or ``None``."""
        types = [self.scope.infer(left), self.scope.infer(right)]
        if not all(_is_spelled(value) for value in types):
            return None
        for index, operand in enumerate((left, right)):
            other = types[1 - index]
            if (
                isinstance(operand, A.LiteralNode)
                and other.lanes > 1
                and (other.kind == "f" or types[index].kind != "f")
            ):
                # A literal has the type of the components beside it, but a float literal beside integers.
                return None
        if types[0].lanes != types[1].lanes and 1 not in (
            types[0].lanes,
            types[1].lanes,
        ):
            return None
        if types[0].scalar == types[1].scalar:
            return None
        common = arithmetic_result(*types)
        return common if _is_spelled(common) else None

    def visit(self, node):
        if isinstance(node, A.AssignmentNode):
            if self.converts_values or (
                node.operator != "=" and not self.keeps_assignments
            ):
                self._visit_assignment(node)
        elif not self.converts_values:
            if self.converts_resource_values and isinstance(node, A.BinaryOpNode):
                self._visit_resource_operand(node)
        elif isinstance(node, A.ReturnNode):
            node.value = self._to(node.value, self.result) or node.value
        elif isinstance(node, A.BinaryOpNode):
            self._visit_operator(node)
        elif isinstance(node, A.FunctionCallNode):
            self._visit_call(node)

    def _visit_resource_operand(self, node):
        """Convert a whole number that comes from a texture or an image beside a ``float``."""
        if node.op not in _ARITHMETIC | _RELATIONS:
            return
        types = [self.scope.infer(node.left), self.scope.infer(node.right)]
        if not all(_is_spelled(value) for value in types):
            return
        for side, value, other in zip(("left", "right"), types, reversed(types)):
            operand = getattr(node, side)
            if (
                value.kind in "iu"
                and other.kind == "f"
                and _names_a_resource_call(operand)
            ):
                converted = _converted(operand, other.with_lanes(value.lanes))
                setattr(node, side, converted)
                self.converted += 1

    def _visit_operator(self, node):
        if node.op not in _ARITHMETIC | _BITWISE | _RELATIONS:
            return
        common = self._common(node.left, node.right)
        if common is None or common.lanes == 1:
            return
        for side in ("left", "right"):
            operand = getattr(node, side)
            value = self.scope.infer(operand)
            if value.scalar != common.scalar:
                setattr(node, side, _converted(operand, common.with_lanes(value.lanes)))
                self.converted += 1

    def _visit_assignment(self, node):
        operator = node.operator[:-1]
        target = self.scope.infer(node.target)
        if node.operator == "=":
            replacement = self._to(node.value, target)
            if replacement is not None:
                node.value = node.right = replacement
            return
        if operator not in _ARITHMETIC | _BITWISE or not _is_spelled(target):
            return
        common = self._common(node.target, node.value)
        if common is None or common.lanes != target.lanes:
            return
        value = self.scope.infer(node.value)
        if common.scalar == target.scalar:
            if target.lanes > 1 and self.converts_values:
                node.value = node.right = _converted(
                    node.value, common.with_lanes(value.lanes)
                )
                self.converted += 1
            return
        if self.converts_right:
            node.value = node.right = _converted(
                node.value, target.with_lanes(value.lanes)
            )
            self.converted += 1
            return
        if target.lanes == 1 and not self.converts_scalars:
            return
        if not is_pure(node.target) or self.values.may_write(
            node.value, node.target, self.function
        ):
            # :mod:`.compound_conversions` keeps the value in a local first: ``x *= f(x)`` where ``f`` changes ``x``.
            return
        if self.converts_scalars and not is_pure(node.value):
            # ``x *= f(x)`` reads ``x`` after the call. ``compound_conversions.py`` writes it out in that order.
            return
        operation = A.BinaryOpNode(clone(node.target), operator, node.value)
        if target.lanes > 1:
            self._visit_operator(operation)
        else:
            for side in ("left", "right"):
                operand = getattr(operation, side)
                if self.scope.infer(operand) != common:
                    setattr(operation, side, _converted(operand, common))
        node.operator = "="
        node.value = node.right = _converted(operation, target)
        self.converted += 1

    def _visit_call(self, node):
        declared = self.functions.get(call_name(node)) or []
        if len(declared) != 1:
            return
        parameters = declared[0].parameters or []
        arguments = node.arguments or []
        for index, (parameter, argument) in enumerate(zip(parameters, arguments)):
            qualifiers = {
                str(name) for name in getattr(parameter, "qualifiers", None) or []
            }
            if qualifiers & {"out", "inout"}:
                continue
            replacement = self._to(argument, parameter_type(parameter))
            if replacement is not None:
                arguments[index] = replacement
                if node.args is not arguments:
                    node.args[index] = replacement


def write_vector_conversions(program, source, target) -> int:
    """Write out the implicit vector conversions of ``program`` for ``target``; returns how many."""
    source, target = str(source or "").lower(), str(target or "").lower()
    converts_right = source == "slang"
    same = source == target
    if (same and target != "slang") or not (
        target in TARGETS | _ASSIGNING_TARGETS or converts_right
    ):
        return 0
    walker = _Conversions(program, target, converts_right, keeps_assignments=same)
    walker.run_program()
    return walker.converted
