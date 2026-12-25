"""Component-wise selections, ``condition ? a : b`` and ``select(b, a, condition)`` on a boolean vector.

HLSL before 2021 evaluates both values of ``condition ? a : b`` when the condition is a vector and picks each
component by its own lane (HLSL "Ternary Operator"). HLSL's ``select`` means the same. HLSL also repeats a scalar value over the lanes and converts the values to their common type:
``n > 0 ? 1 : 0``, ``select(mask, colour, 0.0)``. CrossGL keeps the operands as written; its ``select`` takes the
condition last, as MSL and WGSL do.

- GLSL's ``?:`` takes a scalar ``bool`` only (GLSL 4.60 section 5.9), so the operator becomes ``select``.
- HLSL 2021, DXC's default, takes a scalar condition only as well, so ``?:`` on a vector becomes ``select`` there.
- Apple's compiler accepts a vector condition only with values whose components have the size of the condition's:
  ``bool3 ? bool3 : bool3``. With other values the operator becomes ``select``.
- MSL and WGSL ``select`` and SPIR-V's ``OpSelect`` need two values of one vector type, so
  :func:`lower_vector_selections` writes the repetition and the conversion out: ``select(vec3(0), colour, mask)``.

A scalar condition with one vector value and one number, ``on ? colour : 0.0``, takes the number in every lane too, which
GLSL, WGSL and SPIR-V want written out.

Slang does both itself, and so does HLSL's own ``select``. A value whose type cannot be inferred stays as it is.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import BOOL, HubType, call_name
from .memory_places import literal_int
from .rewrite import call, child_slots, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_vector_selections"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "slang"})
# These convert both values to their common type; the others give a number the type of the vector.
_PROMOTING_SOURCES = frozenset({"directx", "hlsl", "slang"})
_HLSL_TARGETS = frozenset({"directx", "hlsl"})
# Targets without a component-wise ``?:``.
_SCALAR_CONDITION_TARGETS = frozenset(
    {"opengl", "glsl", "webgl", "gles", "essl", *_HLSL_TARGETS}
)
_CONSTRUCTORS = {
    ("b", 1): ("bool", "bvec"),
    ("i", 32): ("int", "ivec"),
    ("u", 32): ("uint", "uvec"),
    ("f", 32): ("float", "vec"),
    ("f", 64): ("double", "dvec"),
    ("f", 16): ("float16_t", "f16vec"),
}


def lower_vector_selections(program, target, source=None) -> None:
    """Write the component-wise selections of ``program`` with operands that ``target`` accepts."""
    target = str(target or "").lower()
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _VectorSelections(program, target, source).run_program()


class _VectorSelections(ScopedWalker):
    def __init__(self, program, target, source=None):
        super().__init__(program)
        self.promotes = str(source or "").lower() in _PROMOTING_SOURCES
        self.target = target
        self.scalar_condition = target in _SCALAR_CONDITION_TARGETS
        # The Rust generator writes ``?:`` lane by lane and converts each value there.
        self.converts_values = target != "rust"

    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            # The walker declares a variable instead of visiting it; its initializer is rewritten first.
            for field, key in list(child_slots(node)):
                self._walk(get_child(node, field, key))
            self.visit(node)
            self.scope.declare(node.name, node.var_type)
            return
        super()._walk(node)

    def visit(self, node):
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            replacement = self._selection(child)
            if replacement is not None:
                set_child(node, field, key, replacement)

    def _selection(self, node):
        if isinstance(node, A.TernaryOpNode):
            condition = self._mask(node.condition)
            if condition is None:
                self._repeat_scalar_value(node)
                return None
            lanes = condition[1]
            values = node.true_expr, node.false_expr
            if self.converts_values:
                values = self._values(*values, lanes)
            if self.scalar_condition or (
                self.target == "metal" and not self._are_masks(values)
            ):
                return call("select", [values[1], values[0], condition[0]])
            node.condition, (node.true_expr, node.false_expr) = condition[0], values
        elif (
            isinstance(node, A.FunctionCallNode)
            and self.target not in _HLSL_TARGETS
            and call_name(node) == "select"
            and "select" not in self.scope.functions
            and len(node.arguments or []) == 3
        ):
            condition = self._mask(node.arguments[2])
            if condition is not None:
                # ``arguments`` and its ``args`` alias share one list.
                node.arguments[:] = [
                    *self._values(*node.arguments[:2], condition[1]),
                    condition[0],
                ]
        return None

    def _repeat_scalar_value(self, node):
        """Give both values of a selection by one ``bool`` the lanes of the vector among them."""
        values = node.true_expr, node.false_expr
        types = [self.scope.infer(value) for value in values]
        if None in types or 1 not in (types[0].lanes, types[1].lanes):
            return
        number, vector = sorted(types, key=lambda value: value.lanes)
        if vector.lanes == 1:
            return
        if not self.promotes and vector.scalar != number.scalar:
            # Metal and OpenCL C convert the number to the component type of the vector.
            names = _CONSTRUCTORS.get((vector.kind, vector.bits))
            if names is not None:
                node.true_expr, node.false_expr = (
                    _converted(value, given, vector.scalar, names, vector.lanes)
                    for value, given in zip(values, types)
                )
            return
        node.true_expr, node.false_expr = self._values(*values, vector.lanes)

    def _are_masks(self, values):
        types = [self.scope.infer(value) for value in values]
        return all(value is not None and value.kind == BOOL.kind for value in types)

    def _mask(self, condition):
        """A vector condition as a boolean vector with its lane count, or ``None`` for any other condition."""
        value = self.scope.infer(condition)
        if value is None or value.lanes == 1:
            return None
        if value.kind != "b":
            constructor = _CONSTRUCTORS.get((value.kind, value.bits))
            if constructor is None:
                return None
            zero = call(
                f"{constructor[1]}{value.lanes}",
                [A.LiteralNode(0, A.PrimitiveType("int"))],
            )
            condition = A.BinaryOpNode(condition, "!=", zero)
        return condition, value.lanes

    def _values(self, first, second, lanes):
        types = self.scope.infer(first), self.scope.infer(second)
        common = _common_scalar((first, second), types)
        names = _CONSTRUCTORS.get((common.kind, common.bits)) if common else None
        if names is None or any(value.lanes not in (1, lanes) for value in types):
            return first, second
        return tuple(
            _converted(operand, value, common, names, lanes)
            for operand, value in zip((first, second), types)
        )


def _common_scalar(operands, types):
    """The component type both values convert to; a literal takes the other value's type where that holds it."""
    if None in types:
        return None
    left, right = (value.scalar for value in types)
    for operand, literal, other in (
        (operands[0], left, right),
        (operands[1], right, left),
    ):
        if isinstance(operand, A.LiteralNode) and (
            other.kind == "f" or (literal.kind in "iu" and other.kind in "iu")
        ):
            return other
    if left == right:
        return left
    if "f" in (left.kind, right.kind):
        return HubType(
            "f", max(value.bits for value in (left, right) if value.kind == "f"), 1
        )
    if BOOL.kind in (left.kind, right.kind):
        return right if left.kind == BOOL.kind else left
    if left.bits == right.bits:
        return left if left.kind == "u" else right
    return max(left, right, key=lambda value: value.bits)


def _converted(operand, value, common, names, lanes):
    scalar, vector = names
    if value.scalar == common and value.lanes == lanes:
        return operand
    if value.scalar != common and value.lanes == 1:
        literal = literal_int(operand) if common.kind == "f" else None
        operand = (
            A.LiteralNode(float(literal), A.PrimitiveType(scalar))
            if literal is not None
            else call(scalar, [operand])
        )
    return call(f"{vector}{lanes}", [operand])
