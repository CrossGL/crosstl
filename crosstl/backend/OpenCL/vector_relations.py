"""Truth values of OpenCL C vectors: comparisons, logical operators, ``?:``, ``select``, ``any`` and ``all``.

OpenCL C has no boolean vectors. A comparison or logical operator on vectors gives a signed integer vector whose
lanes are as wide as the operands' and hold -1, every bit set, for true and 0 for false (OpenCL C 3.0 sections
6.3.4 to 6.3.7), where the same operator on scalars gives the ``int`` 1. The vector relational functions of section
6.15.6 (``isless``, ``isnan``, ...) do the same. The functions that read such a vector, ``any``, ``all``, ``select``
and a vector ``?:``, test the most significant bit of each lane; ``!``, ``&&`` and ``||`` test a lane against zero.

A CrossGL comparison of vectors gives a boolean vector, whose conversion to integers is 1. The importer writes

- the value ``a < b`` as ``-vec4<i32>(a < b)``;
- a place that tests lanes with the boolean vector itself, ``mix(x, y, a < b)``, where the lanes come from an
  operator above, and with ``m < vec4<i32>(0)`` or ``m != vec4<i32>(0)`` where they come from another integer value.

Vectors of 8 and 16 lanes are arrays in CrossGL, which these operators do not take; they keep the generic path.
"""

from __future__ import annotations

import re

from crosstl.backend.HIP.HipAst import (
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    TernaryOpNode,
    UnaryOpNode,
)

from ..assignment_operands import grouped_operand

__all__ = ["OpenCLVectorRelationMixin"]

_COMPARISONS = frozenset({"<", ">", "<=", ">=", "==", "!="})
_LOGICAL = frozenset({"&&", "||"})
_MASK_OPERATORS = {"&": "&&", "|": "||"}
_SHIFTS = frozenset({"<<", ">>"})
_BITS = {
    "i8": 8,
    "u8": 8,
    "i16": 16,
    "u16": 16,
    "f16": 16,
    "i32": 32,
    "u32": 32,
    "f32": 32,
    "i64": 64,
    "u64": 64,
    "f64": 64,
}
_RELATIONS = {
    "isequal": "==",
    "isnotequal": "!=",
    "isgreater": ">",
    "isgreaterequal": ">=",
    "isless": "<",
    "islessequal": "<=",
}
_CLASSIFICATIONS = frozenset({"isnan", "isinf", "isfinite", "isordered", "isunordered"})
_VECTOR = re.compile(r"vec([234])<(\w+)>")
_FLOAT_LITERAL = re.compile(
    r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?(?P<suffix>[fFhH]?)"
)
_INTEGER_LITERAL = re.compile(r"(?:0[xX][0-9a-fA-F]+|\d+)(?P<suffix>[uUlL]*)")


def _typed(scalar, lanes):
    return scalar if lanes == 1 else f"vec{lanes}<{scalar}>"


def _shape(type_name):
    match = _VECTOR.fullmatch(str(type_name or "").strip())
    if match is not None and match[2] in _BITS:
        return match[2], int(match[1])
    return (type_name, 1) if type_name in _BITS else None


def _literal_shape(text):
    match = _FLOAT_LITERAL.fullmatch(text)
    if match is not None:
        return {"f": "f32", "h": "f16"}.get(match["suffix"].lower(), "f64"), 1
    match = _INTEGER_LITERAL.fullmatch(text)
    if match is None:
        return None
    suffix = match["suffix"].lower()
    return ("u" if "u" in suffix else "i") + ("64" if "l" in suffix else "32"), 1


class OpenCLVectorRelationMixin:
    """Writes the truth values of OpenCL C vectors."""

    # Types -------------------------------------------------------------------------------------------------------
    def opencl_shape(self, node):
        """``(CrossGL scalar, lanes)`` of a scalar or short vector expression, or ``None`` when it is not known."""
        if isinstance(node, str) and self.expression_declared_type(node) is None:
            if self.is_enumeration_constant(node):
                return "i32", 1
            return _literal_shape(node.strip())
        relation = self.opencl_relation_shape(node)
        if relation is not None:
            return relation
        if isinstance(node, BinaryOpNode):
            left, right = self.opencl_shape(node.left), self.opencl_shape(node.right)
            if left is None or right is None:
                return None
            if node.op in _COMPARISONS or node.op in _LOGICAL:
                return "i32", 1
            if left[1] != right[1]:
                return max(left, right, key=lambda shape: shape[1])
            if left[1] > 1 or node.op in _SHIFTS:
                return left
            if left == right and _BITS[left[0]] >= 32:
                return left
            return None
        if isinstance(node, UnaryOpNode) and node.op in {"+", "-", "~"}:
            return self.opencl_shape(node.operand)
        if isinstance(node, TernaryOpNode):
            return self.opencl_shape(node.true_expr) or self.opencl_shape(
                node.false_expr
            )
        if isinstance(node, CastNode):
            return _shape(self.convert_hip_type_to_crossgl(str(node.target_type)))
        if (
            isinstance(node, FunctionCallNode)
            and node.name in {"select", "bitselect"}
            and node.args
        ):
            return self.opencl_shape(node.args[0])
        return _shape(self.opencl_expression_vector_type(node)) or _shape(
            self.opencl_expression_crossgl_type(node)
        )

    def opencl_relation_shape(self, node):
        """The shape of a vector comparison, logical operator or relational function, or ``None`` for another."""
        if isinstance(node, BinaryOpNode) and (
            node.op in _COMPARISONS or node.op in _LOGICAL
        ):
            operands = [node.left, node.right]
        elif isinstance(node, UnaryOpNode) and node.op == "!":
            operands = [node.operand]
        elif (
            isinstance(node, FunctionCallNode)
            and (node.name in _RELATIONS or node.name in _CLASSIFICATIONS)
            and not self.is_user_defined_function(node.name)
        ):
            operands = list(node.args or [])
        else:
            return None
        shapes = [self.opencl_shape(operand) for operand in operands]
        vectors = [shape for shape in shapes if shape is not None and shape[1] > 1]
        if not vectors:
            return None
        if isinstance(node, BinaryOpNode) and node.op in _LOGICAL and None in shapes:
            # An operand of unknown type cannot be compared with zero lane by lane.
            return None
        scalar, lanes = vectors[0]
        return f"i{_BITS[scalar]}", lanes

    def opencl_expression_crossgl_type(self, expression):
        relation = self.opencl_relation_shape(expression)
        if relation is not None:
            return _typed(*relation)
        return super().opencl_expression_crossgl_type(expression)

    # Lanes -------------------------------------------------------------------------------------------------------
    def opencl_lane_operand(self, node, scalar, lanes):
        """``node`` as an operand of ``lanes`` lanes: a scalar beside a vector is widened to it."""
        text = grouped_operand(self, node)
        shape = self.opencl_shape(node)
        if shape is not None and shape[1] == 1:
            return f"{_typed(scalar, lanes)}({text})"
        return text

    def opencl_relation_lanes(self, node):
        """The boolean vector behind a vector relation, or ``None`` when ``node`` is not one."""
        if self.opencl_relation_shape(node) is None:
            return None
        if isinstance(node, UnaryOpNode):
            return self.opencl_true_lanes(node.operand, "==")
        operands = (
            [node.left, node.right] if isinstance(node, BinaryOpNode) else node.args
        )
        if isinstance(node, BinaryOpNode) and node.op in _LOGICAL:
            lanes = self.opencl_relation_shape(node)[1]
            sides = [self.opencl_true_lanes(side, "!=", lanes) for side in operands]
            return f"({sides[0]} {node.op} {sides[1]})"
        shapes = [self.opencl_shape(operand) for operand in operands]
        scalar, lanes = next(shape for shape in shapes if shape and shape[1] > 1)
        texts = [self.opencl_lane_operand(side, scalar, lanes) for side in operands]
        if isinstance(node, BinaryOpNode):
            return f"({texts[0]} {node.op} {texts[1]})"
        if node.name in _RELATIONS:
            return f"({texts[0]} {_RELATIONS[node.name]} {texts[1]})"
        if node.name == "isfinite":
            return f"(!(isnan({texts[0]}) || isinf({texts[0]})))"
        if node.name == "isunordered":
            return f"(isnan({texts[0]}) || isnan({texts[1]}))"
        if node.name == "isordered":
            return f"(!(isnan({texts[0]}) || isnan({texts[1]})))"
        return f"{node.name}({texts[0]})"

    def opencl_mask_lanes(self, node):
        """The boolean vector of a relation, or of ``&``, ``|`` and ``~`` on relations, else ``None``."""
        lanes = self.opencl_relation_lanes(node)
        if lanes is not None:
            return lanes
        if isinstance(node, BinaryOpNode) and node.op in _MASK_OPERATORS:
            sides = [self.opencl_mask_lanes(side) for side in (node.left, node.right)]
            if None not in sides:
                return f"({sides[0]} {_MASK_OPERATORS[node.op]} {sides[1]})"
        if isinstance(node, UnaryOpNode) and node.op == "~":
            operand = self.opencl_mask_lanes(node.operand)
            if operand is not None:
                return f"(!{operand})"
        return None

    def opencl_true_lanes(self, node, test, lanes=None):
        """The lanes of ``node`` that are not zero (``!=``), zero (``==``) or have their top bit set (``<``)."""
        mask = self.opencl_mask_lanes(node)
        if mask is not None:
            return f"(!{mask})" if test == "==" else mask
        scalar, own_lanes = self.opencl_shape(node)
        lanes = max(own_lanes, lanes or 1)
        text = grouped_operand(self, node)
        if test == "<" and scalar[0] == "u":
            scalar = f"i{_BITS[scalar]}"
            text = f"{_typed(scalar, own_lanes)}({text})"
        if own_lanes != lanes:
            text = f"{_typed(scalar, lanes)}({text})"
        return f"({text} {test} {_typed(scalar, lanes)}(0))"

    # Visits ------------------------------------------------------------------------------------------------------
    def opencl_relation_value(self, node):
        shape = self.opencl_relation_shape(node)
        if shape is None:
            return None
        lanes = self.opencl_relation_lanes(node)
        lanes = lanes if lanes.startswith("(") else f"({lanes})"
        return f"(-{_typed(*shape)}{lanes})"

    def visit_UnaryOpNode(self, node):
        value = self.opencl_relation_value(node)
        return super().visit_UnaryOpNode(node) if value is None else value

    def visit_TernaryOpNode(self, node):
        condition = self.opencl_shape(node.condition)
        if condition is None or condition[1] == 1:
            return super().visit_TernaryOpNode(node)
        return self.opencl_selection(node.false_expr, node.true_expr, node.condition)

    def opencl_selection(self, unset, chosen, condition):
        """``chosen`` in the lanes whose ``condition`` has its top bit set, else ``unset``."""
        lanes = self.opencl_true_lanes(condition, "<")
        count = self.opencl_shape(condition)[1]
        scalar = next(
            (
                shape[0]
                for shape in map(self.opencl_shape, (unset, chosen))
                if shape is not None and shape[1] > 1
            ),
            None,
        )
        texts = [
            (
                self.opencl_lane_operand(side, scalar, count)
                if scalar
                else grouped_operand(self, side)
            )
            for side in (unset, chosen)
        ]
        return f"mix({texts[0]}, {texts[1]}, {lanes})"

    def opencl_relation_call(self, node):
        """A vector relational function, ``any``, ``all`` or ``select`` in CrossGL, or ``None`` for another call."""
        name, args = node.name, list(getattr(node, "args", None) or [])
        if isinstance(name, str) and not self.is_user_defined_function(name):
            value = self.opencl_relation_value(node)
            if value is not None:
                return value
            shape = self.opencl_shape(args[-1]) if args else None
            if shape is not None and name in {"any", "all"} and len(args) == 1:
                lanes = self.opencl_true_lanes(args[0], "<")
                return f"{name}({lanes})" if shape[1] > 1 else f"i32{lanes}"
            if shape is None and name == "select":
                # ``select`` of single values has a single condition, such as the ``int`` of ``isgreater(a, b)``.
                shape = next(
                    (s for s in map(self.opencl_shape, args[:2]) if s and s[1] == 1),
                    None,
                )
            if shape is not None and name == "select" and len(args) == 3:
                if shape[1] > 1:
                    return self.opencl_selection(*args)
                unset, chosen, condition = (grouped_operand(self, arg) for arg in args)
                if any(
                    re.search(r"\+\+|--|[^=!<>]=[^=]", text) for text in (unset, chosen)
                ):
                    # Both are evaluated, which ``?:`` does not do.
                    return f"select({unset}, {chosen}, ({condition} != 0))"
                return f"(({condition} != 0) ? {chosen} : {unset})"
        return None
