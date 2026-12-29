"""Reject implicit loss of vector components in CrossGL source.

A scalar can be splatted. Constructors can select components explicitly.
An implicit change in the width of a vector has no common meaning across
the targets. Check known types in the declaration shape walk so later
references see the same declarations even when names are shadowed.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_function_names import BUILTIN_FUNCTION_NAMES
from .declared_types import entry_dropped_function_ids
from .hub_types import call_name, component_result, iter_functions, type_from_node
from .initializer_shapes import ShapeWalker, refuse_initializer_shape_mismatches
from .lane_reads import type_spelling
from .scoped_walk import parameter_type

_COMPONENT_OPS = frozenset({"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"})
_ASSIGNMENTS = {"="} | {op + "=" for op in _COMPONENT_OPS}

# Only the vector operands share a width. The last argument to refract
# is a scalar ratio even for a vector incident ray and normal.
_MATCHED_VECTOR_ARITIES = {
    "dot": 2,
    "distance": 2,
    "cross": 2,
    "reflect": 2,
    "refract": 3,
    "faceforward": 3,
    "min": 2,
    "max": 2,
    "clamp": 3,
    "mix": 3,
    "lerp": 3,
    "step": 2,
    "smoothstep": 3,
    "pow": 2,
    "atan": 2,
    "atan2": 2,
    "mod": 2,
    "fmod": 2,
    "ldexp": 2,
    "copysign": 2,
    "nextafter": 2,
    "fma": 3,
    "mad": 3,
}


class InvalidConversionError(TranslationDiagnostic):
    """An implicit conversion would change the width of a vector."""

    code = CODE_PREFIX + "crossgl-invalid-conversion"

    def __init__(self, node, source, destination, where, target):
        self.source_location = getattr(node, "source_location", None)
        self.source_type = _type_name(source)
        self.target_type = _type_name(destination)
        self.conversion_reason = (
            "vector-to-scalar" if destination.lanes == 1 else "vector-width-mismatch"
        )
        super().__init__(
            f"cannot implicitly convert '{self.source_type}' to '{self.target_type}' {where}",
            target=target,
        )


class InvalidArgumentError(TranslationDiagnostic):
    """No overload accepts the vector shape of the supplied argument."""

    code = CODE_PREFIX + "crossgl-invalid-argument"

    def __init__(self, call, name, value, position, target, *, expected_lanes=None):
        self.source_location = getattr(call, "source_location", None)
        self.function_name = name
        self.argument_position = position
        self.source_type = _type_name(value)
        message = f"no matching overload of '{name}' accepts '{self.source_type}' for argument {position}"
        if expected_lanes is not None:
            expected = (
                "a scalar" if expected_lanes == 1 else f"{expected_lanes} components"
            )
            message += f", expected {expected}"
        super().__init__(message, target=target)


def _type_name(value):
    return type_spelling(value) or (
        f"{value.kind}{value.bits}"
        if value.lanes == 1
        else f"vec{value.lanes}<{value.kind}{value.bits}>"
    )


def check_values(program, report, entry_point=None, *, lowering=False):
    """Keep the original declaration rules for programs imported from another language."""
    if report.source != "cgl" or report.declared_families:
        refuse_initializer_shape_mismatches(program, report.source, report.target)
    elif isinstance(program, A.ShaderNode):
        _CheckedValues(program, report.target, entry_point, lowering).run_program()


class _CheckedValues(ShapeWalker):
    infers_locals = True

    def __init__(self, program, target, entry_point, lowering):
        super().__init__(program, target)
        self.function = None
        self.lowering = lowering
        self.arithmetic = {}
        self.skip = entry_dropped_function_ids(program, entry_point)
        self.signatures = {}
        for function in iter_functions(program):
            # A user overload can coexist with a library overload that alone
            # accepts the call, for instance a scalar dot beside vector dot.
            if function.name not in BUILTIN_FUNCTION_NAMES:
                self.signatures.setdefault(function.name, []).append(function)

    def run(self, function, stage):
        if id(function) not in self.skip:
            self.arithmetic.clear()
            self.function = function
            self.result = type_from_node(function.return_type)
            super().run(function, stage)

    def _vector(self, value):
        source = self._operand(value)
        return source if source and source.lanes > 1 else None

    def _operand(self, value):
        if isinstance(value, A.BinaryOpNode):
            cached = self.arithmetic.pop(value, None)
            if cached:
                return cached
        source = self.scope.infer_certain(value)
        if not source or source.lanes == 1:
            return source
        # Comparisons can yield a scalar or a mask depending on the target.
        # Explicit boolean constructors can also be parsed as calls. For a
        # call, value_shape requires a known constructor or declared result.
        if source.kind == "b" and not isinstance(
            value, (A.ConstructorNode, A.IdentifierNode, A.FunctionCallNode)
        ):
            return None
        # Library results can take their width from context. For example,
        # imageLoad into a vec2 may select the leading two components.
        shape = self.value_shape(value)
        return source if shape and shape[0] == "vector" else None

    def _conversion(self, destination, value, where):
        if destination is None or value is None:
            return
        source = self._vector(value)
        if source and source.lanes != destination.lanes:
            raise InvalidConversionError(value, source, destination, where, self.target)

    def check_declaration(self, node, declared_type, value):
        # Keep the existing shape diagnostic for vector and matrix declarations.
        super().check_declaration(node, declared_type, value)
        if self.function is None:
            self._walk(value)
        destination = type_from_node(declared_type)
        if destination and destination.lanes == 1:
            self._conversion(destination, value, f"in initializer of '{node.name}'")

    def visit(self, node):
        if isinstance(node, A.ReturnNode):
            self._conversion(
                self.result, node.value, f"in return from '{self.function.name}'"
            )
        elif isinstance(node, A.AssignmentNode) and node.operator in _ASSIGNMENTS:
            self._conversion(
                self.scope.infer_certain(node.target), node.value, "in assignment"
            )
        elif isinstance(node, A.BinaryOpNode) and node.operator in _COMPONENT_OPS:
            self._check_arithmetic(node)
        elif isinstance(node, A.FunctionCallNode):
            self._check_arguments(node)

    def _check_arithmetic(self, node):
        # A scalar can broadcast on either side. Matrices have their own
        # product rules. Only two known vectors constrain each other.
        left, right = self._operand(node.left), self._operand(node.right)
        if not left or not right:
            return
        if left.lanes != right.lanes and min(left.lanes, right.lanes) > 1:
            raise InvalidConversionError(
                node.right, right, left, f"in '{node.operator}' expression", self.target
            )
        # The walk visits children first. Reuse their checked result instead
        # of inferring an increasingly long chain of sums at each '+'.
        result = component_result(node.operator, left, right)
        if result and result.kind != "b":
            self.arithmetic[node] = result

    def _target_reports_width(self, name, first, second):
        # These generators already reject mismatches with the original operand
        # spellings, target profile or capability. The standalone checker has
        # no generator, even if a backend was specified for name resolution.
        if not self.lowering:
            return False
        if name == "ldexp":
            return (
                self.target in {"cuda", "hip"}
                and first.kind == "f"
                and second.kind in {"i", "u"}
            )
        if name == "fmod":
            return (
                self.target in {"opengl", "webgl"} and first.kind == second.kind == "f"
            )
        return (
            name in {"min", "max"}
            and first.kind == second.kind == "b"
            and self.target in {"directx", "opengl", "webgl"}
        )

    def _check_vector_widths(self, call, name):
        # Only constrain known vector widths. Scalar broadcasts and results
        # whose width is selected by the surrounding expression stay implicit.
        previous = None
        for position, argument in enumerate(call.arguments, 1):
            value = self._vector(argument)
            if value is None:
                continue
            width = previous.lanes if previous is not None else None
            if name == "refract" and position == 3:
                width = 1
            if width is not None and width != value.lanes:
                if previous is not None and self._target_reports_width(
                    name, previous, value
                ):
                    return
                raise InvalidArgumentError(
                    call, name, value, position, self.target, expected_lanes=width
                )
            previous = value

    def _check_arguments(self, call):
        name = call_name(call)
        if name in _MATCHED_VECTOR_ARITIES:
            if (
                len(call.arguments or ()) == _MATCHED_VECTOR_ARITIES[name]
                and name not in self.scope.functions
                and name not in self.scope.structs
                and not self.scope.is_declared(name)
                and not call.generic_args
            ):
                self._check_vector_widths(call, name)
            return
        overloads = self.signatures.get(name)
        if (
            not overloads
            or not call.arguments
            or self.scope.is_declared(name)
            or call.generic_args
        ):
            return
        # Only compare overloads which can take the supplied arguments. A generic
        # or an unresolved parameter may still accept the call.
        count = len(call.arguments)
        candidates = []
        for function in overloads:
            params = function.parameters or []
            if count <= len(params) and all(
                getattr(p, "default_value", None) is not None for p in params[count:]
            ):
                if function.generic_params:
                    return
                candidates.append(params)
        if not candidates:
            return
        for index, argument in enumerate(call.arguments):
            value = self._vector(argument)
            if value is None:
                continue
            remaining = []
            for params in candidates:
                wanted = type_from_node(parameter_type(params[index]))
                if wanted is None or wanted.lanes == value.lanes:
                    remaining.append(params)
            if not remaining:
                raise InvalidArgumentError(call, name, value, index + 1, self.target)
            candidates = remaining
